"""validation/run_validation_pipeline.py orchestration and the validate_unity_metrics.py report logic."""
import json
import shutil

import pytest

import validation.run_validation_pipeline as pipeline
from tests.conftest import SAMPLE_EXP
from validation.validate_unity_metrics import check_within_ref, get_metric_val, pick_qvel_recommendation


@pytest.fixture
def log_dir(tmp_path):
  d = tmp_path / "exp"
  shutil.copytree(SAMPLE_EXP, d)
  return d


def test_skip_unity_run_writes_a_passing_report(log_dir, tmp_path, monkeypatch):
  monkeypatch.setattr(pipeline, "ONNX_DIR", tmp_path / "onnx")
  ckpt = log_dir / "checkpoints"
  shutil.copy(ckpt / "onnx/policy.onnx", ckpt / "policy.onnx")
  # Existing CPU metrics make the pipeline skip the CPU replay.
  agg = {"survival_rate": 1.0, "avg_height": 0.88, "distance": 7.5}
  for k, v in {"pos": 0.75, "vel": 0.64, "com": 0.23, "com_vel": 0.88, "endeffector": 0.02}.items():
    agg[f"imitation_{k}_mean"], agg[f"imitation_{k}_std"] = v, 0.1
  (ckpt / "eval_cpu_metrics.json").write_text(json.dumps({"source": "mujoco_cpu_onnx", "aggregate": agg}))
  assert pipeline.run_pipeline(log_dir, duration=3.0, skip_unity=True) == 0
  assert json.loads((ckpt / "validation_report.json").read_text())["passed"] is True


def test_missing_run_fails(tmp_path):
  assert pipeline.run_pipeline(tmp_path / "missing", skip_unity=True) == 1
  (tmp_path / "empty").mkdir()
  assert pipeline.run_pipeline(tmp_path / "empty", skip_unity=True) == 1


def test_metadata_sidecar_has_what_unity_scene_creation_needs(log_dir):
  for mj in (log_dir / "checkpoints").glob("*_metadata.json"):
    mj.write_text(json.dumps({k: v for k, v in json.loads(mj.read_text()).items() if k != "mjcf_file"}))
  meta = pipeline._build_metadata_sidecar(log_dir, "exp")
  assert {"mjcf_file", "control_every_n_frames", "action_scale", "nq", "nv", "nu",
          "ref_qpos", "ref_qvel", "experiment", "observed_bodies_names"} <= set(meta)
  assert meta["mjcf_file"].endswith(".xml")  # recovered from the config
  assert len(meta["ref_qpos"].split(",")) == meta["nq"]
  assert len(meta["ref_qvel"].split(",")) == meta["nv"]


def test_extract_yaml_value_takes_last_occurrence(tmp_path):
  y = tmp_path / "c.yaml"
  y.write_text("env:\n  mjcf_file: env.xml\nmotion:\n  mjcf_file: motion.xml\n")
  assert pipeline._extract_yaml_value(y, "mjcf_file") == "motion.xml"
  assert pipeline._extract_yaml_value(y, "nope") is None


def test_get_metric_val_reads_all_formats():
  assert get_metric_val({"a": {"mean": 0.85, "std": 0.04}}, "a") == (0.85, 0.04)  # MJX
  assert get_metric_val({"a_mean": 0.83, "a_std": 0.02}, "a") == (0.83, 0.02)  # CPU / Unity
  assert get_metric_val({"a": 1.0}, "a") == (1.0, None)
  assert get_metric_val({}, "a") == (None, None)


def test_check_within_ref():
  assert check_within_ref(0.84, 0.85, 0.04, 2.0) is True
  assert check_within_ref(0.50, 0.85, 0.04, 2.0) is False
  assert check_within_ref(0.90, 1.0, None, 2.0) is True  # 15 % tolerance without std
  assert check_within_ref(None, 0.85, 0.04, 2.0) is None


def test_qvel_recommendation_picks_the_closer_method():
  keys = ("imitation_vel_mean", "imitation_com_vel_mean", "ang_vel_xy_mean", "lin_vel_z_mean")
  cpu = dict(zip(keys, (0.7, 0.8, 0.5, 0.1)))
  fd = {k: v + 0.01 for k, v in cpu.items()}
  mjd = dict(zip(keys, (0.5, 0.5, 0.2, 0.5)))
  assert "finite_diff (closer on 4/4" in pick_qvel_recommendation(cpu, fd, mjd)
  assert "mj_differentiatePos" in pick_qvel_recommendation(None, {}, {})
