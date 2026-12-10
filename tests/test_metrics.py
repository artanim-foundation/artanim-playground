"""validation/metrics.py rewards and fidelity metrics, and the CPU ONNX replay in eval_policy.py."""
import math

import mujoco
import numpy as np
import onnxruntime as ort
import pytest

from tests.conftest import CTRL_DT, MJCF, REF_CSV, SAMPLE_EXP
from validation.eval_policy import build_obs, compute_phase
from validation.metrics import (MotionMetricsComputer, compute_npss, compute_ref_nb_keyframes,
                                find_end_effector_bodies, qpos_to_joint_angles, quat_to_euler_xyz)


@pytest.fixture(scope="module")
def mc():
  return MotionMetricsComputer(mjcf_path=MJCF, ref_motion_csv=REF_CSV, ctrl_dt=CTRL_DT)


def _ref_traj(mc, n=20):
  qpos = mc.ref_data[np.arange(n) % len(mc.ref_data), :mc.nq]
  return qpos, np.arange(n) * CTRL_DT


def test_quat_to_euler():
  np.testing.assert_allclose(quat_to_euler_xyz(np.array([1.0, 0, 0, 0])), 0, atol=1e-10)
  q = np.array([math.cos(math.pi / 4), 0, 0, math.sin(math.pi / 4)])
  assert quat_to_euler_xyz(q)[2] == pytest.approx(math.pi / 2)


def test_ref_keyframes_match_training():
  # 460 rows at 125 Hz, ctrl_dt 0.024 -> every 3rd frame.
  assert compute_ref_nb_keyframes(REF_CSV, CTRL_DT) == 154


def test_joint_angles_drop_one_dim_per_ball_joint(mc):
  n_ball = int(np.sum(mc.model.jnt_type == mujoco.mjtJoint.mjJNT_BALL))
  assert len(qpos_to_joint_angles(mc.model, mc.model.qpos0)) == mc.model.nq - n_ball


def test_reference_scores_perfectly_against_itself(mc):
  ref = mc.ref_data[0]
  r = mc.compute_frame_rewards(ref[:mc.nq], ref[mc.nq:mc.nq + mc.nv], time=0.0)
  for k in ("imitation_pos", "imitation_vel", "imitation_com", "imitation_com_vel"):
    assert r[k] == pytest.approx(1.0, abs=1e-6)
  assert mc.compute_position_distance(*_ref_traj(mc)) < 0.01


@pytest.mark.parametrize("method", ["finite_diff", "mj_differentiate"])
def test_trajectory_metrics(mc, method):
  m = mc.compute_trajectory_metrics(*_ref_traj(mc, 10), method)
  assert m["survival_rate"] == 1.0
  for k in ("imitation_pos_mean", "imitation_vel_mean", "imitation_endeffector_mean"):
    assert 0.0 <= m[k] <= 1.0
  for k in ("npss", "jitter", "position_distance"):
    assert m[k] >= 0.0


def test_jitter_is_zero_for_a_static_pose(mc):
  qpos = np.tile(mc.ref_data[0, :mc.nq], (10, 1))
  assert mc.compute_jitter(qpos, np.arange(10) * CTRL_DT) < 1e-6


def test_npss_orders_similarity():
  rng = np.random.default_rng(0)
  ref = np.sin(np.linspace(0, 4 * np.pi, 100))[:, None] * np.ones((1, 6))
  assert compute_npss(ref, ref) == pytest.approx(0.0, abs=1e-10)
  assert compute_npss(ref, ref + 0.01 * rng.standard_normal(ref.shape)) < \
      compute_npss(ref, 5 * rng.standard_normal(ref.shape))


def test_phase_encoding():
  np.testing.assert_allclose(compute_phase(0, 460), [0, 0, 0, 0, 0, 1, 1, 1, 1], atol=1e-7)
  np.testing.assert_allclose(compute_phase(100, 100), compute_phase(0, 100))


def test_onnx_policy_runs_on_cpu_obs():
  model = mujoco.MjModel.from_xml_path(MJCF)
  data = mujoco.MjData(model)
  mujoco.mj_forward(model, data)
  _, ee_ids = find_end_effector_bodies(model)
  obs = build_obs(model, data, ee_ids, 0, 460, np.zeros(model.nu, dtype=np.float32))
  assert obs.shape == (191,) and obs.dtype == np.float32
  sess = ort.InferenceSession(str(SAMPLE_EXP / "checkpoints/onnx/policy.onnx"),
                              providers=["CPUExecutionProvider"])
  act = sess.run(None, {sess.get_inputs()[0].name: obs[None]})[0]
  assert act.shape == (1, model.nu) and np.all(np.isfinite(act))
