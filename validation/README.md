# Validation

Tools that evaluate a trained policy outside training and compute the paper
metrics. Metric definitions: `docs/artichar/metrics.md`.

| Script | Does |
|---|---|
| `eval_policy.py` | Runs the ONNX policy in MuJoCo C on the CPU (10 s from the first reference frame) and writes `checkpoints/eval_cpu_metrics.json`. |
| `export_amp_onnx.py` | Exports an AMP or ADD orbax checkpoint to ONNX plus a `_metadata.json` sidecar. No GPU needed. |
| `mjx_rollout_orbax.py`, `mjx_rollout_orbax_amp.py` | Rebuild `reference_metrics.json` from the orbax checkpoint of a DM/PPO or AMP/ADD run (deterministic MJX rollout). |
| `metrics.py` | DeepMimic tracking, stability and secondary metrics, NumPy + MuJoCo C. |
| `evaluate_animation_fidelity_unity.py` | Fidelity metrics (RotDist, PosDist, NPSS, Jitter, AFI, EE Diff) from two trajectory CSVs. |
| `motionlife.py` | MotionLife phase-tolerant score. |
| `deepmimic/compare_ref.py` | Runs forward kinematics on the REF, CPU and Unity `qpos` and writes world-space CSVs and `fidelity_metrics.json` to `deepmimic/results/<run>/`. |
| `explainability.py` | Per-joint MPJPE, gait phase, foot skating, failure taxonomy; compares up to 4 runs. |
| `experiments_config.py` | The best run per method, skeleton and motion used in the paper. |
| `paper_data/` | Paper inputs kept out of `logs/`: `mjx_qpos/<run>.json` (MJX rollout `qpos`, MJCF, `ctrl_dt` from each run's `reference_metrics.json`, read by `generate_paper_figures.py`) and `table_mae.json` (CPU replay aggregates behind the paper's MAE table). |

## Commands

```bash
# CPU evaluation (reads the ONNX and its metadata from logs/<run>/checkpoints/)
uv run validation/eval_policy.py logs/<run>
uv run validation/eval_policy.py logs/<run> --commands validation/joystick_commands.json  # Joystick

# ONNX export of an AMP/ADD run
uv run validation/export_amp_onnx.py logs/<run>

# Rebuild reference_metrics.json from orbax
uv run validation/mjx_rollout_orbax.py logs/<run> --force       # DM/PPO
uv run validation/mjx_rollout_orbax_amp.py logs/<run> --force   # AMP/ADD

# Fidelity CSVs and metrics
uv run validation/deepmimic/compare_ref.py logs/<run>
uv run validation/deepmimic/compare_ref.py --category DM-MM     # the 8 motions of one category
uv run validation/deepmimic/compare_ref.py --all

# Fidelity from any CSV pair
uv run validation/evaluate_animation_fidelity_unity.py \
  --ref_file <ref.csv> --result_file <result.csv> --output_dir <dir> --json

# Explainability
uv run validation/explainability.py logs/<a> logs/<b> --labels "A,B"
```

If a run has no Unity rollout, `compare_ref.py` scores only REF and CPU.

## Known issues

- The CPU-Unity gap comes from the physics, not the network: ONNX inference
  is bit-identical. The LL skeleton agrees more closely than MM.
- The P6 stiffness fix helps DeepMimic but hurts AMP-MM Fashion and Angry,
  so the AMP runs in the paper use the XMLs from before P6.
