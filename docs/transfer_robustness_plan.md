# CPU → Unity Transfer Robustness Plan

## Problem

After switching Unity from Sentis to onnxruntime (bit-identical inference, `max_diff=0.00e+00`), a physics-driven CPU-Unity gap remains:

- **AMP** avg RotDist gap: **0.037** (small, 8 motions)
- **DeepMimic** avg RotDist gap: **0.185** (5x larger, 7 motions)
- Worst cases: DM Fashion 0.588, DM Relaxed 0.335, DM Drag 0.299

Root cause: physics stepping cascade — identical first action, but `FixedUpdate` vs `mj_step()` timing + C++/C# float ops differ slightly, compounding over 420 steps.

DeepMimic is 5x worse because: 8 substeps (vs 3), actionScale=1.0 (vs 0.6), ctrl_dt=0.032 (vs 0.024).

## Current noise config

`learning/conf/noise/default.yaml` (level=1.0, applied via Hydra → env):
- `joint_pos: 0.01` — covers AMP (5x margin) but only 0.2x DM worst case
- `joint_vel: 0.02` — same pattern
- `linvel: 0.02` — adequate for both

Domain randomization (`randomize.py`) exists but is **inactive** (TODO in constants.py).
No action noise. No dropout. No substep jitter.

## 5 Ranked Recommendations (implement in order)

### 1. Increase observation noise (config change, retrain)

Create `learning/conf/noise/robust.yaml`:
```yaml
level: 1.0
scales:
  joint_pos: 0.03   # was 0.01 — covers DM worst-case σ_step ~0.053
  joint_vel: 0.1    # was 0.02 — velocity diffs accumulate faster
  gravity: 0.05     # was 0.02
  linvel: 0.05      # was 0.02
  gyro: 0.2         # was 0.1
```

Usage: `cd learning && uv run train_jax_amp.py noise=robust`

Expected: DM transfer gap 0.185 → ~0.05. Cost: ~5% training reward reduction.

### 2. Enable domain randomization (activate existing code)

Files to modify:
- `mujoco_playground/_src/locomotion/artichar/constants.py` — fix DOF/QPOS dimensions (currently hardcoded for old skeleton)
- `learning/train_jax_amp.py` — pass `randomization_fn=domain_randomize` to `wrap_for_brax_training()`
- `mujoco_playground/_src/wrapper.py` — `BraxDomainRandomizationVmapWrapper` already implemented

What it randomizes:
- Friction: U(0.4, 1.0)
- Mass: ×U(0.9, 1.1) + torso ±1kg
- Armature: ×U(1.0, 1.05)
- Initial qpos: ±0.05

### 3. Randomize substep count (small code change)

In `mujoco_playground/_src/locomotion/artichar/base.py` or `imitation.py`:
- AMP: randomize `n_substeps` between 2-4 (nominal 3)
- DeepMimic: randomize between 6-10 (nominal 8)

This directly simulates Unity `FixedUpdate` timing jitter.

Note: MJX `step()` is JIT-compiled, so the substep count may need to be a static value per episode rather than per-step. Alternative: randomly skip or double one substep per control step.

### 4. Add action noise (small code change)

In `imitation.py` or the training wrapper, add Gaussian noise to policy output during training:
```python
action = policy(obs) + jax.random.normal(rng, action.shape) * 0.03
```

σ = 0.03 recommended (action space ~[-1, 1] after scaling). Makes policy robust to cascade divergence.

Only during training, not inference/eval.

### 5. Reduce DeepMimic ctrl_dt (architectural, retrain all DM)

Switch DeepMimic from ctrl_dt=0.032 (8 substeps, sim_dt=0.004) to ctrl_dt=0.024 (3 substeps, sim_dt=0.008):
- AMP uses 0.024 with 5x less transfer gap
- Requires retraining all 7 DM experiments
- Also needs Unity scene recreation with new `controlEveryNFrames=3`

This eliminates the root cause (8 substeps × actionScale=1.0 sensitivity).

## Validation after changes

After retraining with any of the above:
```bash
# CPU eval
uv run validation/run_validation_pipeline.py logs/{new_experiment} --skip-unity

# Fidelity comparison
uv run validation/deepmimic/compare_ref.py logs/{new_experiment}

# Unity headless test (after scene creation)
uv run validation/run_validation_pipeline.py logs/{new_experiment}

# Compare old vs new transfer gap
uv run validation/generate_comparison_plots.py
```

Target: DM avg CPU-Unity RotDist gap < 0.05 (currently 0.185).

## References

- Full analysis: `validation/README.md` § "CPU vs Unity Transfer Gap Analysis"
- Noise config: `learning/conf/noise/default.yaml`
- Domain randomization: `mujoco_playground/_src/locomotion/artichar/randomize.py`
- Wrapper infrastructure: `mujoco_playground/_src/wrapper.py:BraxDomainRandomizationVmapWrapper`
