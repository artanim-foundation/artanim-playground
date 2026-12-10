# Session Summary: AMP Style-Conditioned Training (2026-02-06)

## Overview
Implemented style-controlled evaluation for CAMP-lite (Conditional AMP) and created improved GoToTarget experiments with heavy target rewards.

## New Files Created

### Training Scripts
- **`learning/train_amp_style.py`** - Training script variant with style-controlled evaluation videos
  - Generates separate videos for each style (Neutral, Angry, Drag, Fashion, Happy, Relaxed, Sad)
  - Supports `eval_styles` config option (list of style indices or "all")
  - Overrides random style sampling in evaluation rollouts with specific style indices

### Config Files
- **`learning/conf/reward/go_to_target_heavy.yaml`** - Heavy target reward config
  - `target_pos: 20.0` (up from 10.0)
  - `target_yaw: 5.0` (up from 3.0)
  - Reduced imitation rewards to prioritize navigation

- **`learning/conf/exp9_go_to_target_heavy.yaml`** - Heavy GoToTarget experiment
  - nostyle motion (3 classical walks: Neutral, Happy, Relaxed)
  - 60/40 task/style weight (prioritize navigation)
  - 750M training steps
  - Heavy target rewards

- **`learning/conf/exp10_style_go_to_target.yaml`** - CAMP-lite with style-controlled eval
  - All 7 walking styles
  - 50/50 task/style weight
  - 500M steps
  - Per-style evaluation videos via `eval_styles: all`

## Training Results

### exp9: Heavy GoToTarget (nostyle motion)
- **Config**: exp9_go_to_target_heavy.yaml
- **Motion**: walkcycle_nostyle_mm_mink (3 classical walks)
- **Steps**: 750M
- **Final reward**: 141.6
- **Validation**:
  - Upright fraction: 100%
  - Episode length: 1000 (full episodes)
  - Root displacement: 17.0m
  - Root velocity: 0.83 m/s
- **ONNX export**: ✅ Success
- **Logs**: `logs/20260206-183907-exp9-go-to-target-heavy/`
- **wandb**: https://wandb.ai/a1rb4ck/mjxrl-amp-exp/runs/qkhbwt5r

### exp10: CAMP-lite GoToTarget (7 styles)
- **Config**: exp10_style_go_to_target.yaml
- **Motion**: walkcycle_all_mm_mink (7 walking styles)
- **Steps**: 500M
- **Final reward**: 113.8
- **Validation**:
  - Upright fraction: 100%
  - Episode length: 900.6
  - Root displacement: 18.9m
  - Root velocity: 1.0 m/s
- **ONNX export**: ❌ Failed (shape mismatch with style dims)
- **Media files**: 350 (7 styles × 50 evals)
- **Logs**: `logs/20260206-183908-exp10-style-go-to-target/`
- **wandb**: https://wandb.ai/a1rb4ck/mjxrl-amp-exp/runs/idqdsk13

## Key Findings

1. **Heavy target rewards** produce higher overall reward (141.6 vs 113.8) due to larger reward scales
2. **CAMP-lite** achieved slightly higher displacement (18.9m vs 17.0m) and velocity (1.0 vs 0.83 m/s)
3. Both achieved 100% upright fraction - excellent navigation stability
4. Per-style evaluation videos successfully generated for CAMP-lite
5. ONNX export for style-conditioned policy needs fix for extra style dimensions

## Previous Experiments (from earlier sessions)

| Experiment | Config | Motion | Task Weight | Reward | Notes |
|------------|--------|--------|-------------|--------|-------|
| exp5_v3 | Joystick | 7 styles | 50% | ~120 | Joystick control |
| exp6_v3 | GoToTarget | 7 styles | 50% | ~130 | Target navigation |
| exp5_nostyle | Joystick | 3 classical | 50% | ~135 | Better than 7 styles |
| exp6_nostyle | GoToTarget | 3 classical | 50% | ~145 | Better than 7 styles |
| exp7 | Joystick | 7 styles | 30% | ~95 | CAMP-lite |
| exp8 | GoToTarget | 7 styles | 30% | ~100 | CAMP-lite |
| **exp9** | GoToTarget | 3 classical | 60% | 141.6 | Heavy rewards |
| **exp10** | GoToTarget | 7 styles | 50% | 113.8 | CAMP-lite + style eval |

## Architecture Notes

### Style-Controlled Evaluation (train_amp_style.py)
The key change from train_jax_amp.py is in `policy_params_fn`:
1. Parse `eval_styles` config (list of indices or "all")
2. For each style, override `state.info['style_idx']` and `state.info['style_one_hot']` after reset
3. Re-apply style to observation (handles dict obs for Joystick/GoToTarget)
4. Generate separate video per style with style label in filename

### AMPWrapper Style Conditioning
Located in `mujoco_playground/_src/locomotion/artichar/amp_wrapper.py`:
- `reset()`: Samples random style, stores in `state.info['style_idx']` and `state.info['style_one_hot']`
- `step()`: Propagates style through steps
- `_append_style_to_obs()`: Handles both dict and flat array obs formats
