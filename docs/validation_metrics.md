# Validation Metrics

## Overview

The project uses two complementary metric systems:

- **Pipeline metrics** (`validation/metrics.py`) — verify deployment consistency across MJX, CPU, and Unity
- **Animation fidelity metrics** (`validation/evaluate_animation_fidelity_unity.py`) — assess animation quality from Unity CSV exports with plots

Three fidelity metrics (NPSS, jitter, position distance) are integrated into the pipeline for automated reporting. The full fidelity suite remains available for detailed visual analysis.

## Pipeline Metrics

Source: `validation/metrics.py` — pure NumPy + MuJoCo C API, no JAX dependency.

### Data Flow

```
Training (MJX/GPU)          CPU Assessment              Unity Headless Test
      │                          │                             │
      ▼                          ▼                             ▼
reference_metrics.json    eval_cpu_metrics.json     test_qpos_*.json (qpos only)
      │                          │                             │
      └──────────────────────────┼─────────────────────────────┘
                                 ▼
                    validate_unity_metrics.py
                                 │
                                 ▼
                      validation_report.json
```

### Primary — DeepMimic Imitation (5 metrics)

Track how closely the policy follows the reference motion. Values 0.0–1.0 (1.0 = perfect).

| Metric | Formula | What it measures |
|--------|---------|------------------|
| `imitation_pos` | `exp(-0.25 * Σ(qpos[7:] - ref[7:])²)` | Joint angle tracking (skip root 7-DOF) |
| `imitation_vel` | `exp(-0.01 * Σ(qvel - ref_qvel)²)` | Joint velocity tracking |
| `imitation_com` | `exp(-5.0 * Σ(qpos[:2] - ref[:2])²)` | Center of mass XY position |
| `imitation_com_vel` | `exp(-1.0 * Σ(qvel[:3] - ref_qvel[:3])²)` | Center of mass velocity (3D) |
| `imitation_endeffector` | `exp(-40*pos_err) * exp(-10*rot_err)` | End-effector position + orientation (6 bodies) |

### Stability (3 metrics)

| Metric | What it measures |
|--------|------------------|
| `survival_rate` | Fraction of frames where character stays upright |
| `avg_height` | Mean root body height |
| `distance` | Total XY distance traveled |

### Secondary — Regularization (8 metrics)

| Metric | What it measures |
|--------|------------------|
| `orientation` | Torso alignment with gravity |
| `lin_vel_z` | Vertical velocity penalty |
| `ang_vel_xy` | Roll/pitch angular velocity penalty |
| `joint_deviation_hip` | Hip deviation from default pose |
| `joint_deviation_knee` | Knee deviation from default pose |
| `dof_pos_limits` | Joint limit violations |
| `pose` | Full pose deviation cost |
| `alive` | 1.0 when character is alive |

### Animation Fidelity (3 metrics, integrated)

These capture aspects of motion quality that the DeepMimic reward metrics miss.

| Metric | What it measures | Why it matters |
|--------|-----------------|----------------|
| `npss` | Normalized Power Spectrum Similarity — FFT-based frequency domain comparison (lower = better, 0 = identical) | Captures timing and periodicity. A policy tracking poses at the wrong rhythm scores high on DeepMimic but fails here. Source: "A Neural Temporal Model for Human Motion Prediction" (2019). |
| `jitter` | Mean L2 norm of angular acceleration across the trajectory (lower = smoother) | A jittery policy looks broken visually even if frame-by-frame tracking is good. DeepMimic metrics can't detect this. |
| `position_distance` | Mean root-relative end-effector MSE in meters² (lower = better) | World-space spatial error, directly interpretable. Unlike `imitation_endeffector` which compresses via exponential. |

### Pass/Fail Thresholds

| Group | Sigma | Behavior |
|-------|-------|----------|
| **Primary** | 2σ | `FAIL` — must be within `ref_mean ± 2 * ref_std` |
| **Stability** | 3σ | `FAIL` — survival_rate: special rule `< ref - 0.1` |
| **Secondary + Fidelity** | 3σ | `WARN` only — never fails the report |

Falls back to 15% percentage tolerance when no standard deviation is available.

### Velocity Reconstruction

Unity records only `qpos`. Two methods reconstruct `qvel`:

- **`mj_differentiate`**: MuJoCo's quaternion-aware differentiation
- **`finite_diff`**: Naive `(qpos[t+1] - qpos[t]) / dt`

The report recommends whichever is closer to CPU reference on velocity-sensitive metrics.

## Animation Fidelity Metrics (Full Suite)

Source: `validation/evaluate_animation_fidelity_unity.py` — works on Unity-exported CSV files (world-space bone positions + quaternions per frame).

### Motion Synthesis Metrics

| Metric | Source | Description |
|--------|--------|-------------|
| **Rotation Distance** | "Robust Motion Inbetweening" (Ubisoft La Forge) | MSE of rotation differences in Euler angles |
| **Position Distance** | "Robust Motion Inbetweening" | MSE of body positions relative to root |
| **NPSS** | "A Neural Temporal Model for Human Motion Prediction" (2019) | Frequency-domain similarity via FFT + Earth Mover's Distance |

### Smoothness Metrics

| Metric | Description |
|--------|-------------|
| **Jitter** | L1 norm of angular acceleration changes between frames |
| **Velocity error** | L1 norm of angular velocity changes |
| **Position error** | L1 norm of joint position changes |

### Cross-Correlation Similarity

| Metric | Description |
|--------|-------------|
| `pos2root` | End-effector positions relative to root (Pearson r) |
| `localRots` | All joint rotations except root (Pearson r) |
| `celerity` | Angular velocities per joint (Pearson r) |
| `angleAccel` | Angular accelerations per joint (Pearson r) |
| `all` | Average of the four above |

### Biomechanics

| Metric | Description |
|--------|-------------|
| `root_sagittal_velocity` | Horizontal walking speed |
| `root_vertical_displacement` | Vertical root oscillation |
| `walk_cycle_length` | Distance traveled in 1s rolling window |
| `hip_height_variation` | Std of hip height |
| `foot_separation` | Lateral distance between feet |

## Running

```bash
# Validation pipeline (automated, from MuJoCo qpos)
uv run validation/run_validation_pipeline.py logs/{experiment}
uv run validation/run_validation_pipeline.py logs/{experiment} --skip-unity

# Validation report only
uv run validation/validate_unity_metrics.py logs/{experiment}

# Animation fidelity (from Unity CSV exports, with plots)
uv run validation/evaluate_animation_fidelity_unity.py \
  --ref_file <reference.csv> --result_file <controller.csv>

# Tests
uv run python -m pytest tests/ -v
```

## Visualization Tools

### Stick-Figure Sagittal Videos

`validation/render_sagittal_video.py` — OpenCV-based orthographic stick-figure side-view videos. Fast, no GPU needed. Supports multi-row stacked comparison (REF vs CPU vs Unity, multiple methods). See `docs/sagittal_stick_video_design.md` for the full visual spec.

### Skinned Sagittal Videos (Blender)

`validation/render_sagittal_skinned.py` — Blender Cycles GPU renderer for publication-quality sagittal videos using the LL FBX character mesh. Replaces stick-figures with a skinned 3D character.

**Requirements**: Blender 5.x+ with Cycles GPU (CUDA). The LL T-pose FBX is at `animations/Runtime/Models/LL/20251022_T-Pose_LL.fbx`.

**Features**:
- Clay material (uniform studio look) or PBR textures from FBX
- Orthographic sagittal camera with tracking (follows character forward + height)
- Three-point lighting on dark background with contact-shadow floor
- Delta rotation approach: computes rotation offset from CSV frame 0 → Blender rest pose
- BFS bone ordering (root→leaves) with per-bone depsgraph updates for correct FK propagation
- Single-frame PNG or full video MP4 (FFmpeg assembly)

**Coordinate pipeline**: MuJoCo Z-up → `compare_ref.py` (swap Y↔Z) → CSV Unity Y-up → this script (swap back) → Blender Z-up.

```bash
# Single frame (visual validation)
blender --background --python validation/render_sagittal_skinned.py -- \
  validation/deepmimic/results/{experiment}/{motion}_CPU.csv \
  -o /tmp/sagittal_frame.png --frame 50 --samples 64

# Full video
blender --background --python validation/render_sagittal_skinned.py -- \
  validation/deepmimic/results/{experiment}/{motion}_CPU.csv \
  -o /tmp/sagittal_skinned.mp4 --samples 48 --fps 30

# Force clay material (ignores FBX textures)
blender --background --python validation/render_sagittal_skinned.py -- \
  <csv> -o output.mp4 --clay
```

| Flag | Default | Description |
|------|---------|-------------|
| `--frame` | 50 | Frame index for single-frame PNG render |
| `--width` | 960 | Output width in pixels |
| `--height` | 540 | Output height in pixels |
| `--samples` | 48 (video) / 64 (frame) | Cycles samples per pixel |
| `--fps` | 30 | Video frame rate |
| `--clay` | off | Force clay material instead of FBX textures |

## Cross-Validation Tolerance

Sentis (Unity) vs onnxruntime Float32 differences of 0.05–1.5 are normal. Threshold: 2.0.
