# AMP Unity Demo — Scene Setup Guide

Deploy trained AMP (Adversarial Motion Priors) policies as real-time character controllers in Unity using MuJoCo physics and Sentis ONNX inference.

## Overview

AMP trains a neural network policy to imitate diverse motion capture styles using a discriminator (style reward). At inference time in Unity, only the **policy network** is needed — the discriminator is discarded. The policy takes the same observation space as DeepMimic and outputs joint torques.

### Trained Experiments

| Experiment | Discriminator | Task/Style Weights | Description |
|------------|---------------|-------------------|-------------|
| `exp2-mimickit-full` | [1024, 1024, 512] | task=0.0, style=1.0 | Pure style imitation, large discriminator |
| `exp3-mimickit-small-disc` | [512, 256] | task=0.0, style=1.0 | Pure style imitation, small discriminator |
| `exp4-mimickit-hybrid` | [1024, 1024, 512] | task=0.3, style=0.7 | Hybrid: 30% task reward + 70% style reward |

All experiments share:
- **Character**: MM mink humanoid (nq=54, nv=53, nu=47, nbody=75)
- **Reference motions**: 7 diverse walk styles (Neutral, Angry, Drag, Fashion, Happy, Relaxed, Sad)
- **Policy network**: [512, 256, 256] with SiLU activation
- **Observation size**: 191 (qpos + qvel + cvel + phase + last_action)
- **Action scale**: 0.6
- **Control frequency**: ctrl_dt=0.024s (every 3 sim steps at sim_dt=0.008s)

## Quick Start (Automated)

### 1. Export ONNX Models

From the project root:

```bash
uv run validation/export_amp_onnx.py \
  logs/20260205-150119-exp2-mimickit-full \
  logs/20260205-152910-exp3-mimickit-small-disc \
  logs/20260205-160041-exp4-mimickit-hybrid
```

ONNX files + `_metadata.json` sidecars are saved to `unity_physics_controller/Assets/onnx/`.

### 2. Create Unity Scenes

**Option A — Batch (all ONNX models)**:
1. Open the Unity project (`unity_physics_controller/`)
2. Wait for ONNX import to complete (check Console for errors)
3. Menu → **Artanim → Create All Scenes**
4. Creates one scene per ONNX model in `Assets/Scenes/` (both AMP and DeepMimic)

**Option B — From a specific training run**:
1. Menu → **Artanim → Create Scene from Log...**
2. Select `logs/{experiment}/` folder in the picker
3. The script copies ONNX + C# scripts from `checkpoints/` to the Unity project and creates the scene

`CreateScenesFromMjcf.cs` automatically:
- Reads `mjcf_file` from `_metadata.json` sidecar → imports MJCF skeleton (any humanoid)
- Detects model type (AMP or DeepMimic) from ONNX filename or metadata
- Configures controller from metadata (ref_qpos, ref_qvel, keyframes, action scale, etc.)
- Fixes foot/floor collision filtering (`Contype=1, Conaffinity=1, ConDim=3`)

### 3. Fix Foot Collisions on Existing Scenes

If an avatar falls through the floor, the MjGeom collision flags are wrong:

Menu → **Artanim → Fix Foot Collisions (Current Scene)**

This sets `Contype=1, Conaffinity=1` on foot and floor geoms and `Contype=0, Conaffinity=0` on all other body geoms, matching the MJCF `class="contact"` design.

### 4. Headless Test

```bash
# Full pipeline: run Unity headless + cross-validate with onnxruntime
uv run validation/run_unity_tests.py

# Skip Unity, just validate existing results
uv run validation/run_unity_tests.py --skip-unity
```

Tests each scene for ~3s of simulation. Validates avatar stays upright, moves, and that Sentis actions match onnxruntime within tolerance 2.0.

### 5. Run Demo

1. Open an AMP scene from `Assets/Scenes/`
2. Press Play
3. The character should start walking with the learned motion style

## Manual Scene Setup

If the automated script doesn't work, or you want to customize the scene:

### From Existing DeepMimic Scene

1. **Duplicate** an existing working scene with the MM mink character:
   - Right-click `20251219_DeepMimic-...-MM_mink_dt008_ctrl4.unity` → Duplicate
   - Rename to `AMP_<experiment_name>.unity`

2. **Clean up the scene**:
   - **Delete** all old MuJoCo avatar hierarchies except the one used by the active controller
   - Ensure `Global Settings` GameObject is **enabled** (MuJoCo simulation requires it)
   - Ensure `floor` GameObject is **enabled** (character needs ground to stand on)
   - Set the avatar root body Transform position to **(0, 0)** (not offset like the template's x=7)

3. **Configure ArticharController** on the active character:

   | Field | Value | Notes |
   |-------|-------|-------|
   | `m_Model` (ONNX) | Drag AMP `.onnx` from Assets/onnx | The exported policy |
   | `controlEveryNFrames` | **3** | ctrl_dt=0.024 / sim_dt=0.008 |
   | `actionScale` | **0.6** | Must match training |
   | `_nq` | 54 | Generalized positions |
   | `_nv` | 53 | Generalized velocities |
   | `_nu` | 47 | Actuators |
   | `observedBodiesNames` | MM.Hips, MM.Head, MM.RightHand, MM.LeftHand, MM.RightFoot, MM.LeftFoot | End effectors |
   | `observationQPosNoise` | 0 | No noise for demo |
   | `observationQVelNoise` | 0 | No noise for demo |

4. **Save** the scene (Ctrl+S)

### From Scratch

1. Create new scene: File → New Scene → Basic
2. Import the MJCF: Assets → Import MuJoCo Scene → select `20251001_WalkCycleNeutral_MM_mink.xml`
3. Verify the imported scene has `Global Settings` and `floor` GameObjects **enabled**
4. Add empty GameObject named "ArticharController"
5. Add `ArticharController` component
6. Set `rootTransform` to the MJCF root body (`MM.Hips` parent)
7. Configure all fields as in the table above
8. Set `refQPos`, `refQVel`, `defaultPose` from the reference CSV first frame

## Architecture

```
Unity Scene
├── MjScene (MuJoCo simulation)
│   └── MJCF body hierarchy (bones, joints, actuators)
├── ArticharController (observation builder + action applier)
│   ├── GetObs() → [qpos, qvel, cvel, phase, last_action] (191 floats)
│   ├── ArticharInferenceController (Sentis ONNX worker)
│   │   └── ONNX model: obs(191) → continuous_actions(47)
│   └── OnCtrl() → ctrl[i] = defaultPose[i] + 0.6 * action[i]
└── MjRagdoll2Skin (optional skinned mesh visualization)
```

### Observation Vector (191 dimensions)

**Note**: `cinert` (body composite inertia, 60 dims) was removed from observations in March 2026.
It's a constant derived from model mass properties — Unity's float32 scene serialization caused ~7e-6
differences that EmpiricalNormalization amplified ~100,000x, producing ~0.85 action divergence at step 0.
Removing cinert (251→191 dims) eliminates the CPU-Unity gap for LL skeleton (ee gap 54%→0.3%).

| Component | Slice | Size | Source |
|-----------|-------|------|--------|
| Joint positions | qpos[2:54] | 52 | Skip root x,y |
| Joint velocities | qvel[6:53] | 47 | Skip root 6-DOF |
| End-effector cvel | cvel[ee_bodies] | 36 | 6 bodies × 6 (ang+lin vel) |
| Phase encoding | phase + sin/cos | 9 | 1 raw + 4 sin + 4 cos |
| Last action | prev_action | 47 | Previous policy output |

### AMP vs DeepMimic in Unity

The Unity inference pipeline is **identical** for both AMP and DeepMimic:
- Same `ArticharController.cs` and `ArticharInferenceController.cs`
- Same observation space (191 dims) and action space (47 dims)
- Same `ctrl = defaultPose + actionScale * action` formula

The only difference is the ONNX model weights — AMP policies learn more natural motion styles from the discriminator-based style reward.

## Export Script

`validation/export_amp_onnx.py` converts Brax PPO checkpoints to ONNX:

1. Reads `ppo_network_config.json` from the checkpoint (obs_size, action_size, layer dims)
2. Loads Orbax checkpoint (normalizer params + policy weights)
3. Builds equivalent TensorFlow MLP with SiLU activation
4. Transfers JAX weights → TF weights
5. Converts TF → ONNX via tf2onnx (opset 11)
6. Validates: TF output vs ONNX output (max diff < 1e-5)
7. Embeds metadata (training config, experiment name, dimensions)
8. Writes `_metadata.json` sidecar with controller settings for `CreateScenesFromMjcf.cs`

The script does NOT instantiate the MJX environment, so it works on macOS without GPU.

Training also auto-exports ONNX + C# to `logs/{experiment}/checkpoints/` on completion (via `utils.py`). The "Create Scene from Log" menu picks up from there directly.

## Troubleshooting

| Issue | Solution |
|-------|----------|
| MuJoCo simulation doesn't start | Enable the `Global Settings` GameObject — MuJoCo requires it active in the scene |
| Character falls into void (no ground) | Enable the `floor` GameObject — it's the MjGeom ground plane |
| Character falls through floor | Run `Artanim → Fix Foot Collisions` — fixes MjGeom Contype/Conaffinity |
| Character falls immediately (AMP) | Check `actionScale` is 0.6, not 1.0 |
| DeepMimic walker falls to -42m | Phase signal mismatch — never override template's `refQPos`/`referenceAnimationNbKeyframes` |
| Character vibrates/explodes | Check `controlEveryNFrames` matches training (AMP=3, DeepMimic=4) |
| Observation size mismatch | Verify `_nq=54, _nv=53, _nu=47` and correct `observedBodiesNames` |
| ONNX model not found | Reimport: right-click Assets/onnx → Reimport |
| "No Sentis onnx model defined" | Drag ONNX file to the `m_Model` field in Inspector |
| Cross-validation fails | Sentis vs onnxruntime Float32 diffs up to ~1.5 are normal (tolerance: 2.0) |
| Wrong motion style | Each ONNX was trained on 7 diverse styles; behavior varies per reset |
| "Create Scene from Log" finds no ONNX | Ensure training completed (non-debug) — `checkpoints/` needs an `.onnx` file |
