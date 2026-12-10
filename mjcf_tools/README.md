# MJCF tools

These tools turn an Artanim FBX clip into the two files a trainer reads: an
MJCF model and a reference CSV (one row per frame, `qpos` then `qvel`).

| File | Purpose |
|------|---------|
| `fbx2mj_mink.py` | FBX to MJCF and CSV, with Blender (`bpy`) and Mink IK. Applies the P6 stiffness fix. |
| `mjcf_identification.py` | Joint dynamics report, the stiffness fix on its own, tuning sweeps. |
| `smooth_loop_seam.py` | Blends the last and first frames of a CSV into `<stem>_smooth.csv` (LL clips). |
| `scale_actuators.py` | Copy of an MJCF with scaled actuator gains on chosen joints. |

## Setup

`uv sync --all-extras` installs the converter (`fbx` extra, `bpy` 4.4 on
Python 3.11) in the same environment as the trainers. Check it with
`uv run python -m pytest tests/test_fbx2mj.py`.

## Convert the walks

Inputs come from the `animations/` submodule. With no arguments the
converter reads the eight MM walk cycles and writes to `data/MM/`. An LL
T-pose sends the output to `data/LL/`.

```bash
uv run mjcf_tools/fbx2mj_mink.py             # MM walks -> data/MM/

# The 8 LL clips the motion configs use (20251001/02/08, not the 20251023 retakes)
uv run mjcf_tools/fbx2mj_mink.py \
  --fbx-tpose animations/Runtime/LL/20251022_T-Pose_LL.fbx \
  --fbx-animation "animations/Runtime/LL/2025100[128]_WalkCycle*_LL.fbx"   # -> data/LL/

uv run mjcf_tools/smooth_loop_seam.py --all-ll   # data/LL/*_mink_smooth.csv
```

Per clip the converter writes `<stem>_mink.xml`, `<stem>_mink.csv` and a
preview `<stem>_mink.mp4`. The trainers' motion configs point at these
paths. LL clips train on the `_mink_smooth.csv` files.

Generic options, off by default: `--props` adds static MJCF geoms to the
scene (and keeps world coordinates), `--toe-joint` adds a toe hinge with a
colliding toe box, `--world-frame` skips the first-frame recentering.

## P6 stiffness fix

The converter takes joint stiffness from HumEnv defaults. On about 14 of 42
joints the passive spring is stronger than the actuator gain `kp`, so the
policy has little effect on them. The fix caps stiffness at
`max(2, 0.1 * kp)` wherever `stiffness > 0.5 * kp`. It won the P1-P7
parameter sweep and raised position tracking by about 4.8 % for every method
on both skeletons.

The converter applies it in place as the last step of XML generation
(`--no-fix-stiffness` skips it). To apply it to an existing model:

```bash
uv run mjcf_tools/mjcf_identification.py model.xml --fix-stiffness --output model_fixed.xml
```
