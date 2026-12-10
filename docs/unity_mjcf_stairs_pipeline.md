# Stairs: FBX → MJCF → Unity edit → MJX training → Unity

Train a physics character on a clip bound to world props (stairs up / down) with the same
tools as the walks: fbx2mj, the MuJoCo Unity plugin, `train_jax_ppo.py`. The walk pipeline is
unchanged: fbx2mj and the training only switch to the stairs settings for stair clips.

```bash
DATA=mujoco_playground/_src/locomotion/artichar/datasets/fbx/artanim

# 1. FBX -> one MJCF with the rig and the stairs + reference CSV (~5 min, GPU).
uv run mjcf_tools/fbx2mj_mink.py --fbx-tpose animations/Runtime/MM/20251029_T-Pose_MM.fbx \
    --fbx-animation animations/Runtime/MM/20251105_StairsCycleUp_MM.fbx --output-dir $DATA/MM
#    LL: --fbx-tpose animations/Runtime/LL/20251022_T-Pose_LL.fbx, clips 20260216_StairsCycle{Up,Down}_LL

# 2. Unity: import $DATA/MM/20251105_StairsCycleUp_MM_mink.xml with the MuJoCo plugin
#    (Assets -> Import MuJoCo Scene), edit the scene as you want, export it with the plugin
#    (Assets -> Export MuJoCo Scene), e.g. to $DATA/MM/20251105_StairsCycleUp_MM_unity.xml.

# 3. Train on the export, as a DeepMimic imitation (~12 min for 100M steps, one RTX 4090).
CUDA_VISIBLE_DEVICES=0 uv run learning/train_jax_ppo.py --env_name=ArticharDeepMimicImitationFlatTerrain \
    --mjcf_file=$DATA/MM/20251105_StairsCycleUp_MM_unity.xml --ref_data=$DATA/MM/20251105_StairsCycleUp_MM_mink.csv \
    --num_timesteps=100000000

# 4. Unity: add an ArticharController to the scene with referenceControl =
#    Assets/ReferenceControl/20251105_StairsCycleUp_MM.json (the training wrote the policy into it
#    if it climbs as often as the reference control alone, and copied the ONNX to Assets/onnx).
#    Press Play.
```

What fbx2mj and the training do for a stair clip (file name contains `Stairs`):

- **fbx2mj** adds the rig's stair geoms (`$DATA/<rig>/Stairs_<rig>/stairs.xml`, one box per
  tread, fitted once from the foot contacts of the capture session) and keeps the clip in
  world coordinates. It adds a toe joint, tunes the rig and computes its reference control
  (below), next to the CSV: `<clip>_mink_ff.npy`, `_fb.npy`, `_control.json`, and the Unity
  table `Assets/ReferenceControl/<clip>.json`. `--props`, `--toe-joint`, `--reference-control`
  do the same for other clips.
- **train_jax_ppo** sees `<clip>_mink_control.json` and trains on the reference control
  (`imitation.REFERENCE_CONTROL`). At the end it runs 16 climbs from the first clip frame with
  and without the policy, and writes the policy into the Unity table only if it is not worse.
- **Unity edits that change the rig** (a stair moved, gains, masses): the training stops and
  prints the command that recomputes the control on the export:
  `uv run mjcf_tools/reference_control.py <export>.xml <clip>_mink.csv --stages ctrl,ff,cem,fb`.

Headless Unity, for tests (no editor): `CreateStairsScene.CreateBatch --clip <clip>` builds
`Assets/Scenes/Stairs-<rig>-<motion>.unity` (plugin import + the mocap mesh + ArticharController)
and `CreateStairsScene.ExportMjcfBatch --clip <clip>` exports it to `<clip>_unity.xml`:

```bash
UNITY=~/Unity/Hub/Editor/6000.3.3f1/Editor/Unity
$UNITY -batchmode -nographics -projectPath unity_physics_controller -executeMethod CreateStairsScene.CreateBatch \
    --clip 20251105_StairsCycleUp_MM -logFile .temp/unity_stairs.log -quit
```

Headless play check (records the root per control step to `Exports/*_diagnostic.json`):
`$UNITY -batchmode -nographics -projectPath unity_physics_controller -executeMethod
ReferenceControlPlayCheck.Run --check-scene Stairs-MM-StairsCycleUp --check-steps 280`.

Checks: `uv run validation/reference_feasibility.py <mjcf> <csv>` (can the rig reach the
clip's torques and poses?), `uv run pytest tests/test_reference_feasibility.py`.

## Reference control

A PD rig that follows the mocap pose sags under gravity and contact loads, and falls on the
stairs. fbx2mj (`mjcf_tools/reference_control.py`, run for stair clips) computes, with no RL,
a control with which the rig follows the clip:

- **Gains** (`mjcf_tools/plant.py`, one set per character in `$DATA/<rig>_plant.json`): kp and
  force limits scaled by body size, s = m g L / 558.8 (MM: s = 1; dynamic similarity, Hof
  1996). Then one factor for all leg actuators, raised until kp covers the clip's
  99th-percentile inverse-dynamics torque at a 0.6 rad lag, over all the character's clips.
  A new clip that raises the gains re-applies them to the older clips and recomputes their
  sidecars. Result: legs MM ×1.99, LL ×2.64 vs the HumEnv gains.
- **Ctrl ranges** widened where the feedforward target leaves the joint range.
- **Feedforward**: inverse-dynamics PD target offsets per frame, corrected by CEM for the
  momentum that the rig's contacts cannot produce.
- **Feedback**: linear gains on the root position and velocity error (CEM).

PPO learns a ±0.05 rad residual on top (at 0.1 rad the trained residual broke the MM climbs). `imitation.REFERENCE_CONTROL` also sets the world-frame
reset, a non-looping clip, native CCD off (with it, MuJoCo Warp lets the feet sink into the
stair boxes) and no foot-foot termination.

## Results (2026-10-07, the commands above, Unity-exported rigs, PPO 100M steps)

| Clip | fbx2mj control, CPU worst root error | Climbs, exact start: control / with PPO | Climbs, reset noise 0.5: control / with PPO | Unity table | Unity play: worst / end root error |
|---|---|---|---|---|---|
| MM up | 3.4 cm | 16 / 16 | 6 / 4 | policy | 5.7 / 4.3 cm |
| MM down | 4.6 cm | 16 / 16 | 14 / 8 | policy | 9.0 / 8.3 cm |
| LL up | 10.9 cm | 16 / **0** (seeds 1, 2) | 5 / 0 | control only | 10.9 / 6.9 cm |
| LL down | 6.4 cm | 16 / 16 | 14 / 12 | policy | 3.0 / 2.1 cm |

- Climbs: out of 16 MJX rollouts from the first clip frame, reaching the last frame standing
  with the root within 15 cm of the reference. Reset noise 0.5: half the training noise.
- Unity play: headless play mode of `Stairs-<rig>-<motion>.unity` with the table; all four climb.
- Unity table: `train_jax_ppo` puts the policy in the table only if it climbs from the exact
  start as often as the control alone; on LL up it did not, so Unity plays the control alone.

PPO adds no robustness over the reference control: it keeps the climb on three clips and loses
it on LL up. At 0.1 rad (instead of 0.05) the residual also broke the MM climbs.

## Limits

- The stair geometry is not detected from the clip: it was fitted once per rig from the whole
  capture session and is stored in `Stairs_<rig>/stairs.xml`. New props need their own geometry.
- The walks were not regenerated or retrained with these options.
- Unity keeps native CCD on, the MJX env turns it off: Unity replays match CPU MuJoCo.
