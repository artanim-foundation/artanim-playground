# Unity deployment

A trained policy runs in Unity as a real-time character controller: MuJoCo
physics through the MuJoCo Unity plugin, policy inference through Sentis
(ONNX). Only the policy network ships. The AMP/ADD discriminator stays in
training.

| Directory | Content |
|---|---|
| `unity_physics_controller/` | Unity project for our policies (DeepMimic, AMP, ADD, Joystick): `ArticharController`, scene builder, headless test. Demo scenes for the Neutral walk. |
| `unity_modular_agents/` | Unity project for the Modular Agents baseline (DReCon and DeepMimic, ML-Agents). |
| `modular_agents_envs/` | Unity package with the Modular Agents ragdolls and trained controllers, used by `unity_modular_agents/`. `config/` holds the ML-Agents training configs. |

Setup (Unity 6000.3, macOS dylib step) is in `unity_physics_controller/README.md`.

## From a run to a scene

1. Export: `uv run validation/export_amp_onnx.py logs/{experiment}` writes the
   ONNX and a `_metadata.json` sidecar to `unity_physics_controller/Assets/onnx/`.
2. Create the scene in the Unity editor:
   **Artanim → Create All Scenes** (one scene per ONNX in `Assets/onnx/`), or
   **Artanim → Create Scene from Log...** (pick `logs/{experiment}/`).

`Assets/Editor/CreateScenesFromMjcf.cs` reads `mjcf_file` from the metadata
and imports that MJCF skeleton, so any humanoid works (MM, LL, ...). It
detects the policy type and sets the controller from the metadata: reference
qpos/qvel, action scale, control period, joystick inputs. Metadata priority:
`_metadata.json` > `env_config.json` > Hydra YAML > defaults. If a character
falls through the floor, run **Artanim → Fix Foot Collisions**.

## Joystick demo scene

`unity_physics_controller/` has no scene for the Joystick demo yet. To make
one, open the project in the Unity editor, run
**Artanim → Create Scene from Log...** and pick `checkpoints/joystick_mm_neutral/`.
The builder copies its ONNX into `Assets/onnx/`, reads the metadata (MJCF,
reference motion, joystick inputs) and saves the scene in `Assets/Scenes/`.
Then `uv run validation/run_validation_pipeline.py checkpoints/joystick_mm_neutral`
runs the headless test with the joystick command schedule.

## Headless test and validation

```bash
uv run validation/run_validation_pipeline.py logs/{experiment}               # 5 steps
uv run validation/run_validation_pipeline.py logs/{experiment} --skip-unity  # CPU only
uv run validation/run_unity_tests.py          # Unity batch mode + onnxruntime cross-check
uv run validation/render_amp_video.py         # MP4 from the recorded Unity qpos
```

The pipeline exports the ONNX, runs the CPU rollout (MuJoCo C + onnxruntime),
creates the scene (`CreateScenesFromMjcf.CreateAllScenesBatch`), runs it
headless (`TestAMPMotion.RunHeadlessTest`, qpos to `Exports/`) and writes
`validation_report.json`: MJX vs CPU vs Unity, primary metrics within 2σ,
stability within 3σ. Joystick runs (env name contains `Joystick`) replay
`validation/joystick_commands.json` and report with `validate_joystick.py`.
Sentis and onnxruntime action differences up to about 1.5 are normal float32
noise (threshold 2.0). Metric definitions: [metrics.md](metrics.md).

## Modular Agents baseline

The paper compares our controllers with Modular Agents (DReCon and
DeepMimic controllers trained with ML-Agents on the same LL and MM
ragdolls). Open `unity_modular_agents/`. It loads `modular_agents_envs/` and
the `animations/` submodule as local packages. Its scenes export CSVs with
`PHY_pos_*` / `REF_pos_*` columns, which
`validation/evaluate_animation_fidelity_unity.py` reads directly (it aligns
the time offset between reference and result).
