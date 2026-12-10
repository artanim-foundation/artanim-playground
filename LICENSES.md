# Licences

This repository is a fork of
[google-deepmind/mujoco_playground](https://github.com/google-deepmind/mujoco_playground).

## Artanim contributions

| What | Licence |
|---|---|
| Source code: Python, C#, shell scripts, YAML configs, MJCF generators, Unity scripts | Apache-2.0 ([LICENSE](LICENSE)), as upstream |
| Artanim motion capture (`animations/` submodule) | CC BY-NC 4.0, Artanim Foundation |
| Data derived from that motion capture: MJCF skeletons, reference CSVs, recorded trajectories, paper data (`validation/paper_data/`, `validation/deepmimic/results/`, `validation/web_results/`, `tests/fixtures/`) | CC BY-NC 4.0, Artanim Foundation |
| Trained policies: `checkpoints/`, `unity_physics_controller/Assets/onnx/`, `modular_agents_envs/**/*.onnx` | CC BY-NC 4.0, Artanim Foundation ([checkpoints/LICENSE.md](checkpoints/LICENSE.md)) |
| Paper sources and PDFs (`papers/`) | Copyright of the authors |


CC BY-NC 4.0 legal code: <https://creativecommons.org/licenses/by-nc/4.0/legalcode>.

## Upstream

All upstream MuJoCo Playground files: Apache-2.0, Copyright DeepMind
Technologies Limited. Upstream terrain textures `rocky_texture.png` come from
Polyhaven "rock_face" (CC0). MuJoCo Menagerie models are downloaded at run
time and keep their own licences.

## Third-party code and data in Artanim files

| Path | Origin | Licence |
|---|---|---|
| `mujoco_playground/_src/agents/amp/ppo_amp_train.py` | Brax PPO trainer | Apache-2.0, The Brax Authors |
| `mujoco_playground/_src/locomotion/artichar/{base,constants,joystick,randomize}.py`, `learning/train_artichar_ppo.py` | MuJoCo Playground | Apache-2.0, DeepMind |
| `mujoco_playground/_src/agents/amp/losses.py`, `train.py` | Formulas from MimicKit (Apache-2.0) and amp-rsl-rl (BSD-3-Clause); no code copied | Apache-2.0 |
| `mjcf_tools/fbx2mj_mink.py` actuator gains | Numeric values from [HumEnv](https://github.com/facebookresearch/humenv) `robot.xml` | HumEnv is CC BY-NC 4.0 |
| `modular_agents_envs/Runtime/Scripts/Utils.cs` | [modular-agents](https://github.com/Balint-H/modular-agents), Bálint Hodossy | Apache-2.0 |
| `modular_agents_envs/Runtime/Plugins/DebugGUI/` | [DebugGUIGraph](https://github.com/WeaverDev/DebugGUIGraph), Isar Arason (WeaverDev) | MIT ([LICENSE.md](modular_agents_envs/Runtime/Plugins/DebugGUI/LICENSE.md)) |
| `modular_agents_envs/Runtime/Scripts/SmoothFollow.cs` | Derived from the Unity Standard Assets `SmoothFollow` script | Unity Companion License |
| `modular_agents_envs/Runtime/RecordingScriptsAnimControllers/35_18_CMU_jogging.fbx` | CMU Graphics Lab Motion Capture Database | Free use and inclusion with credit, see below |

The data used in this project was obtained from mocap.cs.cmu.edu. The
database was created with funding from NSF EIA-0196217.

## Dependencies not stored here

Python packages (`pyproject.toml`, `uv.lock`) and Unity packages
(`Packages/manifest.json`: `org.mujoco` and `bin.mujoco` Apache-2.0,
`com.github.modular-agents.*` Apache-2.0, `com.github.asus4.onnxruntime` MIT,
`com.unity.*` Unity Companion License) are fetched by their package managers
and keep their own licences.
