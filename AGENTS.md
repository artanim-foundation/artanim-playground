# AGENTS.md

Artanim Playground is a fork of [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground)
that trains physics-based humanoid characters to imitate motion capture
clips, then runs the policies in Unity. Methods: DeepMimic (PPO tracking
rewards), AMP and ADD (adversarial style rewards), and a Joystick variant
that follows a velocity command. Skeletons: MM and LL (Artanim rigs).

Details live in `docs/artichar/`: [training.md](docs/artichar/training.md),
[metrics.md](docs/artichar/metrics.md), [unity.md](docs/artichar/unity.md),
and in [mjcf_tools/README.md](mjcf_tools/README.md).

## Layout

| Path | Content |
|---|---|
| `mujoco_playground/_src/locomotion/artichar/` | Environments: DeepMimic `imitation.py`, AMP/ADD `amp_*.py`, `joystick.py` |
| `mujoco_playground/_src/agents/amp/` | Discriminator, losses, AMP/ADD PPO trainer |
| `learning/train_artichar_ppo.py` | DeepMimic and Joystick trainer (absl flags) |
| `learning/train_artichar_amp.py`, `learning/conf/` | AMP / ADD trainer (Hydra configs, `release_*.yaml`) |
| `mjcf_tools/` | FBX → MJCF + reference CSV, P6 stiffness fix |
| `validation/` | CPU replay, metrics, ONNX export, Unity pipeline, paper figures |
| `unity_physics_controller/` | Unity project for our policies |
| `unity_modular_agents/`, `modular_agents_envs/` | Modular Agents baseline (Unity) |
| `animations/` | Submodule with the FBX clips (CC BY-NC 4.0) |
| `checkpoints/` | Seven demo policies (Neutral walk) and the 32 DM/ADD web viewer policies, see its README |
| `validation/deepmimic/results/`, `validation/web_results/`, `validation/paper_data/` | Paper data (inputs of the figure scripts) |
| `papers/preprint/` | Paper source and figures |
| `website/` | Project page (own LICENSE file) |
| `web_viewer/` | Browser and VR viewer for the policies (MuJoCo WASM + ONNX), static Hugging Face Space, see its README |
| `notebooks/` | `train_artichar_colab.ipynb`: train a DeepMimic policy on Colab and package it for the viewer |
| `tests/` | pytest suite (CPU or one GPU; `conftest.py` pins `CUDA_VISIBLE_DEVICES=0`) |

## Setup

```bash
uv sync --all-extras          # Python 3.11, FBX included; never `uv pip install`
uv run python -c "import jax; print(jax.default_backend())"   # gpu on a CUDA box
uv run python -m pytest tests/ -q
git submodule update --init   # animations/ FBX clips, only to convert clips
```

`uv pip install` ignores `uv.lock` and re-resolves; it mixed a newer
TensorFlow with the locked protobuf and broke imports. Never hand-edit
`uv.lock`. Upgrade mujoco and mujoco-mjx together:
`uv lock --upgrade-package mujoco --upgrade-package mujoco-mjx`, then
`uv run python -m pytest tests/test_mujoco_mjx_compat.py`.

## Train any FBX clip

1. Put the FBX in the `animations/` submodule (or point at any FBX path).
2. Convert:
   `uv run mjcf_tools/fbx2mj_mink.py --fbx-tpose <tpose.fbx> --fbx-animation <clip.fbx>`
   → `data/{MM,LL}/<stem>_mink.{xml,csv}` with the P6 fix applied. LL clips:
   `uv run mjcf_tools/smooth_loop_seam.py --all-ll`.
3. Train (one GPU, `CUDA_VISIBLE_DEVICES=0`):

```bash
# DeepMimic
uv run learning/train_artichar_ppo.py --env_name=ArticharDeepMimicImitationFlatTerrain \
  --mjcf_file=data/MM/<stem>_mink.xml --ref_data=data/MM/<stem>_mink.csv \
  --num_timesteps=100000000
# Joystick (D4fix)
uv run learning/train_artichar_ppo.py --env_name=ArticharDeepMimicJoystickFlatTerrain \
  --mjcf_file=... --ref_data=... --anchor_relative --phase_speed --exclude_root_vel \
  --smoothness_jerk=-0.01 --cmd_smoothing=0.5 --bidir_phase --num_timesteps=100000000
# AMP / ADD (from learning/, a motion config in learning/conf/motion/)
cd learning && uv run train_artichar_amp.py --config-name=release_amp_mm motion=<motion>
cd learning && uv run train_artichar_amp.py --config-name=release_add_mm motion=<motion>
```

Per-clip overrides and all flags: `docs/artichar/training.md`. Skill:
`.agents/skills/train-fbx/SKILL.md`.

## Evaluate and deploy

```bash
uv run validation/eval_policy.py logs/<run>                     # CPU replay
uv run validation/eval_policy.py logs/<run> --commands validation/joystick_commands.json
uv run validation/export_amp_onnx.py logs/<run>                 # ONNX → Unity Assets/onnx/
uv run validation/run_validation_pipeline.py logs/<run> [--skip-unity]
uv run validation/deepmimic/compare_ref.py logs/<run>           # fidelity metrics (AFI, ...)
uv run validation/paper_ieeevr_pipeline.py                      # paper figures + table 1
```

Unity scenes: editor menu **Artanim → Create Scene from Log...**. Skill:
`.agents/skills/validate-unity/SKILL.md`.

## Demo checkpoints

`checkpoints/{dm,amp,add}_{mm,ll}_neutral` and `checkpoints/joystick_mm_neutral`.
Any command that takes `logs/<run>` also takes `checkpoints/<name>`. Use
`--output-dir` with `eval_policy.py` so the archived metrics stay unchanged.

## Pitfalls

- Two GPUs on the training box: always set `CUDA_VISIBLE_DEVICES`. On
  Ampere or newer, set `JAX_DEFAULT_MATMUL_PRECISION=highest`.
- The environments default to `impl=warp`, which needs CUDA. On CPU or
  macOS pass `--impl=jax` (slow, for smoke tests only).
- The first environment load clones `mujoco_menagerie` (about 2 GB) into
  `mujoco_playground/external_deps/`.
- The environment is Python 3.11 (`.python-version`) because `bpy` 4.4 has
  wheels for 3.11 only. Importing `bpy` prints
  `numpy.core.multiarray failed to import` (it was built against NumPy 1);
  the conversion is unaffected (`tests/test_fbx2mj.py`).
- The CUDA JAX extra has a Linux-only marker in `pyproject.toml`; macOS gets
  CPU JAX.
- ADD: the displacement now uses the previous and current reference frames.
  The published ADD runs used the current frame twice, so retrained ADD
  numbers can differ slightly.
- Keep the orbax step of any run that appears in a figure or the paper. It
  cannot be rebuilt without retraining. See `.agents/skills/checkpoints/SKILL.md`.
- `logs/`, `checkpoints/`, `data/` and `validation/deepmimic/results/` are
  ignored. Paper data and the demo dirs in `checkpoints/` are force-added
  (`git add -f`).
- JAX code in environments must stay JIT-compatible: no Python control flow
  on traced values. Quaternions are `[w, x, y, z]`.

## Upstream merges

Our code lives in new files. It edits only these upstream files:
`pyproject.toml` (extras, Linux-only CUDA marker), `uv.lock`, `.gitignore`,
`.gitattributes`, `README.md` (top section only). To take upstream changes:

```bash
git fetch upstream && git merge upstream/main
```

Resolve conflicts only in those files, re-run `uv lock` instead of editing
`uv.lock`, then run the full test suite. Do not edit other upstream files;
add a new file or a wrapper instead.
