# Training Artichar controllers

All trainers run on one NVIDIA GPU with the MuJoCo Warp backend (`impl=warp`).
Pick the GPU with `CUDA_VISIBLE_DEVICES` and, on Ampere or newer cards, set
`JAX_DEFAULT_MATMUL_PRECISION=highest` to avoid float32 drift on the
50-body skeletons.

```bash
uv sync --all-extras
uv run python -c "import jax; print(jax.default_backend())"   # must print: gpu
```

## Input data

Each motion needs one MJCF file and one reference CSV (one row per frame:
`qpos` then `qvel`). `mjcf_tools/fbx2mj_mink.py` makes both from an Artanim
FBX clip and writes them to `data/MM/` or `data/LL/` as `<stem>_mink.xml`
and `<stem>_mink.csv`. It applies the P6 stiffness fix to the XML in place.
See `mjcf_tools/README.md` for setup and commands. The small fixture in
`tests/fixtures/neutral_mm/` is enough to check that a trainer starts.

MM and LL are the two Artanim skeletons. LL clips train on loop-smoothed
CSVs (`<stem>_mink_smooth.csv`), made by `mjcf_tools/smooth_loop_seam.py`.

PPO runs write to `logs/<env_name>-<timestamp>[-<suffix>]/`: TensorBoard
event files, `config.yaml`, orbax checkpoints, the ONNX policy, and
`checkpoints/reference_metrics.json` (a deterministic MJX rollout from the
first reference frame, comparable with the CPU and Unity evaluations).

## DeepMimic

`learning/train_artichar_ppo.py` trains a PPO policy with DeepMimic tracking
rewards (joint position, joint velocity, centre of mass, end effectors). It
uses absl flags, like upstream's `train_jax_ppo.py`. PPO defaults come from
`learning/artichar_params.py`: upstream's G1 Joystick settings, with 300 M
steps and 10 evaluations for DeepMimic. Any flag overrides them.

```bash
# MM skeleton
CUDA_VISIBLE_DEVICES=0 uv run learning/train_artichar_ppo.py \
  --env_name=ArticharDeepMimicImitationFlatTerrain \
  --mjcf_file=unity_physics_controller/Assets/mujoco_model/20251001_WalkCycleNeutral_MM_mink.xml \
  --ref_data=tests/fixtures/neutral_mm/20251001_WalkCycleNeutral_MM_mink.csv \
  --num_timesteps=100000000 --num_envs=512 --seed=42 --suffix=DM-MM-Neutral

# LL skeleton: LL paths and the smoothed CSV
CUDA_VISIBLE_DEVICES=0 uv run learning/train_artichar_ppo.py \
  --env_name=ArticharDeepMimicImitationFlatTerrain \
  --mjcf_file=unity_physics_controller/Assets/mujoco_model/20251001_WalkCycleNeutral_LL_mink.xml \
  --ref_data=mujoco_playground/_src/locomotion/artichar/datasets/fbx/artanim/LL/20251001_WalkCycleNeutral_LL_mink.csv \
  --num_timesteps=100000000 --num_envs=512 --seed=42 --suffix=DM-LL-Neutral
```

Useful flags:

| Flag | Effect |
|---|---|
| `--mjcf_file`, `--ref_data` | Skeleton and reference motion |
| `--impl=jax` | Pure-JAX MJX, for machines without a CUDA GPU (slow) |
| `--num_timesteps`, `--num_envs`, `--num_evals` | Training length and batch |
| `--num_videos=0` | Skip the evaluation videos |
| `--play_only --load_checkpoint_path=logs/<run>/checkpoints` | Replay a trained policy |

`learning/conf/release_dm_{mm,ll}.yaml` record the flags and motion list of
the published runs. They are notes, not Hydra configs.

## AMP

`learning/train_artichar_amp.py` trains with Adversarial Motion Priors: a
discriminator learns to tell reference transitions from policy transitions,
and its score is the style reward. It uses Hydra configs in `learning/conf/`:
`config.yaml` holds the defaults, `motion/` one file per clip, and `env/`,
`reward/`, `noise/` the environment settings. Override any value on the
command line with `key=value`. Run it from `learning/`.

```bash
cd learning
# MM skeleton (discriminator dropout 0.3, pure style reward)
CUDA_VISIBLE_DEVICES=0 uv run train_artichar_amp.py \
  --config-name=release_amp_mm motion=walkcycle_neutral_mm_mink
# LL skeleton (smoothed CSVs, task reward weight 0.05)
CUDA_VISIBLE_DEVICES=0 uv run train_artichar_amp.py \
  --config-name=release_amp_ll_smooth motion=walkcycle_neutral_ll_mink_smooth
```

Pure style reward fails on three MM clips. Mix in the DeepMimic task reward:

| Clip | Overrides | Why |
|---|---|---|
| Fashion (MM) | `amp.task_reward_weight=0.3 amp.style_reward_weight=0.7` | loop seam |
| Angry (MM) | `amp.task_reward_weight=0.3 amp.style_reward_weight=0.7` | falls in Unity |
| Wounded (MM) | `amp.task_reward_weight=0.5 amp.style_reward_weight=0.5` | temporal aliasing |
| Fashion (LL) | `amp.ref_noise_std=0.02` | loop seam |

`--debug` runs a few steps with small batches to check a config. A sweep uses
Hydra's multirun: `--multirun amp.style_reward_scale=1.0,2.0,3.0`. Runs go
to `logs/<timestamp>-<env name>/`.

## ADD

ADD (Adversarial Differential Discriminator) uses the same trainer and the
same environment as AMP. Its discriminator sees the displacement between the
reference and the policy, `[ref(t) - agent(t), ref(t+1) - agent(t+1)]`, and
the only "real" sample is the zero vector: perfect tracking. `amp.use_add=true`
turns it on.

The ADD displacement now uses the previous and current reference frames; the
published ADD runs used the current frame for both halves (fixed in 2026-10),
so retrained ADD numbers may differ slightly.

```bash
cd learning
CUDA_VISIBLE_DEVICES=0 uv run train_artichar_amp.py --config-name=release_add_mm
CUDA_VISIBLE_DEVICES=0 uv run train_artichar_amp.py --config-name=release_add_ll \
  motion=walkcycle_angry_ll_mink_smooth
```

Both release configs mix in a small DeepMimic task reward
(`amp.task_reward_weight=0.05`, `amp.style_reward_weight=0.95`). The zero
vector is easy to separate from any policy sample, so the discriminator
reaches 100 % accuracy after about 22 M steps and its reward stops carrying
a gradient. With pure style the policy then stalls (MM imitation position
reward 0.54). The task reward keeps a gradient after that point (MM 0.875).

## Joystick

The Joystick environment plays the reference clip while the policy follows a
velocity command (forward, sideways, yaw rate) sampled during training. The
command is appended to the observation (194 values instead of 191). The
production setting ("D4fix") adds smooth commands and a bidirectional phase,
so the clip can play backwards when the command points against it.


```bash
# MM skeleton ({motion} is the clip stem, e.g. 20251001_WalkCycleNeutral)
CUDA_VISIBLE_DEVICES=0 uv run learning/train_artichar_ppo.py \
  --env_name=ArticharDeepMimicJoystickFlatTerrain \
  --mjcf_file=data/LL/20251002_WalkCycleHappy_LL_mink.xml \
  --ref_data=data/LL/20251002_WalkCycleHappy_LL_mink.csv \
  --anchor_relative --phase_speed --exclude_root_vel --smoothness_jerk=-0.01 \
  --cmd_smoothing=0.5 --bidir_phase \
  --num_timesteps=100000000 --num_evals=5 --num_videos=0
# LL skeleton: same flags, LL paths and data/LL/{motion}_LL_mink_smooth.csv
```

The example above assumes you have previously generated the training data by  using the instruction suggested in [mjcf_tools/README.md](../../mjcf_tools/README.md)




| Flag | Effect |
|---|---|
| `--anchor_relative` | Track the centre of mass (height only) and end effectors relative to the root |
| `--phase_speed` | Play the clip faster or slower with the commanded speed |
| `--exclude_root_vel` | Leave the root out of the joint-velocity reward |
| `--smoothness_jerk=-0.01` | Penalise jerky actions |
| `--cmd_smoothing=0.5` | Low-pass the command (half-life in seconds) |
| `--bidir_phase` | Signed playback speed: stop, reverse, strafe |

ADD with a joystick command uses the AMP trainer and
`ArticharADDJoystickFlatTerrain`, with a larger task weight (0.3) because the
tracking rewards need a gradient:

```bash
cd learning
CUDA_VISIBLE_DEVICES=0 uv run train_artichar_amp.py --config-name=release_add_joystick_mm
CUDA_VISIBLE_DEVICES=0 uv run train_artichar_amp.py --config-name=release_add_joystick_ll
```

The plain DeepMimic Joystick policy is the more stable one: in our runs it
survived 100 % of episodes against 72 % for ADD-Joystick.
`validation/joystick_commands.json` is the 24 s command schedule (8 segments)
that the validation tools replay.
