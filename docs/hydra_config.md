# Hydra Configuration Guide

This document describes the Hydra configuration system used for AMP training.

## Overview

The training script `learning/train_jax_amp.py` uses [Hydra](https://hydra.cc/) for configuration management. Hydra provides:

- **Hierarchical config composition**: Combine multiple YAML files
- **CLI overrides**: Change any parameter from the command line
- **Sweeps**: Run hyperparameter searches easily
- **Automatic logging**: Output directory management

## Config Structure

```
learning/conf/
├── config.yaml          # Main config with defaults
├── debug.yaml           # Fast iteration config
├── sweep_example.yaml   # Hyperparameter sweep example
├── env/
│   └── artichar.yaml    # Environment parameters
├── reward/
│   └── deepmimic.yaml   # Reward scales
├── noise/
│   └── default.yaml     # Observation noise
└── motion/
    ├── walkcycle_relaxed_mm.yaml       # Motion: Relaxed walk
    └── walkcycle_neutral_mm_mink.yaml  # Motion: Neutral walk (FBX)
```

## Config Groups

### Environment (`env/`)

Simulation and control parameters:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `ctrl_dt` | 0.024 | Control timestep (~42Hz) |
| `sim_dt` | 0.008 | Simulation timestep (125Hz) |
| `action_scale` | 0.6 | Action scaling factor |
| `episode_length` | 1000 | Maximum episode steps |
| `impl` | warp | Backend: `warp` or `jax` |

### Reward (`reward/`)

DeepMimic reward scales:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `imitation_pos` | 5.0 | Joint position tracking |
| `imitation_vel` | 1.0 | Joint velocity tracking |
| `imitation_com` | 1.0 | Center of mass tracking |
| `imitation_endeffector` | 1.5 | End-effector tracking |
| `feet_slip` | -0.25 | Foot skating penalty |
| `termination` | -100.0 | Termination penalty |

### Noise (`noise/`)

Observation noise for domain randomization:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `level` | 1.0 | Master noise level (0 = off) |
| `scales.joint_pos` | 0.01 | Joint angle noise (rad) |
| `scales.joint_vel` | 0.02 | Joint velocity noise |
| `scales.gravity` | 0.02 | Gravity vector noise |

### Motion (`motion/`)

Motion capture files to imitate:

| Parameter | Description |
|-----------|-------------|
| `mjcf_file` | MuJoCo XML model path |
| `ref_data` | Reference motion CSV path |
| `nconmax` | Max contact points |
| `njmax` | Max joint constraints |

## Usage Examples

### Basic Training

```bash
# Default config
cd learning && python train_jax_amp.py

# Debug mode (fast iteration)
python train_jax_amp.py --config-name=debug
```

### Parameter Overrides

```bash
# Override single parameter
python train_jax_amp.py ppo.num_envs=2048

# Override multiple parameters
python train_jax_amp.py \
  ppo.num_envs=2048 \
  amp.style_reward_scale=3.0 \
  ppo.learning_rate=1e-4

# Override nested parameters
python train_jax_amp.py reward.scales.imitation_pos=10.0
```

### Switching Configs

```bash
# Use different motion
python train_jax_amp.py motion=walkcycle_neutral_mm_mink

# Disable noise
python train_jax_amp.py noise.level=0.0

# Pure AMP (no task reward)
python train_jax_amp.py amp.task_reward_weight=0.0

# Task + Style (goal-directed with style)
python train_jax_amp.py \
  amp.task_reward_weight=0.5 \
  amp.style_reward_weight=0.5
```

### Hyperparameter Sweeps

```bash
# Grid search over style reward scale
python train_jax_amp.py --multirun \
  amp.style_reward_scale=1.0,2.0,3.0

# Multi-parameter sweep
python train_jax_amp.py --multirun \
  amp.style_reward_scale=1.0,2.0,3.0 \
  amp.gradient_penalty=5.0,10.0,20.0 \
  ppo.learning_rate=1e-4,3e-4
```

## Adding New Motions

1. Create a new motion config file:

```yaml
# learning/conf/motion/my_motion.yaml
mjcf_file: path/to/model.xml
ref_data: path/to/motion.csv
nconmax: 65536
njmax: 480
```

2. Use it in training:

```bash
python train_jax_amp.py motion=my_motion
```

## Config → ml_collections Conversion

The training script converts Hydra's `DictConfig` to `ml_collections.ConfigDict` using `build_env_config()`. This is necessary because:

1. Brax/MuJoCo Playground use `ml_collections` internally
2. Hydra provides better CLI ergonomics
3. The conversion ensures compatibility with both systems

## Output Directory

Hydra automatically creates timestamped output directories:

```
logs/
└── 20260121-143052-ArticharAMPImitation-v0/
    ├── .hydra/
    │   ├── config.yaml      # Resolved config
    │   ├── hydra.yaml       # Hydra settings
    │   └── overrides.yaml   # CLI overrides
    ├── checkpoints/
    │   ├── env_config.json  # ml_collections format
    │   └── hydra_config.yaml
    └── train_jax_amp.log
```

## W&B Integration

The config is automatically logged to Weights & Biases:

- **Flat config**: All parameters with `/`-separated keys
- **Artifact**: Full YAML config for reproducibility
- **Tags**: Environment name, motion name, "amp"

Disable W&B:
```bash
python train_jax_amp.py logging.use_wandb=false
```

## Testing

### Smoke Test

Run the config smoke test to validate configuration without full training:

```bash
cd learning && python test_amp_config.py
```

This validates:
1. Hydra config loading and parsing
2. Conversion to ml_collections ConfigDict
3. MJCF file exists
4. Reference motion file exists
5. Environment registered in registry

### Full Training Test

For full training test (requires GPU for reasonable speed):

```bash
# Debug mode (reduced parameters)
python train_jax_amp.py --config-name=debug

# Note: debug mode uses impl=jax for CPU compatibility
# Production uses impl=warp which requires CUDA GPU
```

### Claude Code Hook

A post-edit hook automatically runs the smoke test when `learning/conf/**/*.yaml` files are modified. This ensures config changes don't break the training pipeline.

## Best Practices

1. **Don't modify `config.yaml` directly** for experiments. Use CLI overrides or create new config files.

2. **Use `debug.yaml` for testing** before long training runs:
   ```bash
   python train_jax_amp.py --config-name=debug
   ```

3. **Create motion-specific configs** for different characters/animations.

4. **Use sweeps for hyperparameter tuning** rather than manual iteration.

5. **Keep reward scales in `reward/`** for easy comparison between experiments.

6. **Run smoke test after config changes**:
   ```bash
   python test_amp_config.py
   ```
