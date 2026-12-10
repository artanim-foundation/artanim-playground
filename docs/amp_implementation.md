# AMP (Adversarial Motion Priors) implementation

## Overview

This document outlines the implementation plan for adding AMP to Artanim Playground by **extending the Brax PPO training pipeline** in JAX. AMP replaces hand-crafted imitation rewards with a learned discriminator that distinguishes real motion from simulated motion.

**Reference Paper**: [AMP: Adversarial Motion Priors for Stylized Physics-Based Character Control](https://arxiv.org/abs/2104.02180) (Peng et al., 2021)

**Reference Implementation**: [amp-rsl-rl](https://github.com/ami-iit/amp-rsl-rl) (PyTorch, for algorithm structure)

**Branch**: `feature/amp-imitation-learning`

## Design decisions

1. **Extend Brax, don't fork**: Create `brax.training.agents.amp` module that reuses PPO components
2. **Single backward pass**: Combine PPO + discriminator losses (like amp-rsl-rl)
3. **State transitions as input**: Discriminator takes `(s, s')` concatenated pairs
4. **Style reward**: `reward_scale * softplus(logit)` formulation
5. **R1 gradient penalty**: On expert samples only for stability

## Architecture changes

```
Current (DeepMimic):
┌─────────────┐      ┌───────────────┐      ┌──────────────┐
│   Policy    │──────│  Environment  │──────│   Rewards    │
│   (Actor)   │ act  │   (MJX/Warp)  │ obs  │ (Hand-craft) │
└─────────────┘      └───────────────┘      └──────────────┘

Proposed (AMP) - Extending Brax PPO:
┌─────────────────────────────────────────────────────────────┐
│                    brax.training.agents.amp                 │
├─────────────────────────────────────────────────────────────┤
│  ┌─────────────┐      ┌───────────────┐                     │
│  │   Policy    │──────│  Environment  │                     │
│  │ (PPO Actor) │ act  │   (MJX/Warp)  │                     │
│  └─────────────┘      └───────┬───────┘                     │
│         │                     │ (s, s')                     │
│         │              ┌──────▼───────┐                     │
│         │              │ AMP Obs Fn   │                     │
│         │              └──────┬───────┘                     │
│         │                     │                             │
│  ┌──────▼───────┐      ┌──────▼───────┐    ┌─────────────┐  │
│  │  PPO Loss    │      │Discriminator │────│Expert Motion│  │
│  │  (Clipped)   │      │  D(s,s')     │    │  Dataset    │  │
│  └──────┬───────┘      └──────┬───────┘    └─────────────┘  │
│         │                     │                             │
│         └────────┬────────────┘                             │
│           ┌──────▼───────┐                                  │
│           │Combined Loss │  L = L_ppo + L_disc              │
│           │ Single Pass  │                                  │
│           └──────────────┘                                  │
└─────────────────────────────────────────────────────────────┘
```

## Implementation

### 1. AMP Observation Extraction
**File**: `mujoco_playground/_src/locomotion/artichar/amp_obs.py`

Extract AMP observation states from simulation data. The discriminator takes **state transitions (s, s')** as input, where:
- `s` = state at time t
- `s'` = state at time t+1

This allows the discriminator to learn motion dynamics, not just static poses.

```python
@dataclass
class AMPObsConfig:
    """Configuration for AMP observation features."""
    include_joint_pos: bool = True
    include_joint_vel: bool = True
    include_root_vel: bool = True      # Local frame
    include_root_angvel: bool = True   # Local frame
    include_ee_pos: bool = True        # Local to root
    ee_body_names: Sequence[str] = ('lfoot', 'rfoot', 'lhand', 'rhand', 'head')

def compute_amp_obs_single(
    data: mjx.Data,
    model: mjx.Model,
    config: AMPObsConfig,
) -> jax.Array:
    """Compute AMP observation for a single state.

    Features are in root-local frame for translation invariance.
    """
    obs_parts = []

    if config.include_joint_pos:
        # Joint positions (exclude 7-DOF root)
        joint_pos = data.qpos[7:]
        obs_parts.append(joint_pos)

    if config.include_joint_vel:
        # Joint velocities (exclude 6-DOF root)
        joint_vel = data.qvel[6:]
        obs_parts.append(joint_vel)

    # Root frame for local coordinates
    root_pos = data.xpos[root_body_id]
    root_rot = data.xquat[root_body_id]

    if config.include_root_vel:
        # Root linear velocity in local frame
        local_root_vel = rotate_to_local(data.qvel[:3], root_rot)
        obs_parts.append(local_root_vel)

    if config.include_root_angvel:
        # Root angular velocity in local frame
        local_root_angvel = rotate_to_local(data.qvel[3:6], root_rot)
        obs_parts.append(local_root_angvel)

    if config.include_ee_pos:
        # End-effector positions relative to root
        ee_ids = [model.body(name).id for name in config.ee_body_names]
        ee_pos = data.xpos[ee_ids]
        local_ee_pos = jax.vmap(lambda p: rotate_to_local(p - root_pos, root_rot))(ee_pos)
        obs_parts.append(local_ee_pos.flatten())

    return jp.concatenate(obs_parts)

def compute_amp_obs_transition(
    data: mjx.Data,
    prev_data: mjx.Data,
    model: mjx.Model,
    config: AMPObsConfig,
) -> jax.Array:
    """Compute AMP observation as (s, s') concatenation.

    Input to discriminator: [obs(t), obs(t+1)]
    This captures motion dynamics, not just poses.
    """
    obs_t = compute_amp_obs_single(prev_data, model, config)
    obs_tp1 = compute_amp_obs_single(data, model, config)
    return jp.concatenate([obs_t, obs_tp1])
```

### 2. Motion Dataset Loader
**File**: `mujoco_playground/_src/locomotion/artichar/amp_dataset.py`

Convert reference motion data to AMP observation format:

```python
class AMPDataset:
    """Dataset of AMP observations from reference motions."""

    def __init__(
        self,
        ref_data: jax.Array,  # [T, nq+nv] reference trajectory
        model: mjx.Model,
        dt: float,
    ):
        self.amp_obs = self._precompute_amp_observations(ref_data, model)
        self.num_frames = len(self.amp_obs)

    def sample(self, rng: jax.Array, batch_size: int) -> jax.Array:
        """Sample random AMP observations from dataset."""
        indices = jax.random.randint(rng, (batch_size,), 0, self.num_frames)
        return self.amp_obs[indices]
```

### 3. Discriminator Network
**File**: `mujoco_playground/_src/agents/amp/networks.py`

> **Note**: Implemented as a local module (`mujoco_playground/_src/agents/amp/`) instead of
> modifying the external Brax package, allowing for easier maintenance and deployment.

Implement discriminator network using Flax. Following amp-rsl-rl, the discriminator:
- Takes concatenated `(s, s')` transitions as input
- Uses empirical normalization on inputs
- Outputs a single logit (unnormalized score)

```python
class EmpiricalNormalization(nn.Module):
    """Running mean/std normalization for AMP observations."""
    eps: float = 1e-5

    @nn.compact
    def __call__(self, x: jax.Array, update_stats: bool = True) -> jax.Array:
        # Running statistics (like BatchNorm but without learnable params)
        mean = self.variable('stats', 'mean', jp.zeros, x.shape[-1])
        var = self.variable('stats', 'var', jp.ones, x.shape[-1])
        count = self.variable('stats', 'count', lambda: jp.array(0.0))

        if update_stats:
            # Update running statistics
            batch_mean = jp.mean(x, axis=0)
            batch_var = jp.var(x, axis=0)
            # ... update logic ...

        return (x - mean.value) / jp.sqrt(var.value + self.eps)


class AMPDiscriminator(nn.Module):
    """Discriminator network for AMP.

    Input: Concatenated (s, s') state transition [2 * obs_dim]
    Output: Single logit (positive = real, negative = fake)
    """
    hidden_dims: Sequence[int] = (1024, 512)
    normalize_input: bool = True

    @nn.compact
    def __call__(self, amp_obs: jax.Array, update_stats: bool = True) -> jax.Array:
        x = amp_obs

        # Optional input normalization (helps with varying motion scales)
        if self.normalize_input:
            # Split into (s, s'), normalize each, recombine
            obs_dim = x.shape[-1] // 2
            s, s_next = x[..., :obs_dim], x[..., obs_dim:]
            s = EmpiricalNormalization()(s, update_stats)
            s_next = EmpiricalNormalization(name='norm_next')(s_next, update_stats)
            x = jp.concatenate([s, s_next], axis=-1)

        # MLP trunk
        for i, dim in enumerate(self.hidden_dims):
            x = nn.Dense(dim, name=f'trunk_{i}')(x)
            x = nn.relu(x)

        # Output logit
        logit = nn.Dense(1, name='head')(x)
        return logit.squeeze(-1)


def make_discriminator(
    input_dim: int,  # 2 * amp_obs_dim for (s, s')
    hidden_dims: Sequence[int] = (1024, 512),
) -> AMPDiscriminator:
    """Factory function for discriminator network."""
    return AMPDiscriminator(hidden_dims=hidden_dims)
```

### 4. AMP Reward Computation
**File**: `mujoco_playground/_src/agents/amp/losses.py`

Implement style reward from discriminator (using amp-rsl-rl formulation):

```python
def compute_style_reward(
    disc_params: Any,
    discriminator: AMPDiscriminator,
    amp_obs: jax.Array,
    reward_scale: float = 2.0,
) -> jax.Array:
    """Compute AMP style reward from discriminator.

    Following amp-rsl-rl: r_D = reward_scale * softplus(D(s,s'))

    This formulation:
    - Returns positive values when D thinks motion is real (high logit)
    - Softplus ensures smooth, non-negative rewards
    - Reward scale typically 2.0 for normalization
    """
    logit = discriminator.apply(disc_params, amp_obs)
    # softplus(x) = log(1 + exp(x)), smooth approximation of ReLU
    reward = reward_scale * jax.nn.softplus(logit)
    return reward.squeeze(-1)

def combine_rewards(
    task_reward: jax.Array,
    style_reward: jax.Array,
    task_weight: float = 0.0,
    style_weight: float = 1.0,
) -> jax.Array:
    """Combine task and style rewards.

    Default: task_weight=0 for pure AMP (style-only)
    Can set task_weight>0 to add goal-directed behavior
    """
    return task_weight * task_reward + style_weight * style_reward
```

### 5. Discriminator Training Loss
**File**: `mujoco_playground/_src/agents/amp/losses.py`

Implement discriminator loss with R1 gradient penalty (following amp-rsl-rl):

```python
def discriminator_loss(
    disc_params: Any,
    discriminator: AMPDiscriminator,
    agent_amp_obs: jax.Array,      # From policy rollouts (label: 0)
    expert_amp_obs: jax.Array,     # From reference dataset (label: 1)
    gradient_penalty_weight: float = 10.0,
) -> Tuple[jax.Array, Dict[str, jax.Array]]:
    """Compute discriminator loss with R1 gradient penalty.

    Following amp-rsl-rl structure:
    L = 0.5 * (BCE_agent + BCE_expert) + lambda * R1_penalty

    R1 penalty: 0.5 * lambda * E[||grad_D(x_real)||^2]
    Applied only on expert (real) samples for stability.
    """
    # Forward pass
    agent_logits = discriminator.apply(disc_params, agent_amp_obs)
    expert_logits = discriminator.apply(disc_params, expert_amp_obs)

    # Binary cross entropy with logits
    # Agent samples: target=0 (fake), Expert samples: target=1 (real)
    agent_loss = jp.mean(jax.nn.softplus(agent_logits))   # -log(sigmoid(-x)) = log(1+exp(x))
    expert_loss = jp.mean(jax.nn.softplus(-expert_logits)) # -log(sigmoid(x)) = log(1+exp(-x))
    bce_loss = 0.5 * (agent_loss + expert_loss)

    # R1 Gradient penalty on expert samples
    # Compute gradient of D(x) w.r.t. x for each expert sample
    def disc_scalar(params, x):
        return jp.sum(discriminator.apply(params, x))

    grad_fn = jax.grad(disc_scalar, argnums=1)
    expert_grads = jax.vmap(lambda x: grad_fn(disc_params, x))(expert_amp_obs)
    grad_penalty = 0.5 * gradient_penalty_weight * jp.mean(jp.sum(expert_grads ** 2, axis=-1))

    total_loss = bce_loss + grad_penalty

    # Metrics for logging
    metrics = {
        'disc/bce_loss': bce_loss,
        'disc/grad_penalty': grad_penalty,
        'disc/total_loss': total_loss,
        'disc/agent_logit_mean': jp.mean(agent_logits),
        'disc/expert_logit_mean': jp.mean(expert_logits),
        'disc/agent_acc': jp.mean(agent_logits < 0),   # D predicts fake
        'disc/expert_acc': jp.mean(expert_logits > 0),  # D predicts real
    }
    return total_loss, metrics
```

**Why R1 penalty?**
- More stable than WGAN-GP or other gradient penalties
- Only penalizes gradients on real data, not interpolations
- Prevents discriminator from becoming too confident
- Formula: `0.5 * lambda * ||∇_x D(x_real)||²`

### 6. Extend Brax PPO Training
**Files** (implemented as local module):
- `mujoco_playground/_src/agents/amp/__init__.py`
- `mujoco_playground/_src/agents/amp/train.py` (extends Brax PPO)
- `mujoco_playground/_src/agents/amp/losses.py`
- `mujoco_playground/_src/agents/amp/networks.py`

The AMP module extends Brax's PPO with minimal code duplication by:
1. Importing and reusing `ppo.train()` components
2. Adding discriminator to the network factory
3. Modifying `minibatch_step` to include discriminator loss
4. Computing style rewards during rollout processing

```python
# brax/training/agents/amp/train.py

from brax.training.agents.ppo import train as ppo_train
from brax.training.agents.ppo import losses as ppo_losses
from brax.training.agents.amp import losses as amp_losses
from brax.training.agents.amp import networks as amp_networks

def train(
    environment: envs.Env,
    # Standard PPO params (inherited)
    num_timesteps: int,
    episode_length: int,
    # ... all PPO params ...

    # AMP-specific params
    discriminator_hidden_dims: Sequence[int] = (1024, 512),
    discriminator_learning_rate: float = 1e-4,
    amp_obs_fn: Callable = None,  # Function to extract AMP obs from state
    expert_dataset: AMPDataset = None,
    style_reward_scale: float = 2.0,
    task_reward_weight: float = 0.0,
    style_reward_weight: float = 1.0,
    gradient_penalty_weight: float = 10.0,
    **kwargs,
):
    """AMP training extending Brax PPO."""

    # Create combined network factory
    def amp_network_factory(obs_size, action_size, preprocess_fn):
        ppo_networks = network_factory(obs_size, action_size, preprocess_fn)
        amp_obs_size = amp_obs_fn.output_size
        discriminator = amp_networks.make_discriminator(
            amp_obs_size * 2,  # (s, s') concatenated
            discriminator_hidden_dims,
        )
        return AMPNetworks(ppo=ppo_networks, discriminator=discriminator)

    # Create combined loss function
    def amp_loss_fn(
        params: AMPNetworkParams,
        normalizer_params,
        data: types.Transition,
        rng: jax.Array,
        expert_batch: jax.Array,
    ):
        # PPO loss (policy + value)
        ppo_loss, ppo_metrics = ppo_losses.compute_ppo_loss(
            params.ppo, normalizer_params, data, rng,
            ppo_network=..., entropy_cost=..., discounting=...,
        )

        # Discriminator loss
        agent_amp_obs = data.extras['amp_obs']  # (s, s') from rollout
        disc_loss, disc_metrics = amp_losses.discriminator_loss(
            params.discriminator,
            agent_amp_obs,
            expert_batch,
            gradient_penalty_weight,
        )

        # Combined loss (single backward pass like amp-rsl-rl)
        total_loss = ppo_loss + disc_loss
        metrics = {**ppo_metrics, **disc_metrics}
        return total_loss, metrics

    # Modified training step to compute style rewards
    def process_rollout(data: types.Transition, disc_params):
        """Compute style rewards and add to task rewards."""
        amp_obs = data.extras['amp_obs']
        style_reward = amp_losses.compute_style_reward(
            disc_params, amp_obs, style_reward_scale
        )
        combined_reward = (
            task_reward_weight * data.reward +
            style_reward_weight * style_reward
        )
        return data.replace(reward=combined_reward)

    # Call modified PPO train with AMP components
    return _amp_train_loop(
        environment=environment,
        network_factory=amp_network_factory,
        loss_fn=amp_loss_fn,
        process_rollout_fn=process_rollout,
        expert_dataset=expert_dataset,
        **kwargs,
    )
```

**Key Brax Extension Points Used**:
1. `network_factory` parameter → Custom factory returns `AMPNetworks`
2. Loss function partial application → Inject discriminator loss
3. `training_step` modification → Process rollouts with style rewards
4. `minibatch_step` → Sample expert data and include in loss

### 7. AMP Environment Wrapper
**File**: `mujoco_playground/_src/locomotion/artichar/amp_imitation.py`

Create AMP-specific environment that:
- Tracks previous state for transition-based AMP observations
- Exposes `amp_obs` in state info
- Optionally computes task rewards alongside style rewards

```python
class AMPImitation(base.ArticharEnv):
    """AMP-based imitation environment."""

    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        # Store previous data for transition computation
        prev_data = state.data

        # Standard physics step
        data = mjx_env.step(self.mjx_model, state.data, motor_targets, self.n_substeps)

        # Compute AMP observations
        amp_obs = compute_amp_observations(data, self.mjx_model, prev_data)
        state.info["amp_obs"] = amp_obs

        # Task reward (optional, can be zero for pure AMP)
        task_reward = self._get_task_reward(data, action, state.info)

        # Note: Style reward computed externally by training loop
        state = state.replace(data=data, reward=task_reward)
        return state
```

## Configuration

Add AMP-specific configuration to `mujoco_playground/config/locomotion_params.py`:

```python
def brax_amp_ppo_config(env_name: str, impl: str = None) -> config_dict.ConfigDict:
    config = brax_ppo_config(env_name, impl)

    # AMP-specific parameters
    config.amp = config_dict.create(
        enable=True,
        discriminator_hidden_dims=[1024, 512],
        discriminator_learning_rate=1e-4,
        discriminator_batch_size=512,
        task_reward_weight=0.0,
        style_reward_weight=1.0,
        style_reward_scale=2.0,
        logit_regularization=0.05,
        gradient_penalty=5.0,
        weight_decay=0.0001,
        replay_buffer_size=10000,
    )
    return config
```

## File Changes Summary

> **Implementation Note**: AMP was implemented as a local module (`mujoco_playground/_src/agents/amp/`)
> rather than modifying the external Brax package. This allows for easier maintenance and deployment.

### Local AMP Agent Module (Core Algorithm)
| File | Description |
|------|-------------|
| `mujoco_playground/_src/agents/__init__.py` | Agents module exports |
| `mujoco_playground/_src/agents/amp/__init__.py` | AMP module exports |
| `mujoco_playground/_src/agents/amp/train.py` | AMP training loop extending Brax PPO |
| `mujoco_playground/_src/agents/amp/losses.py` | Style reward + discriminator loss |
| `mujoco_playground/_src/agents/amp/networks.py` | Discriminator network (Flax) |

### Artichar AMP Integration
| File | Description |
|------|-------------|
| `mujoco_playground/_src/locomotion/artichar/amp_obs.py` | AMP observation extraction |
| `mujoco_playground/_src/locomotion/artichar/amp_dataset.py` | Motion dataset loader |
| `mujoco_playground/_src/locomotion/artichar/amp_imitation.py` | AMP environment wrapper |
| `mujoco_playground/_src/locomotion/artichar/__init__.py` | Register AMP modules |

### Training Script
| File | Description |
|------|-------------|
| `learning/train_jax_amp.py` | CLI entry point for AMP training |

## Directory Structure

```
mujoco_playground/_src/agents/      # NEW: Local agents module
├── __init__.py                     # Module exports
└── amp/                            # AMP algorithm implementation
    ├── __init__.py                 # AMP exports
    ├── train.py                    # Training loop extending Brax PPO
    ├── losses.py                   # Style reward + discriminator loss
    └── networks.py                 # Discriminator architecture (Flax)

mujoco_playground/_src/locomotion/artichar/
├── amp_obs.py                      # NEW: AMP observation extraction
├── amp_dataset.py                  # NEW: Expert motion dataset
├── amp_imitation.py                # NEW: AMP environment wrapper
├── imitation.py                    # Existing DeepMimic (unchanged)
└── ...

learning/
├── train_jax_ppo.py                # Existing PPO training
├── train_jax_amp.py                # AMP training CLI with Hydra
├── test_amp_config.py              # Smoke test for config validation
└── conf/                           # Hydra configuration
    ├── config.yaml                 # Main config with defaults
    ├── debug.yaml                  # Fast iteration (CPU-compatible)
    ├── sweep_example.yaml          # Hyperparameter sweep example
    ├── env/artichar.yaml           # Environment parameters
    ├── reward/deepmimic.yaml       # Reward scales
    ├── noise/default.yaml          # Observation noise
    └── motion/                     # Motion capture configs
        ├── walkcycle_relaxed_mm.yaml
        └── walkcycle_neutral_mm_mink.yaml
```

## Testing Plan

1. **Unit tests** for each new module:
   - `amp_utils_test.py`: Verify AMP observation shapes/values
   - `amp_networks_test.py`: Discriminator forward pass
   - `amp_loss_test.py`: Loss computation correctness

2. **Integration test**:
   - Train for 1000 steps with `--debug` flag
   - Verify discriminator accuracy improves
   - Verify style rewards are non-zero

3. **Full training**:
   - Compare learning curves: DeepMimic vs AMP
   - Visual evaluation of motion quality
   - Ablation: task_weight=0 vs task_weight>0

## Dependencies

No new dependencies required. Uses existing:
- `flax` for discriminator network
- `jax` for all computation
- `optax` for discriminator optimizer

## Key Algorithm Details (amp-rsl-rl Reference)

### Training Loop (Single Pass)
```
For each training iteration:
    1. Collect rollouts with current policy
    2. Compute AMP observations (s, s') for all transitions
    3. Compute style rewards: r_style = scale * softplus(D(s,s'))
    4. Combine rewards: r = w_task * r_task + w_style * r_style
    5. Compute PPO loss with combined rewards
    6. Sample expert batch from motion dataset
    7. Compute discriminator loss (BCE + R1 penalty)
    8. Combined loss: L = L_ppo + L_disc
    9. Single backward pass, update all parameters
```

### Hyperparameters (Recommended Starting Values)
| Parameter | Value | Notes |
|-----------|-------|-------|
| `discriminator_hidden_dims` | [1024, 512] | Larger than policy network |
| `discriminator_lr` | 1e-4 | Can be same as policy LR |
| `style_reward_scale` | 2.0 | Normalizes reward magnitude |
| `task_reward_weight` | 0.0 | Pure AMP (no task reward) |
| `style_reward_weight` | 1.0 | Full style reward |
| `gradient_penalty` | 10.0 | R1 penalty weight |
| `disc_batch_size` | 512 | Per minibatch |

### Differences from DeepMimic
| Aspect | DeepMimic | AMP |
|--------|-----------|-----|
| Reward | Hand-crafted tracking | Learned discriminator |
| Motion features | Explicit (pos, vel, COM) | Implicit in D(s,s') |
| Generalization | Single motion | Multiple motions |
| Reward shaping | Manual tuning | Automatic from data |

### Hydra Configuration

Hydra config support:
- `learning/conf/config.yaml` - Main config with defaults
- `learning/conf/debug.yaml` - Fast iteration config (CPU-compatible)
- `learning/conf/env/artichar.yaml` - Environment parameters
- `learning/conf/reward/deepmimic.yaml` - Reward scales
- `learning/conf/noise/default.yaml` - Observation noise
- `learning/conf/motion/*.yaml` - Motion capture configs

See `docs/HYDRA_CONFIG.md` for full documentation.

### Testing Infrastructure

- `learning/test_amp_config.py` - Smoke test for config validation
- Claude Code hook runs smoke test when `learning/conf/**/*.yaml` files change
- Full training requires GPU (MJX JIT compilation too slow on CPU)

## MimicKit integration

**MimicKit** (https://github.com/xbpeng/MimicKit) provides additional features for AMP training stability:

### Features Integrated

| Feature | Config Flag | Description |
|---------|-------------|-------------|
| Replay Buffer | `disc_replay_buffer_size` | Mix 50% current + 50% past agent samples |
| MimicKit Reward | `use_mimickit_reward` | `-log(1-sigmoid(D))` vs `softplus(D)` |
| Logit Weight Reg | `disc_logit_reg` | Penalize only final layer weights |
| Weight Decay | `disc_weight_decay` | L2 on all discriminator weights |

### Key Differences from amp-rsl-rl

| Aspect | amp-rsl-rl | MimicKit |
|--------|------------|----------|
| Reward formula | `scale * softplus(D)` | `scale * -log(max(1-sigmoid(D), ε))` |
| Agent samples | Current rollout only | 50% current + 50% replay buffer |
| Logit regularization | On logit values | On logit layer weights |
| Weight decay | Not included | On all discriminator weights |

### Code Locations

```
agents/amp/
├── networks.py     # get_disc_logit_weights(), get_disc_weights()
├── losses.py       # compute_style_reward_mimickit(), discriminator_loss_mimickit()
└── train.py        # DiscriminatorReplayBuffer, AMPTrainer with MimicKit options
```

### Usage

```bash
# Enable MimicKit features
uv run train_jax_amp.py \
  amp.use_mimickit_reward=true \
  amp.use_mimickit_loss=true \
  amp.disc_replay_buffer_size=10000 \
  amp.disc_logit_reg=0.05 \
  amp.disc_weight_decay=0.0001

# Or selectively enable features
uv run train_jax_amp.py amp.disc_replay_buffer_size=10000  # Just replay buffer
uv run train_jax_amp.py amp.use_mimickit_reward=true       # Just reward formula
```

### MimicKit reference code

From `mimickit/learning/amp_agent.py`:

```python
# Replay buffer usage
agent_samples = int(np.ceil(self._disc_batch_size / 2))
disc_obs = disc_obs[:agent_samples]
replay_data = self._disc_buffer.sample(disc_obs.shape[0])
disc_obs = torch.cat([disc_obs, replay_obs], dim=0)

# Reward formula
prob = 1 / (1 + torch.exp(-disc_logits))
disc_r = -torch.log(torch.maximum(1 - prob, torch.tensor(0.0001)))
disc_r *= self._disc_reward_scale

# Logit weight regularization
logit_weights = self._model.get_disc_logit_weights()
disc_logit_loss = torch.sum(torch.square(logit_weights))
disc_loss += self._disc_logit_reg * disc_logit_loss

# Weight decay
disc_weights = self._model.get_disc_weights()
disc_weights = torch.cat(disc_weights, dim=-1)
disc_weight_decay = torch.sum(torch.square(disc_weights))
disc_loss += self._disc_weight_decay * disc_weight_decay
```

## Diverse Motion Training

AMP enables training a single policy on multiple motion styles simultaneously. This is one of the key advantages over DeepMimic - the discriminator learns to recognize "natural motion" from all reference clips, allowing the policy to produce smooth transitions between diverse styles.

### Why Diverse Motions?

| Single Motion (DeepMimic) | Diverse Motions (AMP) |
|---------------------------|------------------------|
| One style per policy | One policy, many styles |
| Explicit phase tracking | No phase required |
| Exact motion matching | Style matching |
| No interpolation | Smooth transitions |

### How It Works

1. **Motion Dataset**: Multiple CSV files are loaded and concatenated:
   ```yaml
   # learning/conf/motion/walkcycle_all_mm_mink.yaml
   ref_data:
     - .../WalkCycleNeutral_MM_mink.csv
     - .../WalkCycleAngry_MM_mink.csv
     - .../WalkCycleSad_MM_mink.csv
     # ... more styles
   ```

2. **Dataset Creation**: All motions are processed into a unified AMP dataset:
   ```python
   # Each (s, s') transition becomes a training sample
   # The discriminator learns motion dynamics across ALL styles
   expert_ds = AMPDataset(concatenated_ref_data, ...)
   ```

3. **Discriminator Learning**: The discriminator distinguishes real motion (any style) from generated motion. It learns what makes motion "natural" rather than matching a specific style.

4. **Style Emergence**: The policy discovers natural transitions between styles because all styles share the same "realness" criteria in the discriminator.

### Configuration

Create a motion config with multiple CSV files:

```yaml
# learning/conf/motion/walkcycle_all_mm_mink.yaml
mjcf_file: .../MM_mink.xml  # Single MJCF for all motions
ref_data:
  - .../WalkCycleNeutral_MM_mink.csv
  - .../WalkCycleAngry_MM_mink.csv
  - .../WalkCycleDrag_MM_mink.csv
  - .../WalkCycleFashion_MM_mink.csv
  - .../WalkCycleHappy_MM_mink.csv
  - .../WalkCycleRelaxed_MM_mink.csv
  - .../WalkCycleSad_MM_mink.csv
nconmax: 65536
njmax: 480
```

Use the diverse motion config:

```bash
# Debug test
python train_jax_amp.py --config-name=debug_diverse

# Full training
python train_jax_amp.py --config-name=config_diverse

# Or override motion in any config
python train_jax_amp.py motion=walkcycle_all_mm_mink
```

### Recommended Settings for Diverse Motions

| Parameter | Single Motion | Diverse Motions | Why |
|-----------|--------------|-----------------|-----|
| `num_timesteps` | 10M-100M | 200M+ | More variety to learn |
| `num_envs` | 1024 | 2048+ | Better coverage |
| `discriminator_hidden_dims` | [1024, 512] | [1024, 1024, 512] | More capacity |
| `disc_replay_buffer_size` | 0 | 50000 | Stabilize diverse training |
| `policy_hidden_layer_sizes` | [256, 256] | [512, 256, 256] | Handle more styles |

### Tips for Diverse Motion Training

1. **Use MimicKit features**: The replay buffer helps stabilize training with diverse data:
   ```yaml
   amp:
     use_mimickit_reward: true
     use_mimickit_loss: true
     disc_replay_buffer_size: 50000
   ```

2. **Ensure consistent skeleton**: All motion CSVs must use the same character model (same `mjcf_file`).

3. **Balance motion lengths**: Very short clips may be underrepresented. Consider duplicating short clips or weighting samples.

4. **Monitor discriminator accuracy**: If accuracy stays at 50%, the discriminator isn't learning. If it's 100%, it may be overfitting - increase regularization.

5. **Longer training**: Diverse motions require more training time for the policy to explore all styles.

### Directory Structure

```
learning/conf/
├── config_diverse.yaml       # Full diverse motion training (Artanim MM)
├── config_cmu_diverse.yaml   # Full diverse motion training (CMU mocap)
└── motion/
    ├── walkcycle_relaxed_mm.yaml      # Single motion
    ├── walkcycle_all_mm_mink.yaml     # Multiple Artanim MM motions
    └── cmu_diverse_mink.yaml          # Multiple CMU motions (6 clips)
```

## ONNX Export & Unity Deployment

After non-debug AMP training completes normally (no early stopping), the pipeline
automatically:

1. **Exports ONNX** via `convert_brax_to_onnx()` in `utils.py`
2. **Generates Unity C#** observation and controller scripts
3. **Renders validation video** using the ONNX model

### ONNX Tensor Names

| Tensor | Name | Shape |
|--------|------|-------|
| Input | `obs` | `(1, obs_size)` |
| Output | `continuous_actions` | `(1, action_size)` |

Unity `InferenceController.cs` and `ArticharInferenceController.cs` default to
these names. They are also configurable via Inspector fields.

### AMP Metadata in ONNX

AMP-trained models include extra metadata:
- `training_type`: `"amp"`
- `amp_style_reward_scale`: discriminator reward scaling
- `amp_task_weight`: task reward weight
- `amp_style_weight`: style reward weight

### Manual ONNX Export

If training was early-stopped, checkpoints are saved but ONNX is not auto-exported.
Use `train_jax_ppo.py`'s export path or load the checkpoint manually.

## Motion Boundary Handling

When training with multiple motion files, the dataset excludes transition pairs
`(s, s')` that span motion boundaries. Without this, the discriminator would see
a teleportation between two unrelated poses as "real motion".

`base.py` returns boundary indices alongside the concatenated `ref_data`, and
`AMPDataset` masks those transitions out during precomputation.

## References

- [AMP Paper (arXiv)](https://arxiv.org/abs/2104.02180)
- [amp-rsl-rl (PyTorch reference)](https://github.com/ami-iit/amp-rsl-rl) - **Primary algorithm reference**
- [MimicKit (PyTorch reference)](https://github.com/xbpeng/MimicKit) - **Replay buffer, regularization**
- [skrl AMP documentation](https://skrl.readthedocs.io/en/latest/api/agents/amp.html)
- [IsaacGymEnvs AMP](https://github.com/NVIDIA-Omniverse/IsaacGymEnvs)
- [Brax PPO source](https://github.com/google/brax/tree/main/brax/training/agents/ppo)
