# Joystick Control and Phase Encoding

Reference for understanding how velocity commands, phase encoding, and imitation rewards interact in the joystick control system.

## Phase Encoding

Phase tells the policy where it is in the reference motion cycle.

### Computation

Phase is the normalized position within the reference motion clip:

```
phase = ref_index / len(ref_data)    # float in [0, 1]
```

This scalar is expanded into a 9-dimensional positional encoding vector using 4 frequency bands (2^k for k=0..3):

```
phase_obs = [
    phase,                      # raw phase
    sin(2*pi * phase),          # freq 1
    sin(4*pi * phase),          # freq 2
    sin(8*pi * phase),          # freq 3
    sin(16*pi * phase),         # freq 4
    cos(2*pi * phase),          # freq 1
    cos(4*pi * phase),          # freq 2
    cos(8*pi * phase),          # freq 3
    cos(16*pi * phase),         # freq 4
]
```

Higher frequencies let the policy distinguish nearby phase positions that are close in raw value but correspond to different limb configurations (e.g., left vs right foot contact).

**Code**: `imitation.py:869-893` (`_compute_phase_obs`)

### Advancement

In the base imitation environment, `ref_index` increments by 1 each control step and wraps at `len(ref_data)`:

```python
next_ref = state.info["ref_index"] + 1
state.info["ref_index"] = jp.where(next_ref >= len(ref_data), 0, next_ref)
```

Phase is recomputed from `ref_index` after every step.

**Code**: `imitation.py:756-784`

## Joystick Commands

### Command Vector

3-axis velocity command in the robot's local frame:

| Axis | Description | Default Range |
|------|-------------|---------------|
| `cmd[0]` | Forward/backward linear velocity | [-1.0, 1.0] m/s |
| `cmd[1]` | Lateral linear velocity | [-0.5, 0.5] m/s |
| `cmd[2]` | Yaw angular velocity | [-1.0, 1.0] rad/s |

### Sampling

Commands are sampled uniformly within each axis range. With 10% probability, the entire command is zeroed (stand still). New commands are drawn after an exponentially distributed hold time with mean 5.0 seconds.

```python
time_until_next_cmd = jax.random.exponential(rng) * 5.0
steps_until_next_cmd = round(time_until_next_cmd / dt)
```

**Code**: `joystick.py:539-559` (`sample_command`), `joystick.py:127-134` (timing in `reset`), `joystick.py:155-167` (timing in `step`)

### Observation

The 3-dim command vector is appended to both `state` and `privileged_state` observations. In path frame mode, an additional 3-dim vector is appended (torso-in-PF position + heading error, see below).

**Code**: `joystick.py:246-277` (`_get_obs`)

## Tracking Rewards

Two reward terms measure how well the agent follows the commanded velocity.

### Linear Velocity

```
tracking_lin_vel = exp(-||cmd_xy - vel_xy||^2 / sigma)
```

`vel_xy` is the root linear velocity in the robot's local frame. Default scale: 1.0.

**Code**: `joystick.py:369-375`

### Angular Velocity

```
tracking_ang_vel = exp(-(cmd_yaw - omega_z)^2 / sigma)
```

`omega_z` is the root yaw rate from the gyroscope. Default scale: 0.75.

**Code**: `joystick.py:407-413`

Both use `tracking_sigma = 0.25` (configurable). The exponential kernel saturates reward near 1.0 when error is small and decays smoothly as error grows.

## Phase-Speed Coupling

**Flag**: `--phase_speed`

Without this flag, the reference motion plays back at a fixed rate regardless of commanded speed. The agent can track a slow command but the reference still cycles at full speed, creating a mismatch between what the imitation rewards expect and what the agent should do.

Phase-speed coupling scales reference playback by the ratio of commanded speed to the reference walk speed:

```python
cmd_speed = norm(command[:2])
speed_ratio = clip(cmd_speed / ref_walk_speed, 0.1, 2.0)
ref_phase += speed_ratio           # fractional advancement
ref_index = floor(ref_phase) % len(ref_data)
```

`ref_walk_speed` is precomputed as the mean XY velocity norm across all frames of the reference CSV. The 0.1 floor prevents the reference from freezing; the 2.0 ceiling prevents unrealistic speedup.

**Code**: `joystick.py:113-119` (precompute), `joystick.py:169-175` (step)

## Joystick Modes

Three modes control how velocity commands translate into rewards. Set via `--joystick_mode` or config.

### tracking (default)

Direct instantaneous velocity matching. Both `tracking_lin_vel` and `tracking_ang_vel` are active. Imitation rewards run independently.

### path_frame

Velocity commands integrate into a virtual "path frame" point that moves through world space. The reference motion is placed at this point. Velocity errors become position errors handled by existing imitation rewards (no explicit tracking rewards).

Integration each step:

```python
# Rotate local command to world frame
dx = cmd_x * cos(heading) - cmd_y * sin(heading)
dy = cmd_x * sin(heading) + cmd_y * cos(heading)
path_pos += [dx, dy] * dt
path_heading += cmd_yaw * dt
```

The path frame is clamped to `path_frame_max_dist` (default 0.5m) ahead of the robot to prevent runaway drift. When the velocity command is near zero, the path frame converges toward the robot at rate `alpha = 0.02` per step.

Observations include the torso displacement and heading error relative to the path frame (3 extra dims). COM reward uses a path-frame-relative formulation.

**Code**: `joystick.py:177-209` (integration), `joystick.py:310-319` (reward), `joystick.py:256-272` (obs), `joystick.py:415-430` (COM reward)

**Flag**: `--path_frame` (auto-enables `--phase_speed` and anchor-relative)

### dir_speed

ExBody2-style decomposition into direction and speed:

```
speed_reward = exp(-(||cmd_xy|| - ||vel_xy||)^2 / sigma)
dir_reward   = exp(-(1 - cos_sim(cmd_xy, vel_xy)) / sigma)
tracking_lin_vel = 0.5 * speed_reward + 0.5 * dir_reward
```

Direction reward is 1.0 when commanded speed < 0.1 (standing). This prevents "fast but wrong direction" from earning partial reward.

**Code**: `joystick.py:377-405`

## Anchor-Relative Rewards (BeyondMimic)

**Flag**: `--anchor_relative`

Standard DeepMimic rewards compare world-space positions. When the agent turns to follow a yaw command, the world-space reference drifts away, creating conflicting gradients between imitation and tracking rewards.

Anchor-relative fixes three reward terms:

| Reward | Standard | Anchor-Relative |
|--------|----------|-----------------|
| `imitation_com` | XY + Z world-space | Z-only (XY ignored) |
| `imitation_com_vel` | World-frame root velocity | Root-local-frame velocity |
| `imitation_endeffector` | World-space EE positions | Root-relative EE positions with rotation alignment |

### COM Z-Only

Drops XY from COM tracking. XY drift is expected when turning; penalizing it fights the yaw command.

**Code**: `imitation.py:1439-1443`

### COM Velocity Local Frame

Compares root linear velocity in root-local frame instead of world frame. Both agent and reference velocities are rotated by their respective inverse root quaternions before comparison.

**Code**: `imitation.py:1467-1476`

### End-Effector Anchor-Relative

Subtracts root position from all end-effector positions (agent and reference), then aligns agent EE positions to the reference frame by undoing the root rotation difference. This makes the reward rotation-invariant.

**Code**: `imitation.py:1517-1534`

### Scale Adjustment

When anchor-relative is enabled, COM-related reward scales are multiplied by `anchor_weight` (default 0.5) and body-related scales by `body_weight` (default 1.0). This downweights the simplified COM rewards relative to the anchor-relative body rewards.

**Code**: `imitation.py:442-454`

## Training Flags Reference

All flags are in `train_jax_ppo.py`. Joystick-specific flags:

| Flag | Default | Description |
|------|---------|-------------|
| `--joystick_mode` | None | Mode: `tracking`, `dir_speed`, `path_frame` |
| `--anchor_relative` | False | Enable BeyondMimic anchor-relative rewards |
| `--phase_speed` | False | Scale ref playback by commanded speed |
| `--path_frame` | False | Path frame mode (implies `--phase_speed` + anchor-relative) |
| `--tracking_lin_vel_scale` | None | Override linear velocity tracking scale |
| `--tracking_ang_vel_scale` | None | Override angular velocity tracking scale |
| `--imitation_upper_scale` | None | Upper body imitation weight multiplier |
| `--imitation_lower_scale` | None | Lower body imitation weight multiplier |
| `--imitation_com_scale` | None | COM imitation scale (0.0 to disable) |
| `--exclude_root_vel` | False | Exclude root 6DOF from `imitation_vel` |

**Code**: `train_jax_ppo.py:132-163` (flag definitions), `train_jax_ppo.py:380-432` (wiring to env config)

### Production Config (v2 Winner)

The best joystick configuration combines BeyondMimic anchor-relative, phase-speed coupling, root-free velocity, and jerk penalty:

```bash
uv run learning/train_jax_ppo.py \
  --env_name=ArticharDeepMimicImitationFlatTerrain \
  --anchor_relative --phase_speed --exclude_root_vel \
  --smoothness_jerk=-0.10
```

## Comparison with External Systems

### ai4animationpy (Facebook)

Phase is learned via a Periodic Autoencoder that maps motion state to a 2D unit circle. Timescale coupling uses the ratio `required_speed / predicted_speed` to modulate gait cycle rate. Gait templates are selected by speed magnitude. The learned phase representation captures gait events implicitly; our positional encoding provides equivalent frequency content through an explicit analytical form.

### orangeduck/Motion-Matching

No explicit phase variable. Foot positions and velocities serve as an implicit phase proxy -- the matching database finds the closest pose based on kinematic features rather than a phase index. Command inputs pass through a spring-damper filter for smooth transitions. A 3-point trajectory prediction horizon replaces single-step velocity matching. The spring-damper approach trades responsiveness for smoothness; our exponential command hold time achieves a similar effect stochastically.
