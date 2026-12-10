# Copyright 2025 Artanim, Pierre Nagorny
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""AMP Joystick: AMPImitation + velocity command tracking for ADD+joystick training.

Extends AMPImitation (which has full ADD support via set_ref_amp_obs/add_obs)
with joystick command sampling, tracking rewards, and command-augmented observations.
This enables ADD+joystick training without going through AMPWrapper (which lacks ADD).

Joystick features ported from artichar/joystick.py:
- 3D velocity command sampling (lin_vel_x, lin_vel_y, ang_vel_yaw)
- Command timer with exponential resampling
- Tracking rewards (exp(-error/sigma))
- Command appended to policy observations
"""

from typing import Any, Dict, Optional, Union

import jax
import jax.numpy as jp
from ml_collections import config_dict
from mujoco import mjx

from mujoco_playground._src import mjx_env
from mujoco_playground._src.locomotion.artichar import amp_imitation


def default_config() -> config_dict.ConfigDict:
  """Default config: AMPImitation defaults + joystick command/tracking settings."""
  cfg = amp_imitation.default_config()

  # Joystick tracking reward scales
  cfg.reward_config.scales.tracking_lin_vel = 1.0
  cfg.reward_config.scales.tracking_ang_vel = 0.75
  cfg.reward_config.scales.feet_air_time = 2.0
  cfg.reward_config.scales.feet_phase = 0.0  # Incompatible with DeepMimic 9-dim phase
  cfg.reward_config.scales.stand_still = -1.0
  cfg.reward_config.tracking_sigma = 0.25

  # Command sampling ranges and probabilities
  cfg.command_config = config_dict.create(
      a=[1.0, 0.8, 1.0],   # Max amplitude per axis
      b=[0.9, 0.25, 0.5],  # Probability of non-zero command per axis
  )
  cfg.lin_vel_x = [-0.7, 0.7]
  cfg.lin_vel_y = [-0.3, 0.3]
  cfg.ang_vel_yaw = [-0.5, 0.5]

  return cfg


class AMPJoystick(amp_imitation.AMPImitation):
  """AMPImitation + joystick velocity command tracking.

  Inherits all AMP/ADD machinery from AMPImitation (amp_obs, add_obs,
  set_ref_amp_obs, disc history buffer) and adds joystick command tracking
  on top. The training loop sees this as an ADD-compatible env that also
  produces tracking rewards and has command in the observation vector.

  Reward flow:
    AMPImitation.step() runs Imitation.step() (DeepMimic rewards) + AMP/ADD obs.
    AMPJoystick.step() then recomputes all rewards (DeepMimic + tracking),
    updates info['task_reward'] with the combined value.
    Training loop: total = task_weight * task_reward + style_weight * style_reward.
  """

  def __init__(
      self,
      config: config_dict.ConfigDict,
      task: str = "flat_terrain",
      config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None,
  ):
    super().__init__(config, task, config_overrides)
    self._cmd_max = jp.array(self._config.command_config.a)
    self._cmd_zero_prob = jp.array(self._config.command_config.b)

    # Per-joint weights for command-aware pose cost (from joystick.py)
    # fmt: off
    self._weights = jp.array([
        5.0, 5.0, 5.0,  # Torso.
        1.0, 1.0, 1.0,  # Neck.
        1.0, 1.0, 0.1, 1.0, 1.0, 1.0, 1.0,  # Left arm.
        1.0, 1.0, 0.1, 1.0, 1.0, 1.0, 1.0,  # Right arm.
        1.0, 1.0, 0.01, 0.01, 1.0, 1.0,  # Left leg.
        1.0, 1.0, 0.01, 0.01, 1.0, 1.0,  # Right leg.
    ])
    # fmt: on

  def reset(self, rng: jax.Array) -> mjx_env.State:
    """Reset: AMPImitation reset + sample initial joystick command."""
    # super().reset() calls _get_obs() which uses .get("command", zeros) fallback
    state = super().reset(rng)

    # Sample joystick command and set timer
    rng, cmd_rng, next_cmd_rng = jax.random.split(rng, 3)
    time_until_next_cmd = jax.random.exponential(next_cmd_rng) * 5.0
    steps_until_next_cmd = jp.round(time_until_next_cmd / self.dt).astype(jp.int32)
    cmd = self.sample_command(cmd_rng)
    state.info["command"] = cmd
    state.info["steps_until_next_cmd"] = steps_until_next_cmd

    # Recompute obs with actual command (initial obs used zeros fallback)
    contact = jp.array([
        state.data.sensordata[self.mjx_model.sensor_adr[sid]] > 0
        for sid in self._feet_floor_found_sensor
    ])
    obs = self._get_obs(state.data, state.info, contact)
    return state.replace(obs=obs)

  def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
    """Step: AMPImitation step (physics + AMP/ADD obs) + joystick tracking."""
    # AMPImitation.step() runs Imitation.step() internally, computes AMP obs
    # and ADD displacement, stores task_reward = DeepMimic reward.
    state = super().step(state, action)

    # Update joystick command timer
    state.info["steps_until_next_cmd"] -= 1
    state.info["rng"], cmd_rng, next_cmd_rng = jax.random.split(
        state.info["rng"], 3
    )
    state.info["command"] = jp.where(
        state.info["steps_until_next_cmd"] <= 0,
        self.sample_command(cmd_rng),
        state.info["command"],
    )
    state.info["steps_until_next_cmd"] = jp.where(
        jp.logical_or(
            state.done > 0.0, state.info["steps_until_next_cmd"] <= 0
        ),
        jp.round(
            jax.random.exponential(next_cmd_rng) * 5.0 / self.dt
        ).astype(jp.int32),
        state.info["steps_until_next_cmd"],
    )

    # Recompute contact for reward/obs (state.data is post-step)
    contact = jp.array([
        state.data.sensordata[self.mjx_model.sensor_adr[sid]] > 0
        for sid in self._feet_floor_found_sensor
    ])
    contact_filt = jp.logical_or(contact, state.info["last_contact"] > 0.0)
    first_contact = (state.info["feet_air_time"] > 0.0) * contact_filt

    # Recompute obs with command appended
    obs = self._get_obs(state.data, state.info, contact)

    # Recompute all rewards (DeepMimic + tracking) and replace task_reward
    rewards = self._get_reward(
        state.data, action, state.info, state.metrics,
        state.done, first_contact, contact,
    )
    rewards = {
        k: v * self._config.reward_config.scales[k]
        for k, v in rewards.items()
    }
    reward = sum(rewards.values()) * self.dt
    for k, v in rewards.items():
      state.metrics[f"reward/{k}"] = v

    # Update task_reward so training loop can apply task_weight correctly.
    # amp_obs, add_obs, amp_obs_history all remain from super().step().
    state.info['task_reward'] = reward

    return state.replace(obs=obs, reward=reward)

  def _get_obs(
      self, data: mjx.Data, info: dict[str, Any], contact: jax.Array
  ) -> mjx_env.Observation:
    """Append 3D joystick command to policy observations."""
    obs = super()._get_obs(data, info, contact)
    command = info.get("command", jp.zeros(3))
    obs["state"] = jp.hstack([obs["state"], command])
    obs["privileged_state"] = jp.hstack([obs["privileged_state"], command])
    return obs

  def _get_reward(
      self,
      data: mjx.Data,
      action: jax.Array,
      info: dict[str, Any],
      metrics: dict[str, Any],
      done: jax.Array,
      first_contact: jax.Array,
      contact: jax.Array,
  ) -> dict[str, jax.Array]:
    """DeepMimic rewards (from Imitation) + joystick tracking rewards."""
    # super()._get_reward() resolves through AMPImitation → Imitation._get_reward()
    rewards = super()._get_reward(
        data, action, info, metrics, done, first_contact, contact
    )

    # Joystick tracking rewards
    rewards["tracking_lin_vel"] = self._reward_tracking_lin_vel(
        info["command"], self.get_local_linvel(data)
    )
    rewards["tracking_ang_vel"] = self._reward_tracking_ang_vel(
        info["command"], self.get_gyro(data)
    )
    rewards["feet_air_time"] = self._reward_feet_air_time(
        info["feet_air_time"], first_contact
    )
    rewards["stand_still"] = self._cost_stand_still(info["command"], data.qpos)
    return rewards

  # -- Tracking reward functions (from joystick.py) --

  def _reward_tracking_lin_vel(
      self, commands: jax.Array, local_vel: jax.Array
  ) -> jax.Array:
    lin_vel_error = jp.sum(jp.square(commands[:2] - local_vel[:2]))
    return jp.exp(-lin_vel_error / self._config.reward_config.tracking_sigma)

  def _reward_tracking_ang_vel(
      self, commands: jax.Array, ang_vel: jax.Array
  ) -> jax.Array:
    ang_vel_error = jp.square(commands[2] - ang_vel[2])
    return jp.exp(-ang_vel_error / self._config.reward_config.tracking_sigma)

  def _reward_feet_air_time(
      self,
      air_time: jax.Array,
      first_contact: jax.Array,
      threshold_min: float = 0.2,
      threshold_max: float = 0.5,
  ) -> jax.Array:
    air_time = (air_time - threshold_min) * first_contact
    air_time = jp.clip(air_time, max=threshold_max - threshold_min)
    return jp.sum(air_time)

  def _cost_stand_still(
      self, commands: jax.Array, qpos: jax.Array
  ) -> jax.Array:
    cmd_norm = jp.linalg.norm(commands)
    cost = jp.sum(jp.abs(qpos[7:] - self._default_pose[7:]))
    cost *= cmd_norm < 0.01
    return cost

  def sample_command(self, rng: jax.Array) -> jax.Array:
    """Sample 3D velocity command (lin_vel_x, lin_vel_y, ang_vel_yaw)."""
    rng1, rng2, rng3, rng4 = jax.random.split(rng, 4)

    lin_vel_x = jax.random.uniform(
        rng1, minval=self._config.lin_vel_x[0], maxval=self._config.lin_vel_x[1]
    )
    lin_vel_y = jax.random.uniform(
        rng2, minval=self._config.lin_vel_y[0], maxval=self._config.lin_vel_y[1]
    )
    ang_vel_yaw = jax.random.uniform(
        rng3, minval=self._config.ang_vel_yaw[0], maxval=self._config.ang_vel_yaw[1]
    )

    # 10% chance of zero command (idle/stop)
    return jp.where(
        jax.random.bernoulli(rng4, p=0.1),
        jp.zeros(3),
        jp.hstack([lin_vel_x, lin_vel_y, ang_vel_yaw]),
    )
