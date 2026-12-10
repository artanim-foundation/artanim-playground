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
"""GoToTarget task for Artichar: navigate to a target position and orientation.

Extends the DeepMimic imitation environment with goal-directed navigation.
The agent must walk to a randomly sampled target (position + yaw) while
imitating reference motion. Targets are resampled when reached or on timeout.

Usage:
  env = GoToTarget(config, task="flat_terrain")
  # Or with AMP wrapper:
  env = AMPWrapper(GoToTarget(config, task="flat_terrain"), amp_obs_config)
"""

from typing import Any, Dict, Optional, Union

import jax
import jax.numpy as jp
from ml_collections import config_dict
from mujoco import mjx
from mujoco.mjx._src import math as mjx_math

from mujoco_playground._src import mjx_env
from mujoco_playground._src.locomotion.artichar.imitation import Imitation


def default_config() -> config_dict.ConfigDict:
  """Default configuration for GoToTarget environment."""
  from mujoco_playground._src.locomotion.artichar import imitation
  config = imitation.default_config()

  # GoToTarget-specific config
  config.target_config = config_dict.create(
      radius=5.0,             # Max distance for random target sampling (meters)
      min_radius=1.0,         # Min distance for random target sampling
      reached_threshold=0.3,  # Position distance threshold for "reached"
      yaw_threshold=0.3,      # Yaw threshold (radians) for "reached"
      resample_interval=500,  # Steps before forced target resample
  )

  # Add target tracking reward scales to existing reward config
  config.reward_config.scales.target_pos = 2.0
  config.reward_config.scales.target_yaw = 1.0

  return config


def _extract_yaw(quat: jax.Array) -> jax.Array:
  """Extract yaw angle from quaternion [w, x, y, z].

  Projects the quaternion onto the XY plane (ignoring roll/pitch).
  Returns angle in [-pi, pi].
  """
  # yaw = atan2(2*(wz + xy), 1 - 2*(yy + zz))
  w, x, y, z = quat[0], quat[1], quat[2], quat[3]
  siny_cosp = 2.0 * (w * z + x * y)
  cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
  return jp.arctan2(siny_cosp, cosy_cosp)


def _rotate_2d(vec_xy: jax.Array, yaw: jax.Array) -> jax.Array:
  """Rotate a 2D vector by -yaw (world to local frame)."""
  cos_y = jp.cos(yaw)
  sin_y = jp.sin(yaw)
  x_local = cos_y * vec_xy[0] + sin_y * vec_xy[1]
  y_local = -sin_y * vec_xy[0] + cos_y * vec_xy[1]
  return jp.array([x_local, y_local])


def _normalize_angle(angle: jax.Array) -> jax.Array:
  """Normalize angle to [-pi, pi]."""
  return jp.fmod(angle + jp.pi, 2 * jp.pi) - jp.pi


class GoToTarget(Imitation):
  """Navigate to a random target position+orientation with DeepMimic imitation.

  Observations (appended to Imitation obs):
    - relative_target_pos: (2,) target XY in root-local frame
    - relative_target_yaw: (1,) relative yaw, normalized to [-pi, pi]

  Rewards (added to Imitation rewards):
    - target_pos: exp(-2.0 * ||root_xy - target_xy||^2)
    - target_yaw: exp(-1.0 * (root_yaw - target_yaw)^2)

  All DeepMimic imitation rewards remain active.
  """

  def __init__(
      self,
      config: config_dict.ConfigDict,
      task: str = "flat_terrain",
      config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None,
  ):
    super().__init__(config, task, config_overrides)
    self._target_config = config.get('target_config', config_dict.create(
        radius=5.0, min_radius=1.0, reached_threshold=0.3,
        yaw_threshold=0.3, resample_interval=500,
    ))

  def _sample_target(self, rng: jax.Array, root_xy: jax.Array) -> tuple:
    """Sample a random target position and yaw.

    Target is sampled uniformly in an annulus around current root position.
    """
    rng1, rng2, rng3 = jax.random.split(rng, 3)
    # Random distance in [min_radius, radius]
    dist = jax.random.uniform(
        rng1,
        minval=self._target_config.min_radius,
        maxval=self._target_config.radius,
    )
    # Random angle for direction
    angle = jax.random.uniform(rng2, minval=-jp.pi, maxval=jp.pi)
    target_pos = root_xy + dist * jp.array([jp.cos(angle), jp.sin(angle)])
    # Random target yaw
    target_yaw = jax.random.uniform(rng3, minval=-jp.pi, maxval=jp.pi)
    return target_pos, target_yaw

  def reset(self, rng: jax.Array) -> mjx_env.State:
    state = super().reset(rng)

    # Sample initial target
    rng, target_rng = jax.random.split(rng)
    root_xy = state.data.qpos[:2]
    target_pos, target_yaw = self._sample_target(target_rng, root_xy)

    state.info['target_pos'] = target_pos
    state.info['target_yaw'] = target_yaw
    state.info['steps_since_target'] = jp.int32(0)

    # Recompute obs with target info appended
    contact = jp.array([
        state.data.sensordata[self.mjx_model.sensor_adr[sid]] > 0
        for sid in self._feet_floor_found_sensor
    ])
    obs = self._get_obs(state.data, state.info, contact)
    return state.replace(obs=obs)

  def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
    next_state = super().step(state, action)

    # Increment target step counter
    next_state.info['steps_since_target'] = state.info['steps_since_target'] + 1

    # Check if target is reached
    root_xy = next_state.data.qpos[:2]
    target_pos = state.info['target_pos']
    target_yaw = state.info['target_yaw']
    dist = jp.linalg.norm(root_xy - target_pos)
    root_yaw = _extract_yaw(next_state.data.qpos[3:7])
    yaw_err = jp.abs(_normalize_angle(root_yaw - target_yaw))

    reached = (dist < self._target_config.reached_threshold) & (
        yaw_err < self._target_config.yaw_threshold
    )
    timeout = next_state.info['steps_since_target'] >= self._target_config.resample_interval
    should_resample = reached | timeout | next_state.done.astype(bool)

    # Resample target (JIT-safe with jp.where)
    next_state.info['rng'], resample_rng = jax.random.split(next_state.info['rng'])
    new_target_pos, new_target_yaw = self._sample_target(resample_rng, root_xy)

    next_state.info['target_pos'] = jp.where(
        should_resample, new_target_pos, state.info['target_pos']
    )
    next_state.info['target_yaw'] = jp.where(
        should_resample, new_target_yaw, state.info['target_yaw']
    )
    next_state.info['steps_since_target'] = jp.where(
        should_resample, jp.int32(0), next_state.info['steps_since_target']
    )

    # Recompute obs with target info
    contact = jp.array([
        next_state.data.sensordata[self.mjx_model.sensor_adr[sid]] > 0
        for sid in self._feet_floor_found_sensor
    ])
    obs = self._get_obs(next_state.data, next_state.info, contact)
    return next_state.replace(obs=obs)

  def _get_obs(
      self, data: mjx.Data, info: dict[str, Any], contact: jax.Array
  ) -> mjx_env.Observation:
    obs = super()._get_obs(data, info, contact)

    # Compute relative target in root-local frame
    root_xy = data.qpos[:2]
    root_yaw = _extract_yaw(data.qpos[3:7])
    target_pos = info.get('target_pos', jp.zeros(2))
    target_yaw = info.get('target_yaw', jp.float32(0.0))

    # World-frame offset, then rotate to local frame
    rel_pos_world = target_pos - root_xy
    rel_pos_local = _rotate_2d(rel_pos_world, root_yaw)
    rel_yaw = _normalize_angle(target_yaw - root_yaw)

    target_obs = jp.concatenate([rel_pos_local, jp.array([rel_yaw])])

    obs['state'] = jp.concatenate([obs['state'], target_obs])
    obs['privileged_state'] = jp.concatenate([obs['privileged_state'], target_obs])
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
    rewards = super()._get_reward(
        data, action, info, metrics, done, first_contact, contact
    )

    # Target position reward: combines distance-based shaping with proximity bonus
    # 1/(1 + dist) provides gradient at all distances
    # exp(-2*dist^2) gives strong bonus when very close
    root_xy = data.qpos[:2]
    target_pos = info.get('target_pos', jp.zeros(2))
    pos_dist = jp.sqrt(jp.sum((root_xy - target_pos) ** 2) + 1e-6)
    pos_dist_sq = pos_dist ** 2
    # Smooth shaping term: decays slowly with distance
    shaping_reward = 1.0 / (1.0 + pos_dist)
    # Proximity bonus: strong signal when close (< 0.5m)
    proximity_bonus = jp.exp(-2.0 * pos_dist_sq)
    rewards['target_pos'] = 0.5 * shaping_reward + 0.5 * proximity_bonus

    # Target yaw reward: exp(-1 * yaw_err^2)
    root_yaw = _extract_yaw(data.qpos[3:7])
    target_yaw = info.get('target_yaw', jp.float32(0.0))
    yaw_err = _normalize_angle(root_yaw - target_yaw)
    rewards['target_yaw'] = jp.exp(-1.0 * yaw_err ** 2)

    return rewards
