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
"""Composable AMP (Adversarial Motion Priors) wrapper for Artichar environments.

Wraps any Imitation-based environment to add AMP observations (s, s')
to state.info for discriminator training. Unlike AMPImitation which uses
inheritance, this wrapper uses composition -- it can wrap Joystick,
GoToTarget, or any other task environment that extends Imitation.

Style conditioning (CAMP-lite):
  When num_styles > 0, the wrapper samples a random style per episode,
  appends a one-hot style vector to policy observations, and stores
  the style index in state.info for discriminator training.

Usage:
  env = AMPWrapper(Joystick(config, task="flat_terrain"))
  env = AMPWrapper(GoToTarget(config, task="flat_terrain"), num_styles=7)

The wrapper delegates all MjxEnv properties to the inner env and only
adds AMP observation computation and style conditioning in reset()/step().
"""

from typing import Any, Optional

import jax
import jax.numpy as jp
import mujoco
from ml_collections import config_dict
from mujoco import mjx

from mujoco_playground._src import mjx_env
from mujoco_playground._src.locomotion.artichar import amp_obs


class AMPWrapper:
  """Wraps any Imitation-based env to add AMP observations and optional style.

  Adds to state.info:
    - amp_obs: (s, s') transition observation for discriminator
    - amp_obs_single: current state observation
    - amp_obs_prev: previous state observation
    - task_reward: original reward from inner environment
    - style_idx: (if num_styles > 0) integer style index for this episode
    - style_one_hot: (if num_styles > 0) one-hot style vector

  When num_styles > 0, the style one-hot is also appended to state.obs
  so the policy knows which style to produce.
  """

  def __init__(
      self,
      env: mjx_env.MjxEnv,
      amp_obs_config: Optional[amp_obs.AMPObsConfig] = None,
      num_styles: int = 0,
  ):
    self._env = env
    self._num_styles = num_styles

    # Use provided config or extract from env config
    if amp_obs_config is not None:
      self._amp_obs_config = amp_obs_config
    else:
      cfg = getattr(env, '_config', config_dict.ConfigDict())
      amp_cfg = cfg.get('amp', config_dict.create())
      self._amp_obs_config = amp_obs.AMPObsConfig(
          include_joint_pos=amp_cfg.get('include_joint_pos', True),
          include_joint_vel=amp_cfg.get('include_joint_vel', True),
          include_root_vel=amp_cfg.get('include_root_vel', True),
          include_root_angvel=amp_cfg.get('include_root_angvel', True),
          include_ee_pos=amp_cfg.get('include_ee_pos', True),
          include_ee_vel=amp_cfg.get('include_ee_vel', False),
          ee_body_names=tuple(amp_cfg.get(
              'ee_body_names', ['lfoot', 'rfoot', 'lhand', 'rhand']
          )),
          root_body_id=amp_cfg.get('root_body_id', 1),
      )

    # Pre-compute end-effector body IDs from the inner env's model
    mj_model = env._mj_model
    self._amp_ee_body_ids = []
    for name in self._amp_obs_config.ee_body_names:
      try:
        body_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, name)
        if body_id >= 0:
          self._amp_ee_body_ids.append(body_id)
      except Exception:
        pass
    self._amp_ee_body_ids = jp.array(self._amp_ee_body_ids, dtype=jp.int32)

    num_ee_found = len(self._amp_ee_body_ids)
    self._amp_obs_dim = amp_obs.get_amp_obs_dim(
        env.mjx_model, self._amp_obs_config, num_ee_found=num_ee_found
    )
    self._amp_transition_dim = 2 * self._amp_obs_dim

  def __getattr__(self, name: str) -> Any:
    """Delegate attribute access to the wrapped environment."""
    return getattr(self._env, name)

  @property
  def amp_obs_dim(self) -> int:
    return self._amp_obs_dim

  @property
  def amp_transition_dim(self) -> int:
    return self._amp_transition_dim

  @property
  def num_styles(self) -> int:
    return self._num_styles

  def reset(self, rng: jax.Array) -> mjx_env.State:
    # Split rng for style sampling when style conditioning is active
    if self._num_styles > 0:
      rng, style_rng = jax.random.split(rng)

    state = self._env.reset(rng)

    # Compute initial AMP observation
    initial_amp_obs = self._compute_amp_obs_single(state.data)
    state.info['amp_obs'] = jp.zeros(self._amp_transition_dim)
    state.info['amp_obs_single'] = initial_amp_obs
    state.info['amp_obs_prev'] = initial_amp_obs
    state.info['task_reward'] = jp.float32(0.0)

    # Style conditioning: use inner env's motion_id when available, else random
    if self._num_styles > 0:
      if 'motion_id' in state.info:
        style_idx = state.info['motion_id']
      else:
        style_idx = jax.random.randint(style_rng, (), 0, self._num_styles)
      style_one_hot = jax.nn.one_hot(style_idx, self._num_styles)
      state.info['style_idx'] = style_idx
      state.info['style_one_hot'] = style_one_hot
      # Append style one-hot to policy observation (handles dict or flat array)
      state = state.replace(obs=self._append_style_to_obs(state.obs, style_one_hot))

    return state

  def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
    # Compute AMP obs from pre-step state
    prev_amp_obs = self._compute_amp_obs_single(state.data)

    # Step the inner environment (physics, rewards, termination)
    next_state = self._env.step(state, action)

    # Compute AMP obs from post-step state
    curr_amp_obs = self._compute_amp_obs_single(next_state.data)

    # Store transition (s, s') for discriminator
    next_state.info['amp_obs'] = jp.concatenate([prev_amp_obs, curr_amp_obs])
    next_state.info['amp_obs_single'] = curr_amp_obs
    next_state.info['amp_obs_prev'] = prev_amp_obs
    next_state.info['task_reward'] = next_state.reward

    # Style conditioning: propagate style from previous state and append to obs
    if self._num_styles > 0:
      next_state.info['style_idx'] = state.info['style_idx']
      next_state.info['style_one_hot'] = state.info['style_one_hot']
      next_state = next_state.replace(
          obs=self._append_style_to_obs(next_state.obs, state.info['style_one_hot']),
      )

    return next_state

  @staticmethod
  def _append_style_to_obs(obs, style_one_hot):
    """Append style one-hot to obs, handling both dict and flat array formats."""
    if isinstance(obs, dict):
      return {
          k: jp.concatenate([v, style_one_hot]) for k, v in obs.items()
      }
    return jp.concatenate([obs, style_one_hot])

  def _compute_amp_obs_single(self, data: mjx.Data) -> jax.Array:
    return amp_obs.compute_amp_obs_single(
        data,
        self._env.mjx_model,
        self._amp_obs_config,
        self._amp_ee_body_ids,
    )
