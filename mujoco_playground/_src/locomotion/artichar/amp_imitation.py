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
"""AMP (Adversarial Motion Priors) imitation environment for Artichar.

This module extends the base imitation environment to support AMP-style
training by:
1. Computing AMP observations (s, s') during simulation
2. Exposing AMP observations in state info for discriminator training
3. Supporting both task rewards and placeholder for style rewards

The style rewards are computed externally by the AMP training loop using
the discriminator, not within this environment.

Reference: AMP: Adversarial Motion Priors for Stylized Physics-Based Character Control
           (Peng et al., 2021) https://arxiv.org/abs/2104.02180
"""

from typing import Any, Dict, Optional, Union

import jax
import jax.numpy as jp
from ml_collections import config_dict
from mujoco import mjx

from mujoco_playground._src import mjx_env
from mujoco_playground._src.locomotion.artichar import amp_obs
from mujoco_playground._src.locomotion.artichar import base
from mujoco_playground._src.locomotion.artichar import imitation


def default_config() -> config_dict.ConfigDict:
  """Default configuration for AMP imitation environment."""
  # Start with base imitation config
  config = imitation.default_config()

  # Add AMP-specific configuration
  config.amp = config_dict.create(
      # AMP observation settings
      include_joint_pos=True,
      include_joint_vel=True,
      include_root_vel=True,
      include_root_angvel=True,
      include_ee_pos=True,
      include_ee_vel=False,
      ee_body_names=['lfoot', 'rfoot', 'lhand', 'rhand'],
      root_body_id=1,

      # Reward settings (actual style rewards computed by trainer)
      # These are just for bookkeeping/logging
      task_reward_weight=0.0,  # Pure AMP: no task reward
      style_reward_weight=1.0,
  )

  return config


class AMPImitation(imitation.Imitation):
  """AMP-based imitation environment.

  This environment extends the DeepMimic imitation environment to support
  AMP training by computing and exposing AMP observations.

  Key differences from base Imitation:
  1. Tracks previous state for (s, s') transition computation
  2. Computes AMP observations each step
  3. Exposes amp_obs in state.info for discriminator training
  4. Task rewards can be optionally disabled (pure AMP)

  The style rewards are NOT computed here - they are computed by the
  AMP trainer using the discriminator network.
  """

  def __init__(
      self,
      config: config_dict.ConfigDict,
      task: str = "flat_terrain",
      config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None,
  ):
    """Initialize AMP imitation environment.

    Args:
      config: Environment configuration.
      task: Task type (flat_terrain).
      config_overrides: Optional configuration overrides.
    """
    super().__init__(config, task, config_overrides)

    # Initialize AMP observation configuration
    amp_config = config.get('amp', config_dict.create())
    self._amp_obs_config = amp_obs.AMPObsConfig(
        include_joint_pos=amp_config.get('include_joint_pos', True),
        include_joint_vel=amp_config.get('include_joint_vel', True),
        include_root_vel=amp_config.get('include_root_vel', True),
        include_root_angvel=amp_config.get('include_root_angvel', True),
        include_ee_pos=amp_config.get('include_ee_pos', True),
        include_ee_vel=amp_config.get('include_ee_vel', False),
        ee_body_names=tuple(amp_config.get('ee_body_names', ['lfoot', 'rfoot', 'lhand', 'rhand'])),
        root_body_id=amp_config.get('root_body_id', 1),
    )

    # Pre-compute end-effector body IDs
    import mujoco
    from absl import logging
    self._amp_ee_body_ids = []
    missing_bodies = []
    for name in self._amp_obs_config.ee_body_names:
      try:
        body_id = mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_BODY, name)
        if body_id >= 0:
          self._amp_ee_body_ids.append(body_id)
        else:
          missing_bodies.append(name)
      except Exception:
        missing_bodies.append(name)
    if missing_bodies:
      logging.warning(
          f'AMP ee_body_names not found in model: {missing_bodies}. '
          f'Found {len(self._amp_ee_body_ids)}/{len(self._amp_obs_config.ee_body_names)}. '
          f'EE features will be reduced or disabled.'
      )
    self._amp_ee_body_ids = jp.array(self._amp_ee_body_ids, dtype=jp.int32)

    # Compute AMP observation dimension (use actual found bodies, not config count)
    num_ee_found = len(self._amp_ee_body_ids)
    self._amp_obs_dim = amp_obs.get_amp_obs_dim(
        self.mjx_model, self._amp_obs_config, num_ee_found=num_ee_found
    )
    self._amp_transition_dim = 2 * self._amp_obs_dim

    # Task reward weight (style reward computed externally)
    self._task_reward_weight = amp_config.get('task_reward_weight', 0.0)

    # ADD: precomputed per-frame reference AMP obs, set via set_ref_amp_obs()
    self._ref_single_obs = None

    # Dilated history buffer for ProtoMotions-style disc.
    # Configured externally via set_disc_history_steps() before reset().
    self._disc_history_steps = None
    self._disc_history_size = 0

  @property
  def amp_obs_dim(self) -> int:
    """Dimension of single AMP observation."""
    return self._amp_obs_dim

  @property
  def amp_transition_dim(self) -> int:
    """Dimension of AMP transition observation (s, s')."""
    return self._amp_transition_dim

  def set_disc_history_steps(self, steps: list) -> None:
    """Configure dilated history buffer for ProtoMotions-style disc.

    Must be called before reset(). The buffer stores the last max(steps)+1
    single AMP observations so the training loop can gather at dilated offsets.

    Args:
      steps: Dilated history offsets, e.g. [1, 2, 4, 8, 16].
    """
    self._disc_history_steps = sorted(steps)
    self._disc_history_size = max(steps) + 1

  def set_ref_amp_obs(self, ref_single_obs: jax.Array) -> None:
    """Store precomputed per-frame AMP observations from reference motion.

    Called by the training script after AMPDataset precomputes kinematics.
    Used by ADD to compute displacement = ref_obs - agent_obs each step.

    Args:
      ref_single_obs: Per-frame reference AMP observations, shape (T, amp_obs_dim).
    """
    assert ref_single_obs.shape[-1] == self._amp_obs_dim, (
        f"ref_single_obs dim {ref_single_obs.shape[-1]} != amp_obs_dim {self._amp_obs_dim}")
    self._ref_single_obs = ref_single_obs

  def reset(self, rng: jax.Array) -> mjx_env.State:
    """Reset environment and initialize AMP tracking.

    Args:
      rng: Random key for initialization.

    Returns:
      Initial environment state with AMP info.
    """
    state = super().reset(rng)

    # Store initial data for AMP transition computation
    # We need the previous state to compute (s, s')
    state.info['prev_data_qpos'] = state.data.qpos
    state.info['prev_data_qvel'] = state.data.qvel
    state.info['prev_data_xpos'] = state.data.xpos
    state.info['prev_data_xquat'] = state.data.xquat

    # Compute initial AMP observation (will be zeros for transition at reset)
    initial_amp_obs = self._compute_amp_obs_single(state.data)
    state.info['amp_obs'] = jp.zeros(self._amp_transition_dim)
    state.info['amp_obs_single'] = initial_amp_obs
    state.info['amp_obs_prev'] = initial_amp_obs
    state.info['task_reward'] = jp.float32(0.0)

    # ADD: displacement observation (zeros = perfect tracking at reset)
    state.info['add_obs'] = jp.zeros(self._amp_transition_dim)

    # Dilated history buffer: ring buffer of single obs for ProtoMotions-style disc.
    # Initialized with copies of the initial obs (no history at reset).
    if self._disc_history_size > 0:
      state.info['amp_obs_history'] = jp.broadcast_to(
          initial_amp_obs, (self._disc_history_size, self._amp_obs_dim)
      ).copy()
      state.info['amp_obs_history_ptr'] = jp.int32(0)

    return state

  def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
    """Step environment and compute AMP observations.

    Args:
      state: Current environment state.
      action: Action to execute.

    Returns:
      Next environment state with AMP observations.
    """
    # Store current state before stepping (for AMP transition)
    prev_amp_obs = self._compute_amp_obs_single(state.data)
    # super().step() updates state.info in place, so read the frame index first.
    prev_ref_index = state.info['ref_index']

    # Execute base step (physics, rewards, termination)
    next_state = super().step(state, action)

    # Compute current AMP observation
    curr_amp_obs = self._compute_amp_obs_single(next_state.data)

    # Compute AMP transition observation: [obs(t), obs(t+1)]
    amp_transition = jp.concatenate([prev_amp_obs, curr_amp_obs])

    # Store AMP observations in info
    next_state.info['amp_obs'] = amp_transition
    next_state.info['amp_obs_single'] = curr_amp_obs
    next_state.info['amp_obs_prev'] = prev_amp_obs

    # Update dilated history ring buffer
    if self._disc_history_size > 0:
      ptr = state.info['amp_obs_history_ptr']
      history = state.info['amp_obs_history']
      history = history.at[ptr].set(curr_amp_obs)
      next_state.info['amp_obs_history'] = history
      next_state.info['amp_obs_history_ptr'] = (ptr + 1) % self._disc_history_size

    # Store task reward separately (style reward computed by trainer)
    next_state.info['task_reward'] = next_state.reward

    # ADD: compute displacement between reference and agent AMP observations.
    # ref_index before step aligns with prev_amp_obs, ref_index after step
    # (already incremented by super().step()) aligns with curr_amp_obs.
    if self._ref_single_obs is not None:
      ref_obs_prev = self._ref_single_obs[prev_ref_index]
      ref_obs_curr = self._ref_single_obs[next_state.info['ref_index']]
      disp_prev = ref_obs_prev - prev_amp_obs
      disp_curr = ref_obs_curr - curr_amp_obs
      next_state.info['add_obs'] = jp.concatenate([disp_prev, disp_curr])
    else:
      next_state.info['add_obs'] = jp.zeros(self._amp_transition_dim)

    # Update prev_data for next transition
    next_state.info['prev_data_qpos'] = next_state.data.qpos
    next_state.info['prev_data_qvel'] = next_state.data.qvel
    next_state.info['prev_data_xpos'] = next_state.data.xpos
    next_state.info['prev_data_xquat'] = next_state.data.xquat

    # Task reward scaling is handled by ppo_amp_train.training_step(),
    # not here. The raw task reward flows through state.reward.

    return next_state

  def _compute_amp_obs_single(self, data: mjx.Data) -> jax.Array:
    """Compute AMP observation for a single state.

    Args:
      data: MuJoCo simulation data.

    Returns:
      AMP observation vector.
    """
    return amp_obs.compute_amp_obs_single(
        data,
        self.mjx_model,
        self._amp_obs_config,
        self._amp_ee_body_ids,
    )

  def compute_amp_obs_transition(
      self,
      data: mjx.Data,
      prev_data: mjx.Data,
  ) -> jax.Array:
    """Compute AMP transition observation from two states.

    This is a public method for external use (e.g., computing observations
    from reference data).

    Args:
      data: Current simulation data (state at t+1).
      prev_data: Previous simulation data (state at t).

    Returns:
      Concatenated AMP observation [obs(t), obs(t+1)].
    """
    return amp_obs.compute_amp_obs_transition(
        data,
        prev_data,
        self.mjx_model,
        self._amp_obs_config,
        self._amp_ee_body_ids,
    )

  def get_amp_obs_fn(self):
    """Get a function for computing AMP observations.

    Returns a callable that can be used by the AMP trainer to compute
    observations from arbitrary state data.

    Returns:
      Callable (data, prev_data) -> amp_obs_transition
    """
    def amp_obs_fn(data: mjx.Data, prev_data: mjx.Data) -> jax.Array:
      return self.compute_amp_obs_transition(data, prev_data)
    return amp_obs_fn


def create_amp_imitation_env(
    config: Optional[config_dict.ConfigDict] = None,
    task: str = "flat_terrain",
    config_overrides: Optional[Dict] = None,
) -> AMPImitation:
  """Factory function to create an AMP imitation environment.

  Args:
    config: Environment configuration. If None, uses default.
    task: Task type.
    config_overrides: Optional configuration overrides.

  Returns:
    AMPImitation environment instance.
  """
  if config is None:
    config = default_config()
  return AMPImitation(config, task, config_overrides)
