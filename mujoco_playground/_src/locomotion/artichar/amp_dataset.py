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
"""AMP (Adversarial Motion Priors) motion dataset.

This module provides functionality to load reference motion data and convert it
to AMP observation format for discriminator training.

Reference: AMP: Adversarial Motion Priors for Stylized Physics-Based Character Control
           (Peng et al., 2021) https://arxiv.org/abs/2104.02180
"""

from typing import Optional, Tuple

from absl import logging
import jax
import jax.numpy as jp
from mujoco import mjx

from mujoco_playground._src import mjx_env
from mujoco_playground._src.locomotion.artichar import amp_obs


class AMPDataset:
  """Dataset of AMP observations from reference motions.

  This class precomputes AMP observations from reference motion data for
  efficient sampling during discriminator training. It stores state transitions
  (s, s') which capture motion dynamics.

  Attributes:
    amp_observations: Precomputed AMP transition observations, shape (N, obs_dim*2).
    num_frames: Number of transition frames in the dataset.
    obs_dim: Dimension of a single AMP observation.
    transition_dim: Dimension of transition observation (2 * obs_dim).
  """

  def __init__(
      self,
      ref_data: jax.Array,
      model: mjx.Model,
      mj_model,
      config: amp_obs.AMPObsConfig,
      naconmax: int,
      njmax: int,
      precompute_kinematics: bool = True,
      motion_boundaries: list = None,
      disc_history_frames: int = 2,
      disc_history_steps: list = None,
  ):
    """Initialize AMP dataset from reference motion data.

    Args:
      ref_data: Reference trajectory data, shape (T, nq+nv).
      model: MuJoCo MJX model.
      mj_model: MuJoCo model (for data creation).
      config: AMP observation configuration.
      naconmax: Maximum number of contacts for data creation.
      njmax: Maximum number of joint DOFs for data creation.
      precompute_kinematics: Whether to run kinematics for end-effector positions.
      motion_boundaries: Frame indices where each motion clip starts. When
        provided, transitions spanning clip boundaries are excluded so the
        discriminator never sees teleportation artifacts.
      disc_history_frames: Number of consecutive frames per discriminator input.
        Default 2 = original AMP (s, s'). Ignored when disc_history_steps is set.
      disc_history_steps: Dilated history offsets (ProtoMotions-style).
        E.g. [1, 2, 4, 8, 16] means the disc sees obs at t, t-1, t-2, t-4, t-8, t-16.
        Each offset is in units of ctrl_dt steps. The current frame (t) is always
        included as the first element. When set, overrides disc_history_frames.
    """
    self._config = config
    self._model = model
    self._mj_model = mj_model
    self._nconmax = naconmax
    self._njmax = njmax

    # Get end-effector body IDs
    import mujoco
    self._ee_body_ids = []
    for name in config.ee_body_names:
      try:
        body_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, name)
        if body_id >= 0:
          self._ee_body_ids.append(body_id)
      except Exception:
        logging.warning(f'AMP Dataset: End-effector body "{name}" not found.')
    self._ee_body_ids = jp.array(self._ee_body_ids, dtype=jp.int32)

    # Build set of boundary indices where transitions are invalid.
    # A boundary at frame B means the transition (B-1, B) spans two clips.
    self._boundary_set = set()
    if motion_boundaries and len(motion_boundaries) > 1:
      # Skip index 0 (first clip start is not a boundary transition)
      for b in motion_boundaries[1:]:
        self._boundary_set.add(b)

    # Compute observation dimension (use actual found bodies, not config count)
    self.obs_dim = amp_obs.get_amp_obs_dim(
        model, config, num_ee_found=len(self._ee_body_ids)
    )

    # Dilated history (ProtoMotions-style) takes priority over consecutive frames.
    # disc_history_steps=[1,2,4,8,16] → disc sees [obs(t), obs(t-1), obs(t-2), obs(t-4), obs(t-8), obs(t-16)]
    if disc_history_steps is not None and len(disc_history_steps) > 0:
      self.disc_history_steps = sorted(disc_history_steps)
      # Total frames in one disc input = current frame + len(steps)
      self.disc_history_frames = len(self.disc_history_steps) + 1
      self._use_dilated = True
    else:
      self.disc_history_steps = None
      self.disc_history_frames = disc_history_frames
      self._use_dilated = False

    self.transition_dim = self.disc_history_frames * self.obs_dim

    logging.info(f'AMP Dataset: Computing observations from {len(ref_data)} frames...')
    if self._use_dilated:
      logging.info(f'AMP Dataset: Dilated history steps={self.disc_history_steps}, '
                   f'{self.disc_history_frames} frames, transition dim={self.transition_dim}')
    else:
      logging.info(f'AMP Dataset: Consecutive history={self.disc_history_frames} frames, '
                   f'transition dim={self.transition_dim}')
    if self._boundary_set:
      logging.info(f'AMP Dataset: Excluding {len(self._boundary_set)} cross-motion boundary transitions')

    # Precompute AMP observations for all frames
    if precompute_kinematics:
      self.amp_observations = self._precompute_with_kinematics(ref_data)
    else:
      self.amp_observations = self._precompute_without_kinematics(ref_data)

    # Number of valid transitions (T-1 minus excluded boundaries)
    self.num_frames = len(self.amp_observations)
    logging.info(f'AMP Dataset: {self.num_frames} transition observations precomputed.')

    # Style labels: assign each transition a style index based on motion_boundaries
    self.num_styles = max(len(motion_boundaries), 1) if motion_boundaries else 1
    self.style_labels = self._assign_style_labels(
        len(ref_data), motion_boundaries
    )
    logging.info(f'AMP Dataset: {self.num_styles} styles, label distribution: '
                 f'{[int(jp.sum(self.style_labels == i)) for i in range(self.num_styles)]}')

  def _precompute_with_kinematics(self, ref_data: jax.Array) -> jax.Array:
    """Precompute AMP observations with full kinematics for end-effector positions.

    Args:
      ref_data: Reference trajectory, shape (T, nq+nv).

    Returns:
      AMP transition observations, shape (T-1, transition_dim).
    """
    # Compute single observations for each frame
    single_obs_list = []

    for i in range(len(ref_data)):
      qpos = ref_data[i, :self._model.nq]
      qvel = ref_data[i, self._model.nq:self._model.nq + self._model.nv]

      # Create mjx.Data and run kinematics
      data = mjx_env.make_data(
          self._mj_model,
          qpos=qpos,
          qvel=qvel,
          impl=self._model.impl.value if hasattr(self._model.impl, 'value') else 'mjx',
          naconmax=self._nconmax,
          njmax=self._njmax,
      )
      data = mjx.kinematics(self._model, data)

      obs = amp_obs.compute_amp_obs_single(
          data, self._model, self._config, self._ee_body_ids
      )
      single_obs_list.append(obs)

    single_obs = jp.stack(single_obs_list)
    self.single_observations = single_obs  # Per-frame obs for ADD displacement lookup

    # Create transition observations, excluding cross-motion boundaries
    return self._build_transitions(single_obs)

  def _precompute_without_kinematics(self, ref_data: jax.Array) -> jax.Array:
    """Precompute AMP observations without kinematics (no end-effector positions).

    This is faster but doesn't include end-effector position features.

    Args:
      ref_data: Reference trajectory, shape (T, nq+nv).

    Returns:
      AMP transition observations, shape (N, transition_dim) where N excludes
      boundary transitions.
    """
    # Compute observations using only qpos/qvel
    single_obs_list = []

    for i in range(len(ref_data)):
      qpos = ref_data[i, :self._model.nq]
      qvel = ref_data[i, self._model.nq:self._model.nq + self._model.nv]

      obs = amp_obs.compute_amp_obs_from_qpos_qvel(
          qpos, qvel, self._model, self._config, self._ee_body_ids
      )
      single_obs_list.append(obs)

    single_obs = jp.stack(single_obs_list)
    self.single_observations = single_obs  # Per-frame obs for ADD displacement lookup

    # Create transition observations, excluding cross-motion boundaries
    return self._build_transitions(single_obs)

  def _assign_style_labels(
      self, total_frames: int, motion_boundaries: list
  ) -> jax.Array:
    """Assign a style index to each valid transition based on motion boundaries.

    Each motion clip between boundaries[i] and boundaries[i+1] gets label i.
    Transitions at boundaries are excluded (handled by _build_transitions).
    """
    import numpy as _np
    if not motion_boundaries or len(motion_boundaries) <= 1:
      # Single motion clip — all transitions get label 0
      return jp.zeros(self.num_frames, dtype=jp.int32)

    # Per-frame labels (before transition filtering)
    frame_labels = _np.zeros(total_frames, dtype=_np.int32)
    boundaries = sorted(motion_boundaries) + [total_frames]
    for style_idx in range(len(boundaries) - 1):
      start, end = boundaries[style_idx], boundaries[style_idx + 1]
      frame_labels[start:end] = style_idx

    # Build valid window start indices (must match _build_transitions logic)
    if self._use_dilated:
      max_step = max(self.disc_history_steps)
      if not self._boundary_set:
        valid_anchors = list(range(max_step, total_frames))
      else:
        valid_anchors = []
        for t in range(max_step, total_frames):
          lookback_frames = [t - s for s in self.disc_history_steps]
          spans_boundary = any(
              any(lf < b <= t for b in self._boundary_set)
              for lf in lookback_frames
          )
          if not spans_boundary:
            valid_anchors.append(t)
      return jp.array(frame_labels[valid_anchors], dtype=jp.int32)

    N = self.disc_history_frames
    if not self._boundary_set:
      valid_starts = list(range(total_frames - N + 1))
    else:
      valid_starts = [
          i for i in range(total_frames - N + 1)
          if not any((i < b <= i + N - 1) for b in self._boundary_set)
      ]
    return jp.array(frame_labels[valid_starts], dtype=jp.int32)

  def _build_transitions(self, single_obs: jax.Array) -> jax.Array:
    """Build multi-frame windows from single-frame observations.

    Supports two modes:
      - Consecutive (original AMP / hist4): [obs(t), obs(t+1), ..., obs(t+N-1)]
      - Dilated (ProtoMotions-style): [obs(t), obs(t-s1), obs(t-s2), ...]
        where s1, s2, ... are the disc_history_steps offsets.

    Dilated mode produces geometrically spaced temporal context, giving the
    discriminator access to different timescales without redundant consecutive
    frames. E.g. steps=[1,2,4,8,16] at dt=0.024s covers 24ms to 384ms.

    Args:
      single_obs: Per-frame observations, shape (T, obs_dim).

    Returns:
      Windowed observations, shape (num_valid_windows, disc_history_frames * obs_dim).
    """
    T = len(single_obs)

    if self._use_dilated:
      return self._build_dilated_transitions(single_obs)

    # --- Consecutive mode (original) ---
    N = self.disc_history_frames
    if N < 2 or T < N:
      logging.warning(f'AMP Dataset: Cannot build {N}-frame windows from {T} frames, '
                      f'falling back to 2-frame transitions')
      N = 2

    if not self._boundary_set:
      windows = []
      for offset in range(N):
        windows.append(single_obs[offset:T - N + 1 + offset])
      return jp.concatenate(windows, axis=-1)

    valid_starts = []
    for i in range(T - N + 1):
      spans_boundary = any(
          (i < b <= i + N - 1) for b in self._boundary_set
      )
      if not spans_boundary:
        valid_starts.append(i)

    valid_starts = jp.array(valid_starts, dtype=jp.int32)
    windows = []
    for offset in range(N):
      windows.append(single_obs[valid_starts + offset])
    return jp.concatenate(windows, axis=-1)

  def _build_dilated_transitions(self, single_obs: jax.Array) -> jax.Array:
    """Build dilated-history windows (ProtoMotions-style).

    For disc_history_steps=[1, 2, 4, 8, 16], each window centered at frame t
    contains: [obs(t), obs(t-1), obs(t-2), obs(t-4), obs(t-8), obs(t-16)].
    Frame t must be >= max(steps) so all lookback indices are valid.

    The current frame is first, followed by history frames in increasing
    offset order. This gives the disc: current state + velocity (t-1) +
    acceleration (t-2) + medium-term context (t-4, t-8) + long-term (t-16).

    Args:
      single_obs: Per-frame observations, shape (T, obs_dim).

    Returns:
      Dilated windows, shape (num_valid, (len(steps)+1) * obs_dim).
    """
    T = len(single_obs)
    max_step = max(self.disc_history_steps)

    # Valid anchor frames: t must be >= max_step so all lookbacks are in range
    # For looping motions, we wrap around. For non-looping, we skip early frames.
    if not self._boundary_set:
      valid_anchors = list(range(max_step, T))
    else:
      # Exclude anchors where any lookback frame crosses a motion boundary
      valid_anchors = []
      for t in range(max_step, T):
        lookback_frames = [t - s for s in self.disc_history_steps]
        # Check that none of the lookback frames are in a different clip than t
        spans_boundary = any(
            any(lf < b <= t for b in self._boundary_set)
            for lf in lookback_frames
        )
        if not spans_boundary:
          valid_anchors.append(t)

    if not valid_anchors:
      logging.warning(f'AMP Dataset: No valid dilated windows (T={T}, max_step={max_step}). '
                      f'Falling back to 2-frame transitions.')
      self._use_dilated = False
      self.disc_history_frames = 2
      self.disc_history_steps = None
      self.transition_dim = 2 * self.obs_dim
      return self._build_transitions(single_obs)

    valid_anchors = jp.array(valid_anchors, dtype=jp.int32)

    # Build windows: [obs(t), obs(t-s1), obs(t-s2), ...]
    windows = [single_obs[valid_anchors]]  # Current frame
    for step in self.disc_history_steps:
      windows.append(single_obs[valid_anchors - step])  # Lookback frames

    logging.info(f'AMP Dataset: Built {len(valid_anchors)} dilated windows '
                 f'(max lookback={max_step} frames = {max_step * 0.024:.2f}s)')
    return jp.concatenate(windows, axis=-1)

  def sample(
      self,
      rng: jax.Array,
      batch_size: int,
      ref_noise_std: float = 0.0,
  ) -> jax.Array:
    """Sample random AMP transition observations from the dataset.

    Args:
      rng: JAX random key.
      batch_size: Number of samples to draw.
      ref_noise_std: Gaussian noise std to add to expert transitions. Helps the
        discriminator develop sensitivity for near-static motions (e.g. Wounded
        walk) where 92%+ of frame pairs are near-identical without noise.

    Returns:
      Sampled AMP transition observations, shape (batch_size, transition_dim).
    """
    rng_idx, rng_noise = jax.random.split(rng)
    indices = jax.random.randint(rng_idx, (batch_size,), 0, self.num_frames)
    samples = self.amp_observations[indices]

    # Inject per-feature Gaussian noise to prevent discriminator overfitting
    # on near-identical expert samples. Applied after normalization (features
    # are already in comparable scales via EmpiricalNormalization in the disc).
    if ref_noise_std > 0.0:
      noise = jax.random.normal(rng_noise, samples.shape) * ref_noise_std
      samples = samples + noise

    return samples

  def sample_with_labels(
      self, rng: jax.Array, batch_size: int
  ) -> Tuple[jax.Array, jax.Array]:
    """Sample transitions with their style labels.

    Returns:
      Tuple of (transitions, style_labels) where transitions has shape
      (batch_size, transition_dim) and style_labels has shape (batch_size,).
    """
    indices = jax.random.randint(rng, (batch_size,), 0, self.num_frames)
    return self.amp_observations[indices], self.style_labels[indices]

  def sample_single(self, rng: jax.Array, batch_size: int) -> Tuple[jax.Array, jax.Array]:
    """Sample random single AMP observations (both s and s' separately).

    This is useful when you need to process s and s' differently.

    Args:
      rng: JAX random key.
      batch_size: Number of samples to draw.

    Returns:
      Tuple of (obs_t, obs_tp1), each shape (batch_size, obs_dim).
    """
    transitions = self.sample(rng, batch_size)
    obs_t = transitions[:, :self.obs_dim]
    obs_tp1 = transitions[:, self.obs_dim:]
    return obs_t, obs_tp1


def create_amp_dataset(
    ref_data: jax.Array,
    model: mjx.Model,
    mj_model,
    ee_body_names: Optional[tuple] = None,
    naconmax: int = 8 * 8192,
    njmax: int = 40 * 2 + 100 * 4,
    include_ee_pos: bool = True,
    include_ee_vel: bool = False,
    motion_boundaries: list = None,
    disc_history_frames: int = 2,
    disc_history_steps: list = None,
) -> AMPDataset:
  """Factory function to create an AMP dataset with default configuration.

  Args:
    ref_data: Reference trajectory data, shape (T, nq+nv).
    model: MuJoCo MJX model.
    mj_model: MuJoCo model.
    ee_body_names: End-effector body names. If None, uses defaults.
    naconmax: Maximum contacts for data creation.
    njmax: Maximum joint DOFs for data creation.
    include_ee_pos: Include end-effector positions.
    include_ee_vel: Include end-effector velocities.
    motion_boundaries: Frame indices where each motion clip starts. Transitions
      at these boundaries are excluded from the dataset.

  Returns:
    AMPDataset instance.
  """
  if ee_body_names is None:
    ee_body_names = ('lfoot', 'rfoot', 'lhand', 'rhand')

  config = amp_obs.AMPObsConfig(
      include_joint_pos=True,
      include_joint_vel=True,
      include_root_vel=True,
      include_root_angvel=True,
      include_ee_pos=include_ee_pos,
      include_ee_vel=include_ee_vel,
      ee_body_names=ee_body_names,
      root_body_id=1,
  )

  return AMPDataset(
      ref_data=ref_data,
      model=model,
      mj_model=mj_model,
      config=config,
      naconmax=naconmax,
      njmax=njmax,
      precompute_kinematics=include_ee_pos or include_ee_vel,
      motion_boundaries=motion_boundaries,
      disc_history_frames=disc_history_frames,
      disc_history_steps=disc_history_steps,
  )


class AMPReplayBuffer:
  """Simple replay buffer for storing agent AMP observations.

  This buffer stores AMP transition observations from policy rollouts
  for discriminator training. It uses a circular buffer implementation.

  Attributes:
    capacity: Maximum number of observations to store.
    size: Current number of stored observations.
  """

  def __init__(self, capacity: int, obs_dim: int):
    """Initialize the replay buffer.

    Args:
      capacity: Maximum buffer capacity.
      obs_dim: Dimension of AMP transition observations.
    """
    self.capacity = capacity
    self.obs_dim = obs_dim
    self._buffer = jp.zeros((capacity, obs_dim))
    self._index = 0
    self.size = 0

  def add(self, observations: jax.Array) -> None:
    """Add observations to the buffer.

    Args:
      observations: AMP transition observations to add, shape (N, obs_dim).
    """
    n = len(observations)

    # Handle wraparound
    if self._index + n <= self.capacity:
      self._buffer = self._buffer.at[self._index:self._index + n].set(observations)
    else:
      # Split into two parts
      first_part = self.capacity - self._index
      self._buffer = self._buffer.at[self._index:].set(observations[:first_part])
      self._buffer = self._buffer.at[:n - first_part].set(observations[first_part:])

    self._index = (self._index + n) % self.capacity
    self.size = min(self.size + n, self.capacity)

  def sample(self, rng: jax.Array, batch_size: int) -> jax.Array:
    """Sample random observations from the buffer.

    Args:
      rng: JAX random key.
      batch_size: Number of samples to draw.

    Returns:
      Sampled observations, shape (batch_size, obs_dim).
    """
    indices = jax.random.randint(rng, (batch_size,), 0, self.size)
    return self._buffer[indices]

  def clear(self) -> None:
    """Clear the buffer."""
    self._buffer = jp.zeros((self.capacity, self.obs_dim))
    self._index = 0
    self.size = 0
