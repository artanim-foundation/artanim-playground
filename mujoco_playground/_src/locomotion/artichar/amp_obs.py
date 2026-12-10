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
"""AMP (Adversarial Motion Priors) observation extraction.

This module provides functions to extract AMP observations from simulation data.
The discriminator takes state transitions (s, s') as input to learn motion dynamics.

Reference: AMP: Adversarial Motion Priors for Stylized Physics-Based Character Control
           (Peng et al., 2021) https://arxiv.org/abs/2104.02180
"""

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import jax
import jax.numpy as jp
from mujoco import mjx
from mujoco.mjx._src import math as mjx_math

from mujoco_playground._src.locomotion.artichar import base


@dataclass
class AMPObsConfig:
  """Configuration for AMP observation features.

  Attributes:
    include_joint_pos: Include joint positions (excluding root).
    include_joint_vel: Include joint velocities (excluding root).
    include_root_vel: Include root linear velocity in local frame.
    include_root_angvel: Include root angular velocity in local frame.
    include_ee_pos: Include end-effector positions relative to root.
    include_ee_vel: Include end-effector velocities in local frame.
    ee_body_names: Names of end-effector bodies to track.
    root_body_id: Body ID for the root (pelvis/hips).
  """
  include_joint_pos: bool = True
  include_joint_vel: bool = True
  include_root_vel: bool = True
  include_root_angvel: bool = True
  include_ee_pos: bool = True
  include_ee_vel: bool = False
  ee_body_names: Sequence[str] = ('lfoot', 'rfoot', 'lhand', 'rhand')
  root_body_id: int = 1


def rotate_to_local(vec: jax.Array, quat: jax.Array) -> jax.Array:
  """Rotate a vector from world frame to local frame using quaternion.

  Args:
    vec: Vector in world frame, shape (3,).
    quat: Quaternion representing rotation from local to world, shape (4,).

  Returns:
    Vector in local frame, shape (3,).
  """
  # Inverse rotation: rotate from world to local
  quat_inv = mjx_math.quat_inv(quat)
  return mjx_math.rotate(vec, quat_inv)


def compute_amp_obs_single(
    data: mjx.Data,
    model: mjx.Model,
    config: AMPObsConfig,
    ee_body_ids: Optional[jax.Array] = None,
) -> jax.Array:
  """Compute AMP observation for a single state.

  Features are computed in the root-local frame for translation and
  rotation invariance, which helps generalization.

  Args:
    data: MuJoCo simulation data.
    model: MuJoCo model.
    config: AMP observation configuration.
    ee_body_ids: Pre-computed end-effector body IDs (optional).

  Returns:
    AMP observation vector containing selected features.
  """
  obs_parts = []

  # Joint positions (exclude 7-DOF freejoint root: xyz + quaternion)
  if config.include_joint_pos:
    # Convert ball joints to euler if needed, then exclude root
    joint_pos = base.qpos_to_euler(model, data.qpos)[7:]
    obs_parts.append(joint_pos)

  # Joint velocities (exclude 6-DOF freejoint root: linear + angular)
  if config.include_joint_vel:
    joint_vel = data.qvel[6:]
    obs_parts.append(joint_vel)

  # Root frame for local coordinates
  root_pos = data.xpos[config.root_body_id]
  root_quat = data.xquat[config.root_body_id]

  # Root linear velocity in local frame
  if config.include_root_vel:
    global_root_vel = data.qvel[:3]
    local_root_vel = rotate_to_local(global_root_vel, root_quat)
    obs_parts.append(local_root_vel)

  # Root angular velocity in local frame
  if config.include_root_angvel:
    global_root_angvel = data.qvel[3:6]
    local_root_angvel = rotate_to_local(global_root_angvel, root_quat)
    obs_parts.append(local_root_angvel)

  # End-effector positions relative to root (in local frame)
  if config.include_ee_pos and ee_body_ids is not None:
    ee_pos = data.xpos[ee_body_ids]
    # Transform to root-local frame: translate then rotate
    local_ee_pos = jax.vmap(
        lambda p: rotate_to_local(p - root_pos, root_quat)
    )(ee_pos)
    obs_parts.append(local_ee_pos.flatten())

  # End-effector velocities in local frame (optional)
  if config.include_ee_vel and ee_body_ids is not None:
    # Get end-effector velocities from cvel (6D: angular, linear)
    ee_cvel = data.cvel[ee_body_ids]
    ee_linvel = ee_cvel[:, 3:6]  # Linear velocity part
    local_ee_vel = jax.vmap(
        lambda v: rotate_to_local(v, root_quat)
    )(ee_linvel)
    obs_parts.append(local_ee_vel.flatten())

  return jp.concatenate(obs_parts)


def compute_amp_obs_transition(
    data: mjx.Data,
    prev_data: mjx.Data,
    model: mjx.Model,
    config: AMPObsConfig,
    ee_body_ids: Optional[jax.Array] = None,
) -> jax.Array:
  """Compute AMP observation as (s, s') state transition concatenation.

  The discriminator input is [obs(t), obs(t+1)], which allows it to
  learn motion dynamics rather than just static poses.

  Args:
    data: Current MuJoCo simulation data (state at t+1).
    prev_data: Previous MuJoCo simulation data (state at t).
    model: MuJoCo model.
    config: AMP observation configuration.
    ee_body_ids: Pre-computed end-effector body IDs (optional).

  Returns:
    Concatenated AMP observation [obs(t), obs(t+1)].
  """
  obs_t = compute_amp_obs_single(prev_data, model, config, ee_body_ids)
  obs_tp1 = compute_amp_obs_single(data, model, config, ee_body_ids)
  return jp.concatenate([obs_t, obs_tp1])


def get_amp_obs_dim(
    model: mjx.Model,
    config: AMPObsConfig,
    num_ee_found: Optional[int] = None,
) -> int:
  """Calculate the dimension of a single AMP observation.

  Args:
    model: MuJoCo model.
    config: AMP observation configuration.
    num_ee_found: Actual number of end-effector bodies found in the model.
        If None, uses len(config.ee_body_names) (assumes all found).

  Returns:
    Dimension of a single AMP observation vector.
  """
  dim = 0
  n_ee = num_ee_found if num_ee_found is not None else len(config.ee_body_names)

  if config.include_joint_pos:
    # After euler conversion, nu degrees of freedom (excluding root)
    dim += model.nu

  if config.include_joint_vel:
    # nv - 6 velocities (excluding root)
    dim += model.nv - 6

  if config.include_root_vel:
    dim += 3  # xyz linear velocity

  if config.include_root_angvel:
    dim += 3  # xyz angular velocity

  if config.include_ee_pos:
    dim += n_ee * 3  # xyz per end-effector

  if config.include_ee_vel:
    dim += n_ee * 3  # xyz velocity per end-effector

  return dim


def get_amp_transition_dim(
    model: mjx.Model,
    config: AMPObsConfig,
    num_ee_found: Optional[int] = None,
) -> int:
  """Get the dimension of AMP transition observation (s, s').

  Args:
    model: MuJoCo model.
    config: AMP observation configuration.
    num_ee_found: Actual number of end-effector bodies found.

  Returns:
    Dimension of concatenated transition observation.
  """
  return 2 * get_amp_obs_dim(model, config, num_ee_found=num_ee_found)


def compute_amp_obs_from_qpos_qvel(
    qpos: jax.Array,
    qvel: jax.Array,
    model: mjx.Model,
    config: AMPObsConfig,
    ee_body_ids: jax.Array,
) -> jax.Array:
  """Compute AMP observation from raw qpos/qvel without full mjx.Data.

  This is useful for computing AMP observations from reference motion data
  stored as (qpos, qvel) pairs without needing to run full kinematics.

  Args:
    qpos: Joint positions, shape (nq,).
    qvel: Joint velocities, shape (nv,).
    model: MuJoCo model.
    config: AMP observation configuration.
    ee_body_ids: End-effector body IDs.

  Returns:
    AMP observation vector.
  """
  obs_parts = []

  # Joint positions (exclude root)
  if config.include_joint_pos:
    joint_pos = base.qpos_to_euler(model, qpos)[7:]
    obs_parts.append(joint_pos)

  # Joint velocities (exclude root)
  if config.include_joint_vel:
    joint_vel = qvel[6:]
    obs_parts.append(joint_vel)

  # Root velocities in local frame
  root_quat = qpos[3:7]

  if config.include_root_vel:
    global_root_vel = qvel[:3]
    local_root_vel = rotate_to_local(global_root_vel, root_quat)
    obs_parts.append(local_root_vel)

  if config.include_root_angvel:
    global_root_angvel = qvel[3:6]
    local_root_angvel = rotate_to_local(global_root_angvel, root_quat)
    obs_parts.append(local_root_angvel)

  # For end-effector positions, we need kinematics
  # This will be computed via the dataset with pre-computed xpos
  if config.include_ee_pos:
    # Placeholder - dataset should provide pre-computed ee positions
    ee_dim = len(config.ee_body_names) * 3
    obs_parts.append(jp.zeros(ee_dim))

  if config.include_ee_vel:
    ee_dim = len(config.ee_body_names) * 3
    obs_parts.append(jp.zeros(ee_dim))

  return jp.concatenate(obs_parts)


def compute_amp_obs_from_ref_data(
    ref_frame: jax.Array,
    model: mjx.Model,
    config: AMPObsConfig,
    ee_body_ids: jax.Array,
    naconmax: int,
    njmax: int,
) -> jax.Array:
  """Compute AMP observation from reference motion frame with full kinematics.

  This function runs forward kinematics to compute end-effector positions
  from the reference motion data.

  Args:
    ref_frame: Reference frame data containing [qpos, qvel], shape (nq+nv,).
    model: MuJoCo model.
    config: AMP observation configuration.
    ee_body_ids: End-effector body IDs.
    naconmax: Maximum number of contacts for data creation.
    njmax: Maximum number of joints for data creation.

  Returns:
    AMP observation vector.
  """
  from mujoco_playground._src import mjx_env

  qpos = ref_frame[:model.nq]
  qvel = ref_frame[model.nq:model.nq + model.nv]

  # Create mjx.Data and run kinematics
  data = mjx_env.make_data(
      model.mj_model if hasattr(model, 'mj_model') else model,
      qpos=qpos,
      qvel=qvel,
      impl=model.impl.value if hasattr(model.impl, 'value') else 'mjx',
      naconmax=naconmax,
      njmax=njmax,
  )
  data = mjx.kinematics(model, data)

  return compute_amp_obs_single(data, model, config, ee_body_ids)


def create_amp_obs_fn(
    model: mjx.Model,
    config: Optional[AMPObsConfig] = None,
    ee_body_names: Optional[Sequence[str]] = None,
) -> Tuple[callable, callable, int, jax.Array]:
  """Create AMP observation functions with pre-computed body IDs.

  This factory function returns observation functions with the end-effector
  body IDs pre-computed for efficiency.

  Args:
    model: MuJoCo model.
    config: AMP observation configuration. If None, uses default.
    ee_body_names: Override end-effector body names.

  Returns:
    Tuple of:
      - single_obs_fn: Function to compute single state observation.
      - transition_obs_fn: Function to compute (s, s') transition observation.
      - obs_dim: Dimension of single observation.
      - ee_body_ids: Pre-computed end-effector body IDs.
  """
  import mujoco

  if config is None:
    config = AMPObsConfig()

  if ee_body_names is not None:
    config = AMPObsConfig(
        include_joint_pos=config.include_joint_pos,
        include_joint_vel=config.include_joint_vel,
        include_root_vel=config.include_root_vel,
        include_root_angvel=config.include_root_angvel,
        include_ee_pos=config.include_ee_pos,
        include_ee_vel=config.include_ee_vel,
        ee_body_names=ee_body_names,
        root_body_id=config.root_body_id,
    )

  # Get end-effector body IDs
  mj_model = model.mj_model if hasattr(model, 'mj_model') else model
  ee_body_ids = []
  for name in config.ee_body_names:
    try:
      body_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, name)
      if body_id >= 0:
        ee_body_ids.append(body_id)
    except Exception:
      pass  # Body not found, skip

  ee_body_ids = jp.array(ee_body_ids, dtype=jp.int32)

  # Create partial functions
  def single_obs_fn(data: mjx.Data) -> jax.Array:
    return compute_amp_obs_single(data, model, config, ee_body_ids)

  def transition_obs_fn(data: mjx.Data, prev_data: mjx.Data) -> jax.Array:
    return compute_amp_obs_transition(data, prev_data, model, config, ee_body_ids)

  obs_dim = get_amp_obs_dim(model, config, num_ee_found=len(ee_body_ids))

  return single_obs_fn, transition_obs_fn, obs_dim, ee_body_ids
