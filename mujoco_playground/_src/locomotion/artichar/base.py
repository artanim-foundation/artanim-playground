# mujoco_playground/mujoco_playground/_src/locomotion/apollo/base.py
# Copyright 2025 Artanim, Pierre Nagorny
# Copyright 2025 DeepMind Technologies Limited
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
"""Base classes for Artichar."""

from typing import Any, Dict, List, Optional, Union

from absl import logging
# from artichars.math import quat_to_euler  nan bug
from brax import math
from etils import epath
import jax
import jax.numpy as jp
from ml_collections import config_dict
import mujoco
from mujoco import mjx
from mujoco.mjx._src.math import axis_angle_to_quat, quat_inv, quat_to_mat, rotate
from mujoco.mjx._src.types import JointType
from mujoco_playground._src import mjx_env
import numpy as np
# from omegaconf import DictConfig
import pandas as pd
import time

from mujoco_playground._src.locomotion.artichar import constants as consts


def get_assets() -> Dict[str, bytes]:
  assets = {}
  # Playground assets.
  mjx_env.update_assets(assets, consts.ROOT_PATH / "xmls", "*.xml")
  mjx_env.update_assets(assets, consts.ROOT_PATH / "xmls" / "assets")
  return assets

def euler_to_quat(model: mjx._src.types.Model, angles: jax.Array) -> jax.Array:
  """Convert Euler angles to quaternions based on model ball joints or not."""

  dof_i = 0
  qpos = []
  for i in range(len(model.jnt_type)):
    jnt_typ = JointType(model.jnt_type[i])
    jnt_euler = angles[dof_i : dof_i + jnt_typ.dof_width()]
    jnt_q = jp.zeros(jnt_typ.qpos_width())
    if jnt_typ == JointType.FREE:
      # For free joint, extract the quaternion and convert to Euler angles
      # Assuming qpos layout: [x, y, z, qw, qx, qy, qz, ...]
      jnt_q = jnt_q.at[:3].set(jnt_euler[:3])
      jnt_q = jnt_q.at[3:7].set(math.euler_to_quat(jnt_euler[3:6]))
    elif jnt_typ == JointType.BALL:
      # For ball joint, extract the quaternion and convert to Euler angles
      jnt_q = math.euler_to_quat(jnt_euler)
    elif jnt_typ in (JointType.SLIDE, JointType.HINGE):
      # Hinge and slide joints are 1D, they can be treated as a single Euler angle
      jnt_q = jnt_euler
    else:
      raise ValueError(f"Unknown joint id{i} type: {jnt_typ} name: {model.joint_name[i]} addr: {model.jnt_qposadr[i]}")
    qpos.append(jnt_q)
    dof_i += jnt_typ.dof_width()
  return jp.concatenate(qpos)


def qpos_to_euler(model: mjx._src.types.Model, qpos: jax.Array) -> jax.Array:
  """Convert freejoint and ball joints quaternions to Euler angles (XYZ convention), keep others as is."""
  assert qpos.shape == (model.nq,), f"qpos.shape: {qpos.shape} != (model.nq,): {model.nq}"

  qpos_i = 0
  qpos_euler = []
  for i in range(len(model.jnt_type)):
    jnt_typ = JointType(model.jnt_type[i])
    q = qpos[qpos_i : qpos_i + jnt_typ.qpos_width()]
    if jnt_typ in (JointType.FREE, JointType.SLIDE, JointType.HINGE):
      # For freejoint, keep qpos
      # Hinge and slide joints are 1D, they can be treated as a single Euler angle
      qpos_euler.append(q)
    elif jnt_typ == JointType.BALL:
      # For ball joint, extract the quaternion and convert to Euler angles
      qpos_euler.append(math.quat_to_euler(q))
    else:
      raise ValueError(f"Unknown joint id{i} type: {jnt_typ} name: {model.joint_name[i]} addr: {model.jnt_qposadr[i]}")
    qpos_i += jnt_typ.qpos_width()
  return jp.concatenate(qpos_euler)


def qpos_to_actuator(model: mjx._src.types.Model, qpos: jax.Array) -> jax.Array:
  """Convert ball joint positions to actuator targets in Euler angles, keep others as is."""
  assert qpos.shape == (model.nq,), f"qpos.shape: {qpos.shape} != (mj_model.nq,): {model.nq}"

  actuators, qpos_i = jp.zeros(model.nu), 0
  for i in range(len(model.jnt_type)):
    jnt_typ = JointType(model.jnt_type[i])
    jnt_dofadr = model.jnt_dofadr[i]
    q = qpos[qpos_i : qpos_i + jnt_typ.qpos_width()]
    qpos_i += jnt_typ.qpos_width()
    jnt_euler = jp.zeros(jnt_typ.dof_width())
    if jnt_typ == JointType.FREE:
      continue
    elif jnt_typ == JointType.BALL:
      jnt_euler = math.quat_to_euler(q)
      actuators = actuators.at[jnt_dofadr:jnt_dofadr + 3].set(jnt_euler)
    elif jnt_typ in (JointType.SLIDE, JointType.HINGE):
      actuators = actuators.at[jnt_dofadr].set(q[0])
    else:
      raise ValueError(f"Unknown joint id{i} type: {jnt_typ} name: {model.joint_name[i]} addr: {model.jnt_dofadr[i]}")
  return actuators


class ArticharEnv(mjx_env.MjxEnv):
  """Base class for Artichar environments."""

  def __init__(
      self,
      xml_path: str,
      config: config_dict.ConfigDict,
      config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None,
  ) -> None:
    super().__init__(config, config_overrides)

    self._model_assets = get_assets()
    self._mj_model = mujoco.MjModel.from_xml_string(
        epath.Path(xml_path).read_text(), assets=self._model_assets
    )
    if self._mj_model.opt.timestep != self.sim_dt:
      logging.warning(f"mj_model timestep: {self._mj_model.opt.timestep} != config.sim_dt: {self.sim_dt}")
    if self._mj_model.opt.iterations != config.iterations:
      logging.warning(f"mj_model iterations: {self._mj_model.opt.iterations} != config.iterations: {config.iterations}")
    if self._mj_model.opt.ls_iterations != config.ls_iterations:
      logging.warning(f"mj_model ls_iterations: {self._mj_model.opt.ls_iterations} != config.ls_iterations: {config.ls_iterations}")
    if self._mj_model.opt.integrator != getattr(mujoco.mjtIntegrator, config.integrator):
      logging.warning(f"mj_model integrator: {self._mj_model.opt.integrator} != config.integrator: {config.integrator}")
    # print(self._mj_model.opt.integrator)
    # logging.warning(f"mj_model integrator: {self._mj_model.opt.integrator.name} != config.solver: {config.solver}")
    # import tt
    self._mj_model.opt.timestep = self.sim_dt
    self._mj_model.opt.iterations = config.iterations
    self._mj_model.opt.ls_iterations = config.ls_iterations
    self._mj_model.opt.integrator = getattr(mujoco.mjtIntegrator, config.integrator)
    # self._mj_model.opt.impratio = config.impratio
    # self._mj_model.opt.disableflags = self._mj_model.opt.disableflags & ~mujoco.mjtDisableBit.mjDSBL_EULERDAMP  # TODO: enable euler damp
    # Opt-in: MuJoCo Warp routes box-box pairs (feet on box props) through native CCD, which
    # lets a loaded foot sink ~1 cm per control step into the step (5 cm in 7 steps, CPU MuJoCo:
    # 0). With native CCD off, Warp uses its box_box primitive and matches CPU MuJoCo to 1 mm.
    if config.get('disable_nativeccd', False):
      self._mj_model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_NATIVECCD

    # if self._config.restricted_joint_range:  # TODO: tune Artichar restricted_joint_range
    #   self._mj_model.jnt_range[1:] = consts.RESTRICTED_JOINT_RANGE
    #   self._mj_model.actuator_ctrlrange[:] = consts.RESTRICTED_JOINT_RANGE

    self._mj_model.vis.global_.offwidth = 3840
    self._mj_model.vis.global_.offheight = 2160

    self._mjx_model = mjx.put_model(self._mj_model, impl=self._config.impl)
    self._xml_path = xml_path

    # Root body id is used for the end-effector root offset calculation
    # self._root_body_id = mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_BODY, consts.ROOT_BODY)
    # assert self._root_body_id != -1, f"root_body_id: {self._root_body_id} == -1 with name {consts.ROOT_BODY}"
    self._root_body_id = 1
    logging.info(f"_root_body_id: {self._root_body_id}, name: {mujoco.mj_id2name(self._mj_model, mujoco.mjtObj.mjOBJ_BODY, self._root_body_id)}")

    # Reference data for DeepMimic
    if 'ref_data' in self._config:
      self.ref_data = self.load_ref_data(self._config.ref_data)

  def load_ref_data(self, motion_files: Union[str, List[str]]):
    """Load reference data from motion files."""
    _start_time = time.time()
    time_between_frames = self._mj_model.opt.timestep * self.n_substeps  # Amount of time in seconds between transition. eq. env.dt.
    if isinstance(motion_files, str):
      motion_files = [motion_files]
    nb_ref_frames = 0
    nb_ref_files = 0
    # Track frame indices where each motion starts (for boundary-aware sampling)
    motion_boundaries = []
    logging.info(f'load_ref_data() Loading reference data from {len(motion_files)} motion files..')

    ref_data = None
    for _, motion_file in enumerate(motion_files):
      ref_qpos_qvel = pd.read_csv(motion_file)

      frame_duration = round(ref_qpos_qvel['time'][ref_qpos_qvel.index[1]] - ref_qpos_qvel['time'][ref_qpos_qvel.index[0]], 3)
      # assert frame_duration == time_between_frames, 'csv frame_duration: %f != env time_between_frames: %f' % (frame_duration, time_between_frames)
      assert time_between_frames >= frame_duration, 'env ctrl_dt must be >= motion_file frame_duration'

      nb_skip = round(time_between_frames / frame_duration)
      logging.warning(f'load_ref_data() Ref data {motion_file} framerate is at {1.0 / frame_duration:.2f}Hz. Will keep frames %{nb_skip} to match Mujoco env ctrl_dt at {1.0 / time_between_frames:.2f}Hz.' )

      # Interpolate missing frames at the end to match Mujoco env ctrl_dt
      # frames_to_interpolate = len(ref_qpos_qvel) % nb_skip
      # if frames_to_interpolate > 0:
      #   logging.warning(f'load_ref_data() Interpolating {frames_to_interpolate} frames at the end of the reference data, from {len(ref_qpos_qvel)}frames to {len(ref_qpos_qvel) + frames_to_interpolate}frames')

      #   # Get the last few frames to interpolate from
      #   last_frame = ref_qpos_qvel.iloc[-1]
      #   first_frame = ref_qpos_qvel.iloc[0]  # For loop continuity

      #   # Create interpolated frames between last and first frame
      #   interpolated_frames = []
      #   for i in range(1, frames_to_interpolate + 1):
      #     alpha = i / (frames_to_interpolate + 1)  # Interpolation weight
      #     interpolated_frame = {}
      #     # Interpolate missing frames at the end
      #     for col_idx, col in enumerate(ref_qpos_qvel.columns):
      #       # Copy freejoint quaternion values instead of interpolating
      #       if 0 == col_idx:  # index
      #         interpolated_frame[col] = last_frame[col] + i
      #       elif 1 == col_idx:  # time
      #         interpolated_frame[col] = last_frame[col] + i * time_between_frames
      #       elif 2 == col_idx:  # phase
      #         interpolated_frame[col] = (len(ref_qpos_qvel) + i) / (len(ref_qpos_qvel) + frames_to_interpolate)
      #       elif 3 <= col_idx <= 5:  # freejoint xyz
      #         interpolated_frame[col] = last_frame[col] + (last_frame[col] - ref_qpos_qvel.iloc[-2][col]) * i
      #       elif 6 <= col_idx <= 10:  # freejoint quaternion
      #         interpolated_frame[col] = last_frame[col]
      #       else:
      #         # Linear interpolation for non-quaternion values
      #         interpolated_frame[col] = (1 - alpha) * last_frame[col] + alpha * first_frame[col]

      #     interpolated_frames.append(interpolated_frame)
      #   interpolated_frames = pd.DataFrame(interpolated_frames)
      #   ref_qpos_qvel = pd.concat([ref_qpos_qvel, pd.DataFrame(interpolated_frames)], ignore_index=True)
      ref_qpos_qvel = ref_qpos_qvel[ref_qpos_qvel.index % nb_skip == 0]  # Start skip from first frame

      nb_ref_frames += len(ref_qpos_qvel)
      nb_ref_files += 1
      logging.info(f'load_ref_data() {nb_ref_files}/{len(motion_files)} Loading {len(ref_qpos_qvel)} keyframes from {motion_file}')

      # split prefix of pos_ vel_ columns, starting from the 4th column
      if 'pos_K_' in ref_qpos_qvel.columns[3]: # parse with the 'K_' bone name
        prefix_ = 'K_'
      elif 'pos_P_' in ref_qpos_qvel.columns[3]:
        prefix_ = 'P_'
      else:
        prefix_ = ''

      ref_qpos = ref_qpos_qvel[
          ref_qpos_qvel.columns[
              [s.startswith('pos_' + prefix_) for s in ref_qpos_qvel.columns]  # pos_K_ or pos_P_
          ]
      ]
      ref_qpos.columns = [s[4 + len(prefix_):] for s in ref_qpos.columns]  # pos_K_ or pos_P_
      ref_qvel = ref_qpos_qvel[
          ref_qpos_qvel.columns[
              [s.startswith('vel_' + prefix_) for s in ref_qpos_qvel.columns]  # pos_K_ or pos_P_
          ]
      ]
      ref_qvel.columns = [s[4 + len(prefix_):] for s in ref_qvel.columns]  # pos_K_ or pos_P_

      # TODO: drop columns if `_dim`
      # Drop 'ltoesrx', 'rtoesrx' from reference to match our mj_model
      # ref_qpos = ref_qpos.drop(columns=[
      #     'ltoesrx', 'rtoesrx',
      #     'lowerbackr_w', 'lowerbackr_x', 'lowerbackr_y', 'lowerbackr_z',
      #     'upperbackry', 'upperbackrz',
      #     'thoraxr_w', 'thoraxr_x', 'thoraxr_y', 'thoraxr_z',
      #     'lowerneckr_w', 'lowerneckr_x', 'lowerneckr_y', 'lowerneckr_z',
      #     'upperneckr_w', 'upperneckr_x', 'upperneckr_y', 'upperneckr_z',
      #     'headr_w', 'headr_x', 'headr_y', 'headr_z',
      #   ])
      # ref_qvel = ref_qvel.drop(columns=[
      #     'ltoesrx', 'rtoesrx',
      #     'lowerbackr_x', 'lowerbackr_y', 'lowerbackr_z',
      #     'upperbackry', 'upperbackrz',
      #     'thoraxr_x', 'thoraxr_y', 'thoraxr_z',
      #     'lowerneckr_x', 'lowerneckr_y', 'lowerneckr_z',
      #     'upperneckr_x', 'upperneckr_y', 'upperneckr_z',
      #     'headr_x', 'headr_y', 'headr_z',
      #   ])

      # qpos
      # quaternions_columns = ref_qpos_qvel.columns[['_r' in s for s in ref_qpos_qvel.columns]]
      ref_qpos_joints, ref_qpos_idx, ref_qpos_sizes = np.unique([  # drop '_xyz', '_rwxyz',
          c.split('_')[0] for c in list(ref_qpos.columns)], return_index=True, return_counts=True
      )
      ref_qpos_joints = ref_qpos_joints[np.argsort(ref_qpos_idx)]  # unsort to original order
      ref_qpos_sizes = ref_qpos_sizes[np.argsort(ref_qpos_idx)]  # unsort to original order
      ref_nb_joints = len(ref_qpos_joints)  # 26

      # qvel
      ref_qvel_joints, ref_qvel_idx, ref_qvel_sizes = np.unique([  # drop '_xyz', '_rwxyz'
          c.split('_')[0] for c in list(ref_qvel.columns)], return_index=True, return_counts=True
      )
      ref_qvel_joints = ref_qvel_joints[np.argsort(ref_qvel_idx)]  # unsort to original order
      ref_qvel_sizes = ref_qvel_sizes[np.argsort(ref_qvel_idx)]  # unsort to original order

      for p, v in zip(ref_qpos_joints, ref_qvel_joints):
        assert p == v, 'ref_qpos_joints: %s != ref_qvel_joints: %s' % (p, v)

      if self._config.convert_ball_joints_to_hinge:
        # Convert ball joints quaternions to Euler angles
        ref_qpos_euler = list()
        i = 0
        while i < len(ref_qpos.columns):
          if 'freejoint' in ref_qpos.columns[i]:  # Keep freejoint as is
            for j in range(7):  # Append all 7 freejoint columns (x, y, z, qw, qx, qy, qz)
              ref_qpos_euler.append(ref_qpos[ref_qpos.columns[j]])
            i += 7  # add the 7 columns of the freejoint

          # Find ball joints quaternions
          elif ref_qpos.columns[i].endswith('_w') and \
            ref_qpos.columns[i+1].endswith('_x') and \
            ref_qpos.columns[i+2].endswith('_y') and \
            ref_qpos.columns[i+3].endswith('_z'):
              quat_cols = ref_qpos.columns[i:i+4]
              euler_xyz = jax.vmap(math.quat_to_euler, in_axes=0)(ref_qpos[quat_cols].to_numpy())
              # Get the base joint name (e.g., 'lfemurr' from 'lfemurr_w')
              base_joint_name = '_'.join(ref_qpos.columns[i].split('_')[:-1])

              # Find corresponding hinge joints in mj_model to get their order
              hinge_joint_names = []
              for suffix in ['_x', '_y', '_z']:
                joint_name = base_joint_name + suffix
                try:
                  joint_id = mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
                  hinge_joint_names.append((suffix, joint_id))
                except:
                  pass

              # Sort by joint_id to match mjcf order
              hinge_joint_names.sort(key=lambda x: x[1])

              # Map suffix to euler index: _x->0, _y->1, _z->2
              suffix_to_idx = {'_x': 0, '_y': 1, '_z': 2}

              # Append euler angles in the order matching mjcf joint order
              for suffix, joint_name in hinge_joint_names:
                euler_idx = suffix_to_idx[suffix]
                ref_qpos_euler.append(euler_xyz[:, euler_idx])
              i += 4  # add the 4 columns of the quaternion
          else:  # Keep other joints as is
            ref_qpos_euler.append(ref_qpos[ref_qpos.columns[i]])
            i += 1  # add the 1 column of the other joint
        ref_qpos = np.vstack(np.array(ref_qpos_euler)).T

      else:
        ref_qpos = ref_qpos.to_numpy()
      ref_qvel = ref_qvel.to_numpy()

      # TODO: Validate and sort qpos joints names from env.mj_model
      joints = [mujoco.mj_id2name(self._mj_model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(self._mj_model.njnt)]
      joints, joints_idx = np.unique([joint.split('_')[0] for joint in joints], return_index=True)
      joints = joints[np.argsort(joints_idx)]  # unsort to original order

      assert self._mj_model.nq == ref_qpos.shape[1], 'Number of qpos in ' \
        'ref_qpos:%d != model.nq:%d.\nref :%s\nqpos:%s' % (
          ref_qpos.shape[1], self._mj_model.nq, ref_qpos_joints, joints)

      assert np.array_equal(joints, ref_qpos_joints), \
        'ref_qpos != qpos\nref_qpos:%s, qpos:%s' % (ref_qpos_joints, joints)
      for j, p in zip(joints, ref_qpos_joints):  # TODO: fix joint name comparison with xyz
        assert j == p, 'qpos joint name: %s != ref_qpos joint name: %s' % (j, p)

      logging.debug('Keyframe nb joints: %d' % ref_nb_joints)
      logging.debug('Keyframe len qpos: %d' % sum(ref_qpos_sizes))

      # World-bound clips (clips bound to world props in the MJCF) keep their world xy and
      # heading: skip the recentring and the 180 deg flip below.
      keep_world_frame = self._config.get('absolute_root_xy', False)

      # Subtract root origin position on xy axis
      if not keep_world_frame:
        ref_qpos[:, :2] -= ref_qpos[0, :2]

      # Subtract root origin quaternion rotation
      # ref_qpos[:, 3:7] = jax.vmap(lambda q: math.quat_mul(math.quat_inv(ref_qpos[0, 3:7]), q))(ref_qpos[:, 3:7])

      # Zero out z-axis rotation while keeping x and y axis rotations
      # def remove_z_rotation(quat):
      #   rot_mat = quat_to_mat(quat)
      #   yaw = jp.arctan2(rot_mat[1, 0], rot_mat[0, 0])  # yaw angle (rotation around z-axis)
      #   # Create quaternion for inverse z-axis rotation to cancel it out
      #   z_axis = jp.array([0., 0., 1.])
      #   inverse_yaw_quat = axis_angle_to_quat(z_axis, -yaw)
      #   # Apply inverse z-rotation to remove yaw component
      #   new_quat = math.quat_mul(inverse_yaw_quat, quat)
      #   return new_quat
      # # Apply z-axis rotation removal to all frames
      # ref_qpos[:, 3:7] = jax.vmap(remove_z_rotation)(ref_qpos[:, 3:7])

      # Analyze root motion to determine translation axis
      root_positions = ref_qpos[:10, :3]  # First 10 frames, xyz positions
      root_quats = ref_qpos[:10, 3:7]  # First 10 frames, quaternions (w, x, y, z)
      position_deltas = jp.diff(root_positions, axis=0)
      avg_delta = jp.mean(jp.abs(position_deltas), axis=0)
      primary_axis = jp.argmax(avg_delta)  # primary translation axis
      total_translation = root_positions[-1] - root_positions[0]
      if total_translation[primary_axis] < 0.05 and not keep_world_frame:
        logging.info(f'load_ref_data() Flipping around Z-axis as translation {["X", "Y", "Z"][primary_axis]} {total_translation[primary_axis]} < 0')
        # Flip X and Y positions (Z-axis rotation flips these in the plane)
        ref_qpos[:, 0] = -ref_qpos[:, 0]
        ref_qpos[:, 1] = -ref_qpos[:, 1]
        ref_qvel[:, 0] = -ref_qvel[:, 0]
        ref_qvel[:, 1] = -ref_qvel[:, 1]
        # 180 degree rotation around Z-axis: quat = [cos(90°), 0, 0, sin(90°)] = [0, 0, 0, 1]
        quat_z_180 = jp.array([0.0, 0.0, 0.0, 1.0])
        ref_qpos[:, 3:7] = jax.vmap(lambda q: math.quat_mul(quat_z_180, q))(ref_qpos[:, 3:7])
        # Angular velocities need to be rotated, not treated as quaternions
        # For 180° rotation around Z-axis, flip X and Y angular velocities
        ref_qvel[:, 3] = -ref_qvel[:, 3]  # Flip angular velocity around X-axis
        ref_qvel[:, 4] = -ref_qvel[:, 4]  # Flip angular velocity around Y-axis
        # Z-axis angular velocity (ref_qvel[:, 5]) remains unchanged

      ref_qpos_qvel = jp.concatenate((ref_qpos, ref_qvel), axis=-1)

      if ref_data is None:
        motion_boundaries.append(0)
        ref_data = ref_qpos_qvel
      else:
        motion_boundaries.append(len(ref_data))
        ref_data = jp.concatenate((ref_data, ref_qpos_qvel), axis=0)

    # Store boundaries so AMP dataset can exclude cross-motion transitions
    self.ref_motion_boundaries = motion_boundaries
    logging.info(f'Reference motion data loaded in {time.time() - _start_time:.2f}s: {len(ref_data)} frames from {len(motion_files)} motion files.')
    if len(motion_boundaries) > 1:
      logging.info(f'Motion boundaries at frame indices: {motion_boundaries}')
    return ref_data

  # Sensor readings.

  def get_gravity(self, data: mjx.Data) -> jax.Array:
    """Return the gravity vector in the world frame."""
    return mjx_env.get_sensor_data(
        self.mj_model, data, f"{consts.GRAVITY_SENSOR}"
    )

  def get_global_linvel(self, data: mjx.Data) -> jax.Array:
    """Return the linear velocity of the robot in the world frame."""
    return mjx_env.get_sensor_data(
        self.mj_model, data, f"{consts.GLOBAL_LINVEL_SENSOR}"
    )

  def get_global_angvel(self, data: mjx.Data) -> jax.Array:
    """Return the angular velocity of the robot in the world frame."""
    return mjx_env.get_sensor_data(
        self.mj_model, data, f"{consts.GLOBAL_ANGVEL_SENSOR}"
    )

  def get_local_linvel(self, data: mjx.Data) -> jax.Array:
    """Return the linear velocity of the robot in the local frame.

    Uses the velocimeter sensor if available, otherwise computes from
    global velocity rotated into the root body's local frame.
    """
    try:
      return mjx_env.get_sensor_data(
          self.mj_model, data, f"{consts.LOCAL_LINVEL_SENSOR}"
      )
    except KeyError:
      global_vel = data.qvel[:3]
      root_quat = data.qpos[3:7]
      return rotate(global_vel, quat_inv(root_quat))

  def get_accelerometer(self, data: mjx.Data) -> jax.Array:
    """Return the accelerometer readings in the local frame."""
    return mjx_env.get_sensor_data(
        self.mj_model, data, f"{consts.ACCELEROMETER_SENSOR}"
    )

  def get_gyro(self, data: mjx.Data) -> jax.Array:
    """Return the gyroscope readings in the local frame."""
    return mjx_env.get_sensor_data(self.mj_model, data, f"{consts.GYRO_SENSOR}")

  def get_feet_ground_contacts(self, data: mjx.Data) -> jax.Array:
    """Return an array indicating whether each foot is in contact with the ground."""
    left_feet_contact = jp.array([
        data.sensordata[
            self._mj_model.sensor_adr[self._mj_model.sensor_adr[sensorid]]
        ]
        > 0
        for sensorid in self._left_feet_floor_found_sensor
    ])
    right_feet_contact = jp.array([
        data.sensordata[
            self._mj_model.sensor_adr[self._mj_model.sensor_adr[sensorid]]
        ]
        > 0
        for sensorid in self._right_feet_floor_found_sensor
    ])
    return jp.hstack([jp.any(left_feet_contact), jp.any(right_feet_contact)])

  # Accessors.

  @property
  def xml_path(self) -> str:
    return self._xml_path

  @property
  def action_size(self) -> int:
    return self._mjx_model.nu

  @property
  def mj_model(self) -> mujoco.MjModel:
    return self._mj_model

  @property
  def mjx_model(self) -> mjx.Model:
    return self._mjx_model
