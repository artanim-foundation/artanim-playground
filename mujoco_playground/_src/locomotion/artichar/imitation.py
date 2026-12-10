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
"""Imitation task for Artichar with DeepMimic."""

from jax._src.basearray import Array
from absl import logging
from etils.epath import Path
from typing import Any, Dict, Optional, Union

import jax
import jax.numpy as jp
from ml_collections import config_dict
import mujoco
from mujoco import mjx
from mujoco.mjx._src import math
import numpy as np
from mujoco_playground._src import gait
from mujoco_playground._src import mjx_env
from mujoco_playground._src.locomotion.artichar import base
from mujoco_playground._src.locomotion.artichar import constants as consts
# from omegaconf import DictConfig


def default_config() -> config_dict.ConfigDict:
  return config_dict.create(
      ctrl_dt=0.032,  # 0.032, 0.024. G1, H1Gait: 0.02, DeepMimic: 30Hz, HumEnv: 450/15=30Hz
      sim_dt=0.008,  # 0.008. G1: 0.002, H1Gait: 0.004, DeepMimic: 120Hz, HumEnv: 450Hz
      iterations=5,  # Artichar: 5, G1: 3
      ls_iterations=8,  # Artichar: 8, G1: 5
      disable_nativeccd=False,  # True: Warp native-CCD box-box lets feet sink into box props, base.py
      integrator="mjINT_IMPLICITFAST",  # Artichar: "mjINT_IMPLICITFAST", G1: "mjINT_EULER"
      episode_length=1000,
      action_repeat=1,
      action_scale=1.0,  # 1.2  G1: 0.5, H1Gait: 0.6
      residual_ctrl=False,  # G1: False, must reduce action scale with residual_control
      reset_noise_scale=1.0,  # scales the reset joint-angle (+-0.1 rad) and root-velocity (+-0.2) noise
      feet_contact_termination=True,  # foot-foot / foot-shin contacts end the episode
      # Clips bound to world props (fbx2mj --world-frame CSV):
      absolute_root_xy=False,  # True: reset at the reference root xy (not the keyframe xy); COM reward on absolute xy
      loop_reference=True,  # False: non-cyclic clip, episode ends at the last reference frame (no wrap)
      obs_history_len=3,  # G1: 1, H1Gait: 3
      action_history_len=3,  # PushCube: 5
      # restricted_joint_range=False,
      soft_joint_pos_limit_factor=0.95,  # 0.98 fine. G1: 0.95

      # mjcf_file="mujoco_playground/_src/locomotion/artichar/xmls/20251015_WalkManuelPupet_feetonly_hinge.xml",
      # ref_data="mujoco_playground/_src/locomotion/artichar/datasets/csv/20250416_WalkManuel.csv",  # done
      # ref_data="mujoco_playground/_src/locomotion/artichar/datasets/csv/20250422_WalkClovis.csv",
      # ref_data="mujoco_playground/_src/locomotion/artichar/datasets/csv/20250422_WalkClovisSlow.csv",
      # ref_data="mujoco_playground/_src/locomotion/artichar/datasets/csv/20250422_WalkCorinne.csv",

      # mjcf_file="mujoco_playground/_src/locomotion/artichar/xmls/20251015_T-Pose_MM_ragdoll_330_hinge.xml",
      # ref_data="mujoco_playground/_src/locomotion/artichar/datasets/csv/20251001_WalkCycleNeutral_MM.csv",

      # mjcf_file="mujoco_playground/_src/locomotion/artichar/xmls/20251015_T-Pose_LL_ragdoll_330_hinge.xml",
      # ref_data="mujoco_playground/_src/locomotion/artichar/datasets/csv/20251001_WalkCycleNeutral_LL.csv",

      convert_ball_joints_to_hinge=True,

      # FBX Artanim MM (active — patched by sweep script):
      mjcf_file="mujoco_playground/_src/locomotion/artichar/datasets/fbx/artanim/MM/20251001_WalkCycleNeutral_MM_mink.xml",
      ref_data="mujoco_playground/_src/locomotion/artichar/datasets/fbx/artanim/MM/20251001_WalkCycleNeutral_MM_mink.csv",
      # mjcf_file="mujoco_playground/_src/locomotion/artichar/datasets/fbx/artanim/MM/20251001_WalkCycleNeutral_MM_mink.xml",  # done
      # ref_data="mujoco_playground/_src/locomotion/artichar/datasets/fbx/artanim/MM/20251001_WalkCycleNeutral_MM_mink.csv",
      # mjcf_file="mujoco_playground/_src/locomotion/artichar/datasets/fbx/artanim/MM/20251001_WalkCycleNeutral_MM_mink.xml",# done
      # ref_data="mujoco_playground/_src/locomotion/artichar/datasets/fbx/artanim/MM/20251001_WalkCycleNeutral_MM_mink.csv",
      # mjcf_file="mujoco_playground/_src/locomotion/artichar/datasets/fbx/artanim/MM/20251001_WalkCycleNeutral_MM_mink.xml",  # done
      # ref_data="mujoco_playground/_src/locomotion/artichar/datasets/fbx/artanim/MM/20251001_WalkCycleNeutral_MM_mink.csv",
      # mjcf_file="mujoco_playground/_src/locomotion/artichar/datasets/fbx/artanim/MM/20251001_WalkCycleNeutral_MM_mink.xml",  # done
      # ref_data="mujoco_playground/_src/locomotion/artichar/datasets/fbx/artanim/MM/20251001_WalkCycleNeutral_MM_mink.csv",
      # mjcf_file="mujoco_playground/_src/locomotion/artichar/datasets/fbx/artanim/MM/20251001_WalkCycleNeutral_MM_mink.xml",  # done
      # ref_data="mujoco_playground/_src/locomotion/artichar/datasets/fbx/artanim/MM/20251001_WalkCycleNeutral_MM_mink.csv",
      # mjcf_file="mujoco_playground/_src/locomotion/artichar/datasets/fbx/artanim/MM/20251001_WalkCycleNeutral_MM_mink.xml",  # done
      # ref_data="mujoco_playground/_src/locomotion/artichar/datasets/fbx/artanim/MM/20251001_WalkCycleNeutral_MM_mink.csv",
      # mjcf_file="mujoco_playground/_src/locomotion/artichar/datasets/fbx/artanim/MM/20251001_WalkCycleNeutral_MM_mink.xml",  # done
      # ref_data="mujoco_playground/_src/locomotion/artichar/datasets/fbx/artanim/MM/20251001_WalkCycleNeutral_MM_mink.csv",

      # FBX Artanim LL:
      # mjcf_file="mujoco_playground/_src/locomotion/artichar/datasets/fbx/artanim/LL/20251001_WalkCycleNeutral_LL_mink.xml",
      # ref_data="mujoco_playground/_src/locomotion/artichar/datasets/fbx/artanim/LL/20251001_WalkCycleNeutral_LL_mink.csv",
      # mjcf_file="mujoco_playground/_src/locomotion/artichar/datasets/fbx/artanim/LL/20251002_WalkCycleAngry_LL_mink.xml",  # done
      # ref_data="mujoco_playground/_src/locomotion/artichar/datasets/fbx/artanim/LL/20251002_WalkCycleAngry_LL_mink.csv",
      # mjcf_file="mujoco_playground/_src/locomotion/artichar/datasets/fbx/artanim/LL/20251002_WalkCycleDrag_LL_mink.xml",  # done
      # ref_data="mujoco_playground/_src/locomotion/artichar/datasets/fbx/artanim/LL/20251002_WalkCycleDrag_LL_mink.csv",
      # mjcf_file="mujoco_playground/_src/locomotion/artichar/datasets/fbx/artanim/LL/20251002_WalkCycleFashion_LL_mink.xml",  # done
      # ref_data="mujoco_playground/_src/locomotion/artichar/datasets/fbx/artanim/LL/20251002_WalkCycleFashion_LL_mink.csv",
      # mjcf_file="mujoco_playground/_src/locomotion/artichar/datasets/fbx/artanim/LL/20251002_WalkCycleHappy_LL_mink.xml",  # done
      # ref_data="mujoco_playground/_src/locomotion/artichar/datasets/fbx/artanim/LL/20251002_WalkCycleHappy_LL_mink.csv",
      # mjcf_file="mujoco_playground/_src/locomotion/artichar/datasets/fbx/artanim/LL/20251002_WalkCycleRelaxed_LL_mink.xml",  # done
      # ref_data="mujoco_playground/_src/locomotion/artichar/datasets/fbx/artanim/LL/20251002_WalkCycleRelaxed_LL_mink.csv",
      # mjcf_file="mujoco_playground/_src/locomotion/artichar/datasets/fbx/artanim/LL/20251008_WalkCycleSad_LL_mink.xml",  # done
      # ref_data="mujoco_playground/_src/locomotion/artichar/datasets/fbx/artanim/LL/20251008_WalkCycleSad_LL_mink.csv",
      # mjcf_file="mujoco_playground/_src/locomotion/artichar/datasets/fbx/artanim/LL/20251008_WalkCycleWounded_LL_mink.xml",  # done
      # ref_data="mujoco_playground/_src/locomotion/artichar/datasets/fbx/artanim/LL/20251008_WalkCycleWounded_LL_mink.csv",

      noise_config=config_dict.create(
          level=0.1,  # Set to 0.0 to disable noise.
          scales=config_dict.create(
              joint_pos=0.1,  # in m and rad ~0.57deg. G1: 0.03, H1Gait: 0.01, SpotGait: 0.05
              joint_vel=0.1,  # rad/s ~0.57deg/s. G1, H1Gait: 1.5
              gravity=0.1,  # G1, H1Gait: 0.05, SpotGait: 0.03
              linvel=0.1,  # in m/s. G1: 0.1
              gyro=0.1,  # in rad/s ~5.7deg/s. G1, H1Gait: 0.2, SpotGait: 0.1
          ),
      ),
      # AMOR: multi-objective reward decomposition with Dirichlet weight sampling
      # (Alegre et al., Disney/ETH, SIGGRAPH 2025)
      amor=config_dict.create(
          enable=False,
          num_objectives=7,       # upper, lower, feet, endeffectors, root, velocity, smoothness
          dirichlet_alpha=1.0,    # Dirichlet distribution concentration (1.0 = uniform)
      ),
      reward_config=config_dict.create(
          # "deepmimic" = exp(-k*MSE) [default], "raw_l2" = -c*L2 (VMP/AMOR style)
          formulation="deepmimic",
          scales=config_dict.create(
              # Tracking related rewards.
              # tracking_lin_vel=1.0,
              # tracking_ang_vel=0.75,
              # Base related rewards.
              lin_vel_z=0.0,  # G1: 0.0, SpotGait: -0.5
              ang_vel_xy=-0.01,  # Apollo, G1: -0.15, H1Gait & SpotGait: -0.5  # TODO: fix ang_vel_xy with WalkInStyle v3 Relaxed
              orientation=-0.5,  # Apollo, H1: -1.0, G1: -2.0
              # base_height=0.0,  # G1: 0.0
              # Energy related rewards.
              torques=0.0,  # Berkley: -2.5e-5, H1: 0.0, G1: 0.0
              action_rate=-0.002,  # -0.01. G1: 0.0, H1Gait: -0.01
              smoothness_jerk=0.0,  # VMP: -0.01. Jerk = a - 2*a' + a''
              energy=0.0,  # Berkley: 0.0, H1: 0.0, G1: 0.0
              dof_acc=-5e-6,  # -5e-6 fine, 5e-5 too high, G1: 0.0
              # Feet related rewards.
              feet_clearance=0.0,  # G1: 0.0, H1: -0.5, Spot Go1: -2.0
              feet_air_time=0.0,  # 0.5  0.2 fine, Berkley, G1, T1: 2.0, Spot Go1: 0.1, Barkour: 0.2
              feet_slip=-0.25,  # G1: -0.25, H1: -0.1
              feet_height=0.0,  # G1: 0.0
              # feet_phase=2.0,  # G1: 1.0, H1Gait: 2.0
              # Other rewards.
              alive=0.1,  # G1: 0.0
              # stand_still=-1.0,
              termination=-100.0,
              collision=-0.1,  # Apollo T1: -1.0, G1: -0.1  # TODO: add collision sensor between hands and thighs
              contact_force=-0.0005,  # G1: -0.01
              # Pose related rewards.
              joint_deviation_knee=0.0,  # -0.05  G1: -0.1
              joint_deviation_hip=0.0,  # -0.05  -0.1 fine, G1: -0.25
              dof_pos_limits=0.0,  # G1: -1.0
              pose=0.0,  # G1: -0.1, H1Gait: -0.5
              # DeepMimic imitation.
              imitation_pos=5.0,  # Modular-agents: 0.65, DeepMimic: 0.5
              imitation_vel=1.0,  # Modular-agents: 0.1, DeepMimic: 0.1
              imitation_com=1.0,  # Modular-agents: 0.1, DeepMimic: 0.15
              imitation_com_vel=1.0,  # Modular-agents: 0.1, DeepMimic: 0.1
              imitation_endeffector=1.5,  # Modular-agents: 0.15, DeepMimic: 1.5
          ),
          # tracking_sigma=0.25,
          max_foot_height=0.15,  # TODO: get max_foot_height from ref_data
          # base_height_target=0.5,  Use init_q[2]
          max_contact_force=500.0,
      ),
      # Transfer robustness: action noise σ applied during training only
      action_noise_std=0.0,  # 0.0 = disabled, 0.03 recommended for transfer robustness
      # Transfer robustness: substep jitter simulates Unity FixedUpdate timing
      substep_jitter=0,  # 0 = disabled, 1 = ±1 substep per control step
      push_config=config_dict.create(
          enable=True,
          interval_range=[1.0, 10.0],  # G1: [5.0, 10.0], mjlab velocity: [1.0, 3.0]
          magnitude_range=[-0.2, 0.2],  # G1: [0.1, 2.0], mjlab velocity: [-0.5, 0.5]
      ),
      # command_config=config_dict.create(  in Joystick
      #     # Uniform distribution for command amplitude.
      #     a=[1.0, 0.8, 1.0],
      #     # Probability of not zeroing out new command.
      #     b=[0.9, 0.25, 0.5],
      # ),
      # lin_vel_x=[-1.0, 1.0],  # in Joystick
      # lin_vel_y=[-0.5, 0.5],  # in Joystick
      # ang_vel_yaw=[-1.0, 1.0],  # in Joystick
      impl="warp",  # G1: "jax", mjlab: "warp"
      naconmax=8 * 8192,  # Artichar FBX without spine nor hands
      # naconmax=16 * 8192,  # Artichar full FBX
      # njmax=20 * 2 + 100 * 4  # Artichar dim: 20, G1: 29 * 2 + 100 * 4
      # njmax=(50-7) * 2 + 100 * 4  # Artichar full: 50
      # njmax=34 * 2 + 100 * 4  # Artichar FBX: 34
      njmax=(47-7) * 2 + 100 * 4  # Artichar FBX: 46
  )


MIN_EPISODE_FRAMES = 10  # non-cyclic clips: reset at least this many frames before the end

# Contact sensors the env reads: name -> (geom1 name suffix, geom2 name suffix or
# "world"). Same pairs as fbx2mj_mink.py writes. "world" = every geom of the world
# body, i.e. floor AND static props, where the MJCF had geom2="floor".
CONTACT_SENSORS = {
    'right_foot_left_foot_found': ('RightFoot', 'LeftFoot'),
    'left_foot_right_shin_found': ('LeftFoot', 'RightUpLeg'),
    'right_foot_left_shin_found': ('RightFoot', 'LeftUpLeg'),
    'left_hand_left_thigh_found': ('LeftHand', 'LeftLeg'),
    'right_hand_right_thigh_found': ('RightHand', 'RightLeg'),
    'lfoot_floor_found': ('LeftFoot', 'world'),
    'rfoot_floor_found': ('RightFoot', 'world'),
    'lhand_floor_found': ('LeftHand', 'world'),
    'rhand_floor_found': ('RightHand', 'world'),
}


def _add_missing_contact_sensors(scene_root, mjcf_file: str) -> None:
  """Add CONTACT_SENSORS missing from `mjcf_file` to the scene wrapper `scene_root`.

  MJCF exported by the MuJoCo Unity plugin has no <contact> sensors (no plugin
  component for them). Geoms are found by name suffix ("MM.LeftFoot" for "LeftFoot"),
  so any FBX-derived rig works. Models that already define the sensors are untouched.
  """
  import xml.etree.ElementTree as ET
  model = ET.parse(mjcf_file).getroot()
  existing = {e.get('name') for s in model.iter('sensor') for e in s}
  missing = [n for n in CONTACT_SENSORS if n not in existing]
  if not missing:
    return
  geoms = [g.get('name') for g in model.iter('geom') if g.get('name')]

  def find_geom(suffix):
    matches = [g for g in geoms if g.split('.')[-1].split(':')[-1] == suffix]
    if len(matches) != 1:
      raise ValueError(f"Contact sensor geom '*{suffix}' not found uniquely in {mjcf_file}: {matches}")
    return matches[0]

  sensor = ET.SubElement(scene_root, 'sensor')
  for name in missing:
    g1, g2 = CONTACT_SENSORS[name]
    attrs = {'name': name, 'geom1': find_geom(g1), 'reduce': 'mindist', 'num': '1', 'data': 'found'}
    if g2 == 'world':
      attrs['body2'] = 'world'
    else:
      attrs['geom2'] = find_geom(g2)
    ET.SubElement(sensor, 'contact', attrs)
  logging.warning(f"Added {len(missing)} contact sensors missing from {mjcf_file} (e.g. Unity export): {missing}")


def _add_missing_render_elements(scene_root, mjcf_file: str) -> None:
  """Add the cameras and lights create_mj_video() needs when `mjcf_file` has none.

  MJCF exported by the MuJoCo Unity plugin has no <camera> nor <light> (Unity cameras
  and lights are not MuJoCo components). Same cameras/lights as fbx2mj_mink.py writes,
  targeting the root body (the one with the freejoint).
  """
  import xml.etree.ElementTree as ET
  model = ET.parse(mjcf_file).getroot()
  cameras = {c.get('name') for c in model.iter('camera')}
  if {'global', 'front', 'side'} <= cameras:
    return
  root_body = next(b.get('name') for b in model.iter('body') if b.find('freejoint') is not None)

  worldbody = scene_root.find('worldbody')
  if worldbody is None:
    worldbody = ET.SubElement(scene_root, 'worldbody')
  if not any(True for _ in model.iter('light')):
    ET.SubElement(worldbody, 'light', {'name': 'headlight', 'mode': 'trackcom', 'target': root_body, 'diffuse': '.3 .3 .3', 'specular': '0.3 0.3 0.3', 'pos': '0 0 6', 'directional': 'true', 'castshadow': 'false'})
    ET.SubElement(worldbody, 'light', {'name': 'spotlight', 'mode': 'trackcom', 'diffuse': '.5 .5 .5', 'specular': '0.3 0.3 0.3', 'pos': '6 6 4', 'dir': '-1 -1 -0.4', 'cutoff': '30'})
    ET.SubElement(worldbody, 'light', {'name': 'backlight', 'mode': 'trackcom', 'diffuse': '.3 .3 .3', 'specular': '0.3 0.3 0.3', 'pos': '0 -6 1', 'dir': '0 1 0', 'directional': 'true', 'castshadow': 'false'})
  for name, attrs in {
      'global': {'pos': '2.5 4 1.4', 'xyaxes': '-0.35 0.8 0 -0.5 0 2', 'fovy': '70'},
      'front': {'pos': '0 3 2.2', 'xyaxes': '-1 0 0 0 -1 2'},  # create_mj_video tracks the root xy
      'side': {'pos': '3 0 2.2', 'xyaxes': '0 1 0 -1 0 2'},
      'track': {'mode': 'trackcom', 'target': root_body, 'pos': '2 0.7 1', 'xyaxes': '-0.2 0.8 0 -0.5 0 2', 'fovy': '75'},
  }.items():
    if name not in cameras:
      ET.SubElement(worldbody, 'camera', {'name': name, **attrs})
  logging.warning(f"Added cameras/lights missing from {mjcf_file} (e.g. Unity export)")


def _apose_keyframe(mj_model: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray]:
  """(qpos, ctrl) of the "A-pose" keyframe, rebuilt when the model has none.

  MJCF exported by the MuJoCo Unity plugin has no <keyframe>. The rebuild follows
  fbx2mj_mink.py: qpos0 (T-pose) with the upper-arm z joints at +-1.3 rad, and
  ctrl = joint angles (one position actuator per hinge).
  """
  try:
    key = mj_model.keyframe("A-pose")
    return key.qpos.copy(), key.ctrl.copy()
  except KeyError:
    pass
  qpos = mj_model.qpos0.copy()
  for i in range(mj_model.njnt):
    name = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_JOINT, i).lower()
    if 'z' in name and (('arm' in name and 'fore' not in name) or 'humerus' in name):
      qpos[mj_model.jnt_qposadr[i]] = 1.3 if 'left' in name else -1.3
  ctrl = np.array([qpos[mj_model.jnt_qposadr[mj_model.actuator_trnid[a, 0]]] for a in range(mj_model.nu)])
  logging.warning("No 'A-pose' keyframe in the model (e.g. Unity export): rebuilt from qpos0")
  return qpos, ctrl


class Imitation(base.ArticharEnv):
  """Imitate a reference trajectory with DeepMimic rewards."""

  def __init__(
      self,
      config: config_dict.ConfigDict,
      task: str = "flat_terrain",
      config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None,
  ):
    logging.warning(f"MJCF config.mjcf_file: {config.mjcf_file}")
    # Load and modify XML if needed
    import xml.etree.ElementTree as ET
    xml_path = consts.task_to_xml(task)
    tree = ET.parse(xml_path)
    root = tree.getroot()

    # Find and modify the include element
    include_elem = root.find('include')
    if include_elem is not None:
      include_elem.set('file', config.mjcf_file)
    else:
      raise ValueError(f"<include> element not found in {xml_path}")

    # Unity-exported MJCF (MuJoCo Unity plugin) loses <contact> sensors: the plugin
    # has no contact sensor component. Add the ones the env needs to the scene.
    _add_missing_contact_sensors(root, config.mjcf_file)
    _add_missing_render_elements(root, config.mjcf_file)

    # Save modified XML to temporary file
    import tempfile
    with tempfile.NamedTemporaryFile(mode='w', suffix='.xml', delete=False) as f:
      tree.write(f.name, encoding='unicode', xml_declaration=True)
      xml_path = f.name
    super().__init__(
        xml_path=Path(xml_path).as_posix(),
        config=config,
        config_overrides=config_overrides,
    )
    self._post_init()

  def _post_init(self) -> None:
    # self._init_q = self.mjx_model.qpos0
    # self._init_q = jp.array(self._mj_model.keyframe("knees_bent").qpos)  # TODO: adapt init_q for artichars
    apose_qpos, apose_ctrl = _apose_keyframe(self._mj_model)
    self._init_q = jp.array(apose_qpos)
    # self._default_pose = self._init_q  # G1
    self._default_pose = base.qpos_to_euler(self.mjx_model, self._init_q)
    # self._default_pose = jp.array(self._mj_model.keyframe("A-pose").qpos)

    # self._default_ctrl = jp.array(self.mj_model.keyframe("knees_bent").ctrl)  # used for Apollo
    self._default_ctrl = jp.array(apose_ctrl)
    # self._default_ctrl = base.qpos_to_actuator(self.mjx_model, self._init_q)

    assert self._init_q.shape == (self._mj_model.nq,), f"init_q.shape: {self._init_q.shape} != (mj_model.nq,): {self.mjx_model.nq}"
    assert self._default_pose.shape == (self.mjx_model.nu+7,), f"default_pose.shape: {self._default_pose.shape} != (mj_model.nq,): {self.mjx_model.nu+7}"
    assert self._default_ctrl.shape == (self.mjx_model.nu,), f"default_ctrl.shape: {self._default_ctrl.shape} != (mj_model.nu,): {self.mjx_model.nu}"

    # Note: First joint is freejoint. jnt_range only works for hinge joints
    self._lowers, self._uppers = self.mj_model.jnt_range[1:].T  # Note: jnt_range only works for hinge joints
    c = (self._lowers + self._uppers) / 2
    r = self._uppers - self._lowers
    self._soft_lowers = c - 0.5 * r * self._config.soft_joint_pos_limit_factor
    self._soft_uppers = c + 0.5 * r * self._config.soft_joint_pos_limit_factor

    all_joints = [mujoco.mj_id2name(self._mj_model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(self._mj_model.njnt)]
    hip_indices = []
    hip_joint_names = [
        "femur",  # from Unity MJCF XML
        "upleg",  # from FBX
        "hip",  # G1
    ]
    for joint_name in all_joints:
      for axis in ['_y', '_z', '_roll', '_yaw']:
        if any(name in joint_name.lower() for name in hip_joint_names):
          if axis in joint_name:
            hip_indices.append(
              self._mj_model.joint(joint_name).qposadr  # or self._mj_model.jnt_dofadr[joint.id]?
            )
    self._hip_indices = jp.array(hip_indices)
    assert len(self._hip_indices) > 0, f"hip_indices: {self._hip_indices} == 0"

    knee_indices = []
    knee_joint_names = [
      "tibiarx",  # from Unity MJCF XML
      "leg_x",  # from FBX
      "knee_x",  # G1
    ]
    for joint_name in all_joints:
      if any(name in joint_name.lower() for name in knee_joint_names):
        knee_indices.append(
            self._mj_model.joint(joint_name).qposadr  # or self._mj_model.jnt_dofadr[joint.id]?
        )
    self._knee_indices = jp.array(knee_indices)
    assert len(self._knee_indices) > 0, f"knee_indices: {self._knee_indices} == 0"

    # fmt: off
    # TODO: add weights for hips roll and yaw errors
    # self._weights = jp.array([
    #     0.01, 1.0, 1.0, 0.01, 1.0, 1.0,  # left leg.
    #     0.01, 1.0, 1.0, 0.01, 1.0, 1.0,  # right leg.
    #     1.0, 1.0, 1.0,  # waist.
    #     1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,  # left arm.
    #     1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,  # right arm.
    # ])
    # fmt: on

    # from H1Gait joystick_gait_tracking.py
    # self._hx_idxs = jp.array([
    #     0, 1, 4,  # left leg
    #     5, 6, 9,  # right leg
    #     10,  # torso
    #     11, 12, 13, 14,  # left arm
    #     15, 16, 17, 18,  # right arm
    # ])  # fmt: skip
    # self._weights = jp.array([
    #     5.0, 5.0, 5.0,
    #     5.0, 5.0, 5.0,
    #     2.0,
    #     1.0, 1.0, 1.0, 1.0,
    #     1.0, 1.0, 1.0, 1.0,
    # ])  # fmt: skip
    torso_keywords = ['back', 'spine', 'thorax', 'torso', 'neck', 'head']
    torso_joints_names = []  # Filter bodies that contain any of the keywords
    for joint_name in all_joints:
      if any(name in joint_name.lower() for name in torso_keywords):
        torso_joints_names.append(joint_name)
    self._hx_idxs = jp.array([  # mujoco.mjtObj.mjOBJ_BODY similar to mujoco.mjtObj.mjOBJ_XBODY
          mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_JOINT, i
        ) for i in torso_joints_names ])
    self._hx_default_pose = self._default_pose[self._hx_idxs]
    assert len(self._hx_idxs) > 0, f"hx_idxs: {self._hx_idxs} == 0"
    logging.info(f"torso_joints_names: {torso_joints_names}")

    self._pelvis_imu_site_id = self._mj_model.site(consts.ROOT_SITE).id
    assert self._pelvis_imu_site_id != -1, f"pelvis_imu_site_id: {self._pelvis_imu_site_id} == -1 with name {consts.ROOT_SITE}"
    # torso_body_id = mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_BODY, consts.TORSO_BODY)
    # assert torso_body_id != -1, f"torso_body_id: {torso_body_id} == -1 with name {consts.TORSO_BODY}"
    # assert torso_body_id == consts.TORSO_BODY_ID, f"torso_body_id: {torso_body_id} != {consts.TORSO_BODY_ID} with name {consts.TORSO_BODY}"

    self._feet_site_id = np.array(
        [self._mj_model.site(name).id for name in consts.FEET_SITES]
    )
    self._hands_site_id = np.array(
        [self._mj_model.site(name).id for name in consts.HAND_SITES]
    )
    self._floor_geom_id = self._mj_model.geom("floor").id
    # self._feet_geom_id = np.array(
    #     [self._mj_model.geom(name).id for name in consts.FEET_GEOMS]
    # )

    foot_linvel_sensor_adr = []
    for site in consts.FEET_SITES:
      sensor_id = self._mj_model.sensor(f"{site}_global_linvel").id
      sensor_adr = self._mj_model.sensor_adr[sensor_id]
      sensor_dim = self._mj_model.sensor_dim[sensor_id]
      foot_linvel_sensor_adr.append(
          list(range(sensor_adr, sensor_adr + sensor_dim))
      )
    self._foot_linvel_sensor_adr = jp.array(foot_linvel_sensor_adr)

    self._feet_floor_found_sensor = [
        self._mj_model.sensor(foot_geom + "_floor_found").id
        for foot_geom in consts.FEET_GEOMS
    ]
    self._right_foot_left_foot_found_sensor = self._mj_model.sensor(
        "right_foot_left_foot_found"
    ).id
    self._left_foot_right_shin_found_sensor = self._mj_model.sensor(
        "left_foot_right_shin_found"
    ).id
    self._right_foot_left_shin_found_sensor = self._mj_model.sensor(
        "right_foot_left_shin_found"
    ).id
    self._left_hand_left_thigh_found_sensor = self._mj_model.sensor(
        "left_hand_left_thigh_found"
    ).id
    self._right_hand_right_thigh_found_sensor = self._mj_model.sensor(
        "right_hand_right_thigh_found"
    ).id
    self._lhand_floor_found_sensor = self._mj_model.sensor(
        "lhand_floor_found"
    ).id
    self._rhand_floor_found_sensor = self._mj_model.sensor(
        "rhand_floor_found"
    ).id

    end_effector_keywords = ['root', 'hips', 'foot', 'hand', 'head']  # 'foot', 'hand', 'wrist'
    self.end_effector_bodies_names = []  # Filter bodies that contain any of the keywords
    all_bodies = [mujoco.mj_id2name(self._mj_model, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(self.mjx_model.nbody)]
    for body_name in all_bodies:
      if body_name and any(keyword in body_name.lower() for keyword in end_effector_keywords):
        # Exclude target, thumb, index, middle, ring, pinky
        if not any(keyword in body_name.lower() for keyword in ['target', 'thumb', 'index', 'middle', 'ring', 'pinky']):
          self.end_effector_bodies_names.append(body_name)
    self.end_effector_bodies_index = jp.array([  # mujoco.mjtObj.mjOBJ_BODY similar to mujoco.mjtObj.mjOBJ_XBODY
          mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_XBODY, i
        ) for i in self.end_effector_bodies_names ])
    logging.info('end effector %d bodies: %s %s' % (len(self.end_effector_bodies_index), self.end_effector_bodies_names, str(self.end_effector_bodies_index)))
    # print(f'end_effector_bodies_names: {self.end_effector_bodies_names}')
    # print(f'end_effector_bodies_index: {self.end_effector_bodies_index}')
    # import tt

    # Can decrease jit time and training wall-clock time significantly.
    # https://github.com/google-deepmind/mujoco/blob/main/mjx/training_apg.ipynb
    # TODO: decrease jit time with jax.checkpoint. Does it work with warp?
    # mjx_env_step = functools.partial(mjx_env.step, n_substeps=self.n_substeps)
    # self.mjx_env_step = jax.checkpoint(mjx_env_step,
    #   policy=jax.checkpoint_policies.dots_with_no_batch_dims_saveable)

    # BeyondMimic anchor-relative: scale COM rewards by anchor_weight, body rewards by body_weight
    ar_cfg = self._config.reward_config.get('anchor_relative', None)
    if ar_cfg is not None and ar_cfg.get('enable', False):
      anchor_w = ar_cfg.get('anchor_weight', 0.5)
      body_w = ar_cfg.get('body_weight', 1.0)
      scales = self._config.reward_config.scales
      for key in ('imitation_com', 'imitation_com_vel'):
        if key in scales:
          scales[key] = scales[key] * anchor_w
      for key in ('imitation_pos', 'imitation_vel', 'imitation_endeffector'):
        if key in scales:
          scales[key] = scales[key] * body_w
      logging.info(f"Anchor-relative tracking: anchor_weight={anchor_w}, body_weight={body_w}")

    # AMOR: detect upper/lower/feet body groups from joint names
    amor_cfg = self._config.get('amor', None)
    if amor_cfg is not None and amor_cfg.get('enable', False):
      upper_kw = ['spine', 'neck', 'head', 'shoulder', 'arm', 'forearm', 'hand']
      lower_kw = ['upleg', 'leg']  # excludes 'foot'
      feet_kw = ['foot', 'toe']
      upper_idx, lower_idx, feet_idx = [], [], []
      for i in range(self._mj_model.njnt):
        if self._mj_model.jnt_type[i] == 0:  # freejoint
          continue
        name = mujoco.mj_id2name(self._mj_model, mujoco.mjtObj.mjOBJ_JOINT, i)
        body = name.split('_')[0].lower()  # e.g. "mm.spine" from "MM.Spine_x"
        idx = self._mj_model.jnt_qposadr[i] - 7  # relative to qpos[7:]
        if any(k in body for k in upper_kw):
          upper_idx.append(idx)
        elif any(k in body for k in feet_kw):
          feet_idx.append(idx)
        elif any(k in body for k in lower_kw):
          lower_idx.append(idx)
      self._amor_upper = jp.array(upper_idx)
      self._amor_lower = jp.array(lower_idx)
      self._amor_feet = jp.array(feet_idx)
      logging.info(f"AMOR body groups: upper={len(upper_idx)}, lower={len(lower_idx)}, feet={len(feet_idx)}")

    # Multi-motion: precompute per-motion boundaries as JAX arrays for JIT
    boundaries = getattr(self, 'ref_motion_boundaries', [0])
    self._num_motions = len(boundaries)
    # motion_starts[i] = first frame of motion i
    self._motion_starts = jp.array(boundaries, dtype=jp.int32)
    # motion_ends[i] = last frame (exclusive) of motion i
    ends = list(boundaries[1:]) + [len(self.ref_data)]
    self._motion_ends = jp.array(ends, dtype=jp.int32)
    if self._num_motions > 1:
      logging.info(f"Multi-motion: {self._num_motions} motions, "
                   f"boundaries={boundaries}, lengths={[e-s for s,e in zip(boundaries, ends)]}")

  def _get_motion_id(self, ref_index: jax.Array) -> jax.Array:
    """Compute which motion clip ref_index belongs to using binary search."""
    # searchsorted returns the insertion point; subtract 1 to get the motion index
    return jp.searchsorted(self._motion_starts, ref_index, side='right') - 1

  def reset(self, rng: jax.Array) -> mjx_env.State:
    rng, key = jax.random.split(rng)
    # qpos = self._init_q
    # qvel = jp.zeros(self.mjx_model.nv)
    # ctrl = self._default_pose[7:]

    # Multi-motion: sample a random motion, then a random frame within it
    multi_motion_cfg = self._config.get('multi_motion', None)
    use_multi_motion = (multi_motion_cfg is not None
                        and multi_motion_cfg.get('enable', False)
                        and self._num_motions > 1)
    if use_multi_motion:
      key, motion_key = jax.random.split(key)
      motion_id = jax.random.randint(motion_key, (1,), 0, self._num_motions)[0]
      motion_start = self._motion_starts[motion_id]
      motion_end = self._motion_ends[motion_id]
      ref_index = jax.random.randint(key, (1,), motion_start, motion_end)[0]
    else:
      # Non-cyclic clip: keep a few frames of motion after the start frame.
      last_start = len(self.ref_data) - 1 if self._config.loop_reference else len(self.ref_data) - MIN_EPISODE_FRAMES
      ref_index = jax.random.randint(  # Expert motion reset
        key, (1, ), minval=0, maxval=last_start
      )[0]
      motion_id = self._get_motion_id(ref_index)
    # ref_index = 0
    # qpos = qpos.at[:7].set(self.ref_data[ref_index, :7])  # Set root rotation instead of mj_model qpos0
    qpos = self.ref_data[ref_index, :self.mjx_model.nq]
    if not self._config.absolute_root_xy:
      qpos = qpos.at[:2].set(self._init_q[:2])  # xy default mjcf xml pose  # TODO: fix reset xy with root rotation different than 3rd z-axis
    qpos = qpos.at[2].set(qpos[2] + 0.02)  # add a small offset to the root z
    qvel = self.ref_data[ref_index, self.mjx_model.nq:self.mjx_model.nq+self.mjx_model.nv]
    ctrl = qpos[7:]
    # ctrl = base.qpos_to_euler(self.mjx_model, qpos)[7:]

    # Randomize xy position and yaw, xy=+U(-0.5, 0.5), yaw=U(-pi, pi).
    # rng, key = jax.random.split(rng)
    # dxy = jax.random.uniform(key, (2,), minval=-0.05, maxval=0.05)  # G1: (-0.5, 0.5)
    # qpos = qpos.at[0:2].set(qpos[0:2] + dxy)
    # rng, key = jax.random.split(rng)  # TODO: fix reset with root qpos different than xyz axis
    # # yaw = jax.random.uniform(key, (1,), minval=-3.14/4, maxval=3.14/4)  # G1: (-3.14, 3.14)
    # # quat = math.axis_angle_to_quat(jp.array([0, 0, 1]), yaw)  # G1 on z-axis
    # xyz = jax.random.uniform(key, (3,), minval=-0.05, maxval=0.05)  # +-3deg on 3 axis
    # angle = jp.linalg.norm(xyz)
    # quat = math.axis_angle_to_quat(xyz / (angle + 1e-8), angle)  # Normalize to get axis, add epsilon to avoid division by zero
    # new_quat = math.quat_mul(qpos[3:7], quat)
    # qpos = qpos.at[3:7].set(new_quat)

    # Perturb initial joint angles, G1: qpos[7:]=*U(0.5, 1.5)
    rng, key = jax.random.split(rng)
    # qpos = qpos.at[7:].set(qpos[7:] * jax.random.uniform(
    #     key, (self.mjx_model.nq-7,), minval=0.9, maxval=1.1)  # G1: (0.5, 1.5)
    # )
    # reset_noise_scale scales both perturbations (1 = default, 0 = deterministic
    # reference start; clips bound to world props may need less noise)
    noise = self._config.get('reset_noise_scale', 1.0)
    qpos = qpos.at[7:].set(qpos[7:] + noise * jax.random.uniform(
        key, (self.mjx_model.nq-7,), minval=-0.1, maxval=0.1)  # +-5deg
    )

    # Perturb initial root velocities, G1: d(xyzrpy)=U(-0.5, 0.5)
    rng, key = jax.random.split(rng)
    # qvel = qvel.at[0:6].set(qvel[0:6] * jax.random.uniform(
    #     key, (6,), minval=0.9, maxval=1.1)  # G1: (0.5, 1.5)
    # )
    qvel = qvel.at[0:6].set(qvel[0:6] + noise * jax.random.uniform(  # +-10deg/s
        key, (6,), minval=-0.2, maxval=0.2)
    )

    data = mjx_env.make_data(
        self.mj_model,
        qpos=qpos,
        qvel=qvel,
        ctrl=ctrl,
        impl=self.mjx_model.impl.value,
        naconmax=self._config.naconmax,
        njmax=self._config.njmax,
    )
    data = mjx.forward(self.mjx_model, data)

    # Initialize history buffers.
    joint_angles_error_history = jp.zeros(self._config.obs_history_len * self.mjx_model.nu)
    qvel_history = jp.zeros(self._config.obs_history_len * self.mjx_model.nv)
    action_history = jp.zeros(self._config.action_history_len * self.mjx_model.nu)  # PushCube action_history

    # Phase, G1: freq=U(1.25, 1.5), Apollo: freq=U(1.25, 1.75)
    # rng, key = jax.random.split(rng)
    # gait_freq = jax.random.uniform(key, (1,), minval=1.25, maxval=1.5)
    # phase_dt = 2 * jp.pi * self.dt * gait_freq
    # phase = jp.array([0, jp.pi])

    # DeepMimic use 4 phases with positional encoding
    # phase_dt = 2 * jp.pi / len(self.ref_data)
    # phase = jp.array([0, jp.pi]) + 2 * jp.pi * (ref_index/(len(self.ref_data)-1))
    # phase = jp.fmod(phase + jp.pi, 2 * jp.pi) - jp.pi
    # Compute phase for each frame based on reference index
    phase = jp.array([ref_index / len(self.ref_data)])
    phase = self._compute_phase_obs(phase, num_phase_encoding=4)

    # Sample push interval.
    rng, push_rng = jax.random.split(rng)
    push_interval = jax.random.uniform(
        push_rng,
        minval=self._config.push_config.interval_range[0],
        maxval=self._config.push_config.interval_range[1],
    )
    push_interval_steps = jp.round(push_interval / self.dt).astype(jp.int32)

    info = {
        "rng": rng,
        "step": 0,
        "ref_index": ref_index,
        "ref_loop": 0,
        "initial_ref_index": ref_index,
        "total_steps": 0,
        # "episode_length": 0,
        "last_act": jp.zeros(self.mjx_model.nu),
        "last_last_act": jp.zeros(self.mjx_model.nu),
        "motor_targets": ctrl,  # G1: jp.zeros(self.mjx_model.nu)
        "joint_angles_error_history": joint_angles_error_history,
        "qvel_history": qvel_history,
        "action_history": action_history,
        "feet_air_time": jp.zeros(2),
        "last_contact": jp.zeros(2, dtype=bool),
        "swing_peak": jp.zeros(2),
        "feet_slip_vel": jp.zeros(2),
        # Push related.
        "push": jp.array([0.0, 0.0]),
        "push_step": 0,
        "push_interval_steps": push_interval_steps,
        # "command": cmd,  in Joystick
        # Phase related.
        # "phase_dt": phase_dt,
        "phase": phase,
        # "filtered_linvel": jp.zeros(3),
        # "filtered_angvel": jp.zeros(3),
        # Multi-motion tracking
        "motion_id": motion_id,
        "style_one_hot": jax.nn.one_hot(motion_id, self._num_motions),
    }

    # AMOR: sample Dirichlet weights for this episode
    amor_cfg = self._config.get('amor', None)
    if amor_cfg is not None and amor_cfg.get('enable', False):
      rng, amor_rng = jax.random.split(rng)
      n_obj = amor_cfg.num_objectives
      alpha = jp.ones(n_obj) * amor_cfg.dirichlet_alpha
      info["amor_weights"] = jax.random.dirichlet(amor_rng, alpha)
      info["rng"] = rng

    metrics = {
        "swing_peak": jp.zeros(()),
        "feet_slip_vel": jp.zeros(()),
        "termination/fall": jp.zeros(()),
        "termination/contact": jp.zeros(()),
        "termination/nan_ctrl": jp.zeros(()),
        "termination/nan_qpos": jp.zeros(()),
        "termination/nan_qvel": jp.zeros(()),
        # SOTA raw errors (pre-exp transform) for cross-paper comparison
        "raw_error/pos_mse": jp.zeros(()),
        "raw_error/vel_mse": jp.zeros(()),
        "raw_error/com_mse": jp.zeros(()),
    }
    for k in self._config.reward_config.scales.keys():
      metrics[f"reward/{k}"] = jp.zeros(())

    contact = jp.array([
        data.sensordata[self.mjx_model.sensor_adr[sensorid]] > 0
        for sensorid in self._feet_floor_found_sensor
    ])
    obs = self._get_obs(data, info, contact)  # Contact sensors not supported by Unity MJCF importer
    reward, done = jp.zeros(2)
    return mjx_env.State(data, obs, reward, done, metrics, info)

  def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
    if self._config.push_config.enable:
      state = self.apply_push(state)

    # Action EMA: structural temporal smoothing (IIR low-pass filter on actions).
    # Policy outputs raw actions; env blends with previous smoothed action.
    # alpha=1.0 means no smoothing (pass-through), alpha=0.3 means 30% new + 70% prev.
    action_ema_alpha = self._config.get('action_ema_alpha', 0.0)
    if action_ema_alpha > 0:
      action = action_ema_alpha * action + (1.0 - action_ema_alpha) * state.info["last_act"]

    # Action noise for transfer robustness (training only, not inference)
    noisy_action = action
    if self._config.action_noise_std > 0.0:
      state.info["rng"], noise_rng = jax.random.split(state.info["rng"])
      noisy_action = action + jax.random.normal(noise_rng, action.shape) * self._config.action_noise_std

    if self._config.residual_ctrl:
      motor_targets = state.info["motor_targets"] + noisy_action * self._config.action_scale
    else:  # G1: no residual control
      motor_targets = self._default_pose[7:] + noisy_action * self._config.action_scale  # G1: self._default_ctrl

    data = mjx_env.step(
        self.mjx_model, state.data, motor_targets, self.n_substeps
    )

    # Substep jitter: with 50% probability, run one extra physics substep
    # Simulates Unity FixedUpdate timing variability
    # Replace base state (qpos/qvel/time/ctrl), then forward() recomputes derived
    if self._config.substep_jitter > 0:
      state.info["rng"], jitter_rng = jax.random.split(state.info["rng"])
      do_extra = jax.random.uniform(jitter_rng) > 0.5
      data_extra = mjx.step(self.mjx_model, data)
      data = data.replace(
          qpos=jp.where(do_extra, data_extra.qpos, data.qpos),
          qvel=jp.where(do_extra, data_extra.qvel, data.qvel),
          time=jp.where(do_extra, data_extra.time, data.time),
          ctrl=jp.where(do_extra, data_extra.ctrl, data.ctrl),
      )
      data = mjx.forward(self.mjx_model, data)
    state.info["motor_targets"] = motor_targets  # G1

    # in Apollo:
    # linvel = self.get_local_linvel(data)
    # state.info["filtered_linvel"] = (
    #     linvel * 1.0 + state.info["filtered_linvel"] * 0.0
    # )
    # angvel = self.get_gyro(data)
    # state.info["filtered_angvel"] = (
    #     angvel * 1.0 + state.info["filtered_angvel"] * 0.0
    # )

    contact = jp.array([
        data.sensordata[self.mjx_model.sensor_adr[sensorid]] > 0
        for sensorid in self._feet_floor_found_sensor
    ])
    contact_filt = contact | state.info["last_contact"]
    first_contact = (state.info["feet_air_time"] > 0.0) * contact_filt
    state.info["feet_air_time"] += self.dt
    p_f = data.site_xpos[self._feet_site_id]
    p_fz = p_f[..., -1]
    state.info["swing_peak"] = jp.maximum(state.info["swing_peak"], p_fz)

    feet_vel_norm = jp.linalg.norm(data.sensordata[self._foot_linvel_sensor_adr][..., :2], axis=-1)  # only xy vel
    state.info["feet_slip_vel"] = (feet_vel_norm * contact) / jp.clip(jp.sum(contact), min=1)

    obs = self._get_obs(data, state.info, contact)
    done, metrics = self._get_termination(data, state.metrics)
    state = state.replace(metrics=metrics)

    rewards = self._get_reward(
        data, action, state.info, state.metrics, done, first_contact, contact
    )
    rewards = {
        k: v * self._config.reward_config.scales[k] for k, v in rewards.items()
    }

    amor_cfg = self._config.get('amor', None)
    if amor_cfg is not None and amor_cfg.get('enable', False):
      # AMOR: group scaled rewards into 7 objectives, weight by Dirichlet w
      reward = self._amor_aggregate(rewards, data, state.info) * self.dt
    else:
      reward = sum(rewards.values()) * self.dt

    state.info["step"] += 1
    state.info["total_steps"] += 1

    # Multi-motion: wrap ref_index within current motion's boundaries
    multi_motion_cfg = self._config.get('multi_motion', None)
    use_multi_motion = (multi_motion_cfg is not None
                        and multi_motion_cfg.get('enable', False)
                        and self._num_motions > 1)
    next_ref = state.info["ref_index"] + 1
    if use_multi_motion:
      mid = state.info["motion_id"]
      m_start = self._motion_starts[mid]
      m_end = self._motion_ends[mid]
      state.info["ref_index"] = jp.where(next_ref >= m_end, m_start, next_ref)
    elif self._config.loop_reference:
      state.info["ref_index"] = jp.where(
        next_ref >= len(self.ref_data), 0, next_ref)
    else:
      # Non-cyclic clip: stop at the last frame and end the episode there.
      state.info["ref_index"] = jp.minimum(next_ref, len(self.ref_data) - 1)
      done = jp.logical_or(done, next_ref >= len(self.ref_data))

    # Support different length of ref_qpos < mj_data_history
    loop_length = len(self.ref_data) - 1
    state.info["ref_loop"] = (state.info["total_steps"] + state.info["initial_ref_index"] - state.info["ref_loop"]) // loop_length

    # state.info["episode_length"] += 1
    # state.info['last_pipeline_state'] = data0  # Store previous state for smooth motion calculations
    # phase_tp1 = state.info["phase"] + state.info["phase_dt"]  # G1
    # state.info["phase"] = jp.fmod(phase_tp1 + jp.pi, 2 * jp.pi) - jp.pi  # G1
    # state.info["phase"] = jp.array([0, jp.pi]) + 2 * jp.pi * (state.info["ref_index"]/(len(self.ref_data)-1))
    # state.info["phase"] = jp.fmod(state.info["phase"] + jp.pi, 2 * jp.pi) - jp.pi
    # DeepMimic phase: per-motion normalized position with positional encoding
    if use_multi_motion:
      mid = state.info["motion_id"]
      m_start = self._motion_starts[mid]
      m_len = self._motion_ends[mid] - m_start
      phase = jp.array([(state.info["ref_index"] - m_start) / jp.maximum(m_len, 1)])
    else:
      phase = jp.array([state.info["ref_index"] / len(self.ref_data)])
    state.info["phase"] = self._compute_phase_obs(phase, num_phase_encoding=4)
    # NOTE(kevin): Enable this to make the policy stand still at 0 command.
    # state.info["phase"] = jp.where(
    #     jp.linalg.norm(state.info["command"]) > 0.01,
    #     state.info["phase"],
    #     jp.ones(2) * jp.pi,
    # )
    state.info["last_last_act"] = state.info["last_act"]
    state.info["last_act"] = action  # Replaced by action_history
    action_history = jp.roll(state.info["action_history"], self.mjx_model.nu).at[:self.mjx_model.nu].set(action)
    state.info["action_history"] = action_history
    # state.info["rng"], cmd_rng = jax.random.split(state.info["rng"])
    # state.info["command"] = jp.where(
    #     state.info["step"] > 500,
    #     self.sample_command(cmd_rng),
    #     state.info["command"],
    # )
    state.info["step"] = jp.where(  # Reset step when done or step > 500
        done | (state.info["step"] > 500),  # TODO: why (state.info["step"] > 500)?
        0,
        state.info["step"],
    )
    state.info["feet_air_time"] *= ~contact
    state.info["last_contact"] = contact
    state.info["swing_peak"] *= ~contact
    for k, v in rewards.items():
      state.metrics[f"reward/{k}"] = v
    state.metrics["swing_peak"] = jp.mean(state.info["swing_peak"])
    state.metrics["feet_slip_vel"] = jp.mean(state.info["feet_slip_vel"])

    # SOTA raw errors: pre-exp() MSE values for cross-paper comparison.
    # These are cheap (already computed in reward functions, just re-derive the raw errors).
    ref_index = state.info["ref_index"]
    state.metrics["raw_error/pos_mse"] = jp.sum(
        jp.square(data.qpos[7:] - self.ref_data[ref_index][7:self.mjx_model.nq]))
    state.metrics["raw_error/vel_mse"] = jp.sum(
        jp.square(data.qvel - self.ref_data[ref_index][self.mjx_model.nq:self.mjx_model.nq+self.mjx_model.nv]))
    state.metrics["raw_error/com_mse"] = jp.sum(
        jp.square(data.qpos[:3] - self.ref_data[ref_index][:3]))

    done = done.astype(reward.dtype)
    state = state.replace(data=data, obs=obs, reward=reward, done=done)
    return state

  def _get_termination(self, data: mjx.Data, metrics: dict[str, Any]) -> jax.Array:
    fall_termination = self.get_gravity(data)[-1] < 0.85  # G1: < 0.0, H1Gait & SpotGait: < 0.85, root gravity < 9.81
    contact_termination = data.sensordata[
        self.mjx_model.sensor_adr[self._right_foot_left_foot_found_sensor]
    ] > 0
    contact_termination |= data.sensordata[
        self.mjx_model.sensor_adr[self._left_foot_right_shin_found_sensor]
    ] > 0
    contact_termination |= data.sensordata[
        self.mjx_model.sensor_adr[self._right_foot_left_shin_found_sensor]
    ] > 0
    # Clips bound to world props can bring the swing foot close to the stance shin, so a
    # few cm of lateral error would end the episode while on track. Opt-out keeps only hands-ground.
    if not self._config.get('feet_contact_termination', True):
      contact_termination = jp.zeros_like(contact_termination)
    contact_termination |= data.sensordata[  # TODO: add hands contacts termination
        self.mjx_model.sensor_adr[self._lhand_floor_found_sensor]
    ] > 0
    contact_termination |= data.sensordata[
        self.mjx_model.sensor_adr[self._rhand_floor_found_sensor]
    ] > 0

    nan_ctrl_termination = jp.isnan(data.ctrl).any()
    nan_qpos_termination = jp.isnan(data.qpos).any()
    nan_qvel_termination = jp.isnan(data.qvel).any()

    metrics["termination/fall"] = fall_termination.astype(jp.float32)
    metrics["termination/contact"] = contact_termination.astype(jp.float32)
    metrics["termination/nan_ctrl"] = nan_ctrl_termination.astype(jp.float32)
    metrics["termination/nan_qpos"] = nan_qpos_termination.astype(jp.float32)
    metrics["termination/nan_qvel"] = nan_qvel_termination.astype(jp.float32)

    nan_termination = nan_ctrl_termination | nan_qpos_termination | nan_qvel_termination
    return (
        fall_termination | contact_termination | nan_termination
    ), metrics

  def _apply_noise(
      self, info: dict[str, Any], value: jax.Array, scale: float
  ) -> jax.Array:
    info["rng"], noise_rng = jax.random.split(info["rng"])
    noise = 2 * jax.random.uniform(noise_rng, shape=value.shape) - 1
    noisy_value = value + noise * self._config.noise_config.level * scale
    return noisy_value

  def _compute_phase_obs(self, phase: jax.Array, num_phase_encoding: int) -> jax.Array:
    """Compute phase observation with positional encoding.

    Args:
      phase: Phase values, shape (num_phases,)
      num_phase_encoding: Number of positional encoding frequencies

    Returns:
      Phase observation with positional encoding, shape (num_phases, 1 + 2*num_phase_encoding)
    """
    phase_obs = phase[:, None]  # Add dimension: (num_phases, 1)

    # Positional embedding of phase
    if num_phase_encoding > 0:
      pe_exp = jp.arange(num_phase_encoding, dtype=phase.dtype)
      pe_scale = 2.0 * jp.pi * jp.power(2.0, pe_exp)
      pe_scale = pe_scale[None, :]  # Shape: (1, num_phase_encoding)

      pe_val = phase[:, None] * pe_scale  # Shape: (num_phases, num_phase_encoding)

      pe_sin = jp.sin(pe_val)
      pe_cos = jp.cos(pe_val)

      phase_obs = jp.concatenate([phase_obs, pe_sin, pe_cos], axis=-1).flatten()
    return phase_obs

  def get_obs_state(self, data: mjx.Data, info: dict[str, Any]) -> Array:
    """
    Get the observation state.
    """
    phase = info["phase"]
    last_act = info["last_act"]

    # Noisy observations.
    noise_scales = self._config.noise_config.scales
    # cinert (body composite inertia) deliberately excluded — it's a constant
    # derived from model mass properties, and Unity's float32 scene serialization
    # causes ~7e-6 cinert differences that get amplified ~100,000x by the NN's
    # EmpiricalNormalization, producing ~0.85 action divergence at step 0.
    include_cvel = self._config.get('include_cvel', True)
    amor_cfg = self._config.get('amor', None)
    amor_enabled = amor_cfg is not None and amor_cfg.get('enable', False)
    multi_motion_cfg = self._config.get('multi_motion', None)
    motion_cond = (multi_motion_cfg is not None
                   and multi_motion_cfg.get('enable', False)
                   and self._num_motions > 1)
    # Action history in policy: use full 3-step history (3×nu dims) instead of last_act (nu dims).
    # Gives the policy temporal context about its own recent actions.
    use_action_hist = self._config.get('action_hist_in_policy', False)
    action_obs = info["action_history"] if use_action_hist else last_act
    if self._config.noise_config.level == 0.0:
      obs_parts = [data.qpos[2:], data.qvel[6:]]
      if include_cvel:
        obs_parts.append(data.cvel[self.end_effector_bodies_index].ravel())
      obs_parts.extend([phase, action_obs])
      if amor_enabled:
        obs_parts.append(info["amor_weights"])
      if motion_cond:
        obs_parts.append(jax.nn.one_hot(info["motion_id"], self._num_motions))
      state = jp.hstack(obs_parts)
    else:
      obs_parts = [
          self._apply_noise(info, data.qpos[2:], noise_scales.joint_pos),
          self._apply_noise(info, data.qvel[6:], noise_scales.joint_vel),
      ]
      if include_cvel:
        obs_parts.append(self._apply_noise(info, data.cvel[self.end_effector_bodies_index].ravel(), noise_scales.linvel))
      obs_parts.extend([phase, action_obs])
      if amor_enabled:
        obs_parts.append(info["amor_weights"])
      if motion_cond:
        obs_parts.append(jax.nn.one_hot(info["motion_id"], self._num_motions))
      state = jp.hstack(obs_parts)
    return state

  def _get_obs(
      self, data: mjx.Data, info: dict[str, Any], contact: jax.Array
  ) -> mjx_env.Observation:
    # Ground-truth observations.
    # linvel = self.get_local_linvel(data)  # G1: self.get_local_linvel(data, "pelvis"), Apollo: self.get_local_linvel()
    linvel = data.cvel[self.end_effector_bodies_index[0], 3:6].ravel()
    # gyro = self.get_gyro(data)  # G1: self.get_gyro(data, "pelvis"), Apollo: self.get_gyro()
    gyro = data.cvel[self.end_effector_bodies_index[0], 0:3].ravel()

    # Projected gravity: transforms world gravity vector [0, 0, -1] into the pelvis IMU site's local frame
    # This gives the direction of gravity as observed by the IMU sensor, accounting for the robot's orientation
    gravity = data.site_xmat[self._pelvis_imu_site_id].T @ jp.array([0, 0, -1])  # Berkley: _pelvis_imu_site_id, Apollo: self._imu_site_id

    # Convert qpos to joint angles, handling ball joints by converting to euler angles
    # joint_angles = data.qpos[7:]
    joint_angles = base.qpos_to_euler(self.mjx_model, data.qpos)[7:]
    joint_vel = data.qvel[6:]
    # phase = jp.concatenate([jp.cos(info["phase"]), jp.sin(info["phase"])])  # G1
    # phase = info["phase"]  # DeepMimic
    # root_height = data.qpos[2]  # G1 qpos[2]. TODO: fix root_height for Artichar as z is not necessary qpos[2]
    endeffector_linvel = data.cvel.reshape(-1, 2, 3)[self.end_effector_bodies_index[1:], 1].ravel()
    endeffector_gyro = data.cvel.reshape(-1, 2, 3)[self.end_effector_bodies_index[1:], 0].ravel()

    # Noisy observations.
    # noise_scales = self._config.noise_config.scales
    # if self._config.noise_config.level > 0.0:
    #   noisy_linvel = self._apply_noise(info, linvel, noise_scales.linvel)
    #   noisy_gyro = self._apply_noise(info, gyro, noise_scales.gyro)
    #   noisy_gravity = self._apply_noise(info, gravity, noise_scales.gravity)
    #   noisy_joint_angles = self._apply_noise(
    #       info, joint_angles, noise_scales.joint_pos
    #   )
    #   noisy_joint_vel = self._apply_noise(info, joint_vel, noise_scales.joint_vel)
    #   noisy_endeffector_linvel = self._apply_noise(info, endeffector_linvel, noise_scales.linvel)
    #   noisy_endeffector_gyro = self._apply_noise(info, endeffector_gyro, noise_scales.gyro)
    # else:
    #   noisy_linvel = linvel
    #   noisy_gyro = gyro
    #   noisy_gravity = gravity
    #   noisy_joint_angles = joint_angles
    #   noisy_joint_vel = joint_vel
    #   noisy_endeffector_linvel = endeffector_linvel
    #   noisy_endeffector_gyro = endeffector_gyro

    # Update history.
    qvel_history = jp.roll(info["qvel_history"], self.mjx_model.nv).at[:self.mjx_model.nv].set(data.qvel)

    # joint_angles = data.qpos[7:]
    joint_angles = base.qpos_to_euler(self.mjx_model, data.qpos)[7:]

    joint_angles_error_history = (
        jp.roll(info["joint_angles_error_history"], self.mjx_model.nu)
        .at[:self.mjx_model.nu]
        .set(joint_angles - info["motor_targets"])
    )
    info["qvel_history"] = qvel_history
    info["joint_angles_error_history"] = joint_angles_error_history

    state = self.get_obs_state(data, info)

    # Not in G1 state, only in privileged state:
    accelerometer = self.get_accelerometer(data)  # G1: self.get_accelerometer(data, "pelvis"), Apollo: self.get_accelerometer()
    global_angvel = self.get_global_angvel(data)  # G1: self.get_global_angvel(data, "pelvis"), Apollo: self.get_global_angvel()
    # feet_vel = data.sensordata[self._foot_linvel_sensor_adr].ravel()  # TODO: end effector linvel?
    root_pos = data.qpos[:3]  # Apollo
    root_quat = data.qpos[3:7]  # Apollo

    privileged_state = jp.hstack([
        state,
        # Originally not in privileged state but in state:
        info["action_history"],  # action_history_len * mj_model.nu, eq to last_act, like in G1  # TODO: try to move action_history to privileged state
        # H1Gait, originally not in privileged state but in state:
        joint_angles_error_history,
        # qvel_history,
        # Unnoised.
        gyro,  # 3
        accelerometer,  # 3
        gravity,  # 3
        linvel,  # 3
        global_angvel,  # 3
        joint_angles - self._default_pose[7:],  # Artichar: 43, G1: 29
        joint_vel,
        # Extra.
        data.actuator_force,  # Artichar: 43, G1: 29
        # root_height,  # 1
        root_pos,  # 3
        root_quat,  # 4
        contact,  # 2
        # feet_vel,  # 4*3
        # info["feet_air_time"],  # 2
        endeffector_linvel,  # 6 * end_effector_bodies_index-1 without root body
        endeffector_gyro,  # 6 * end_effector_bodies_index-1 without root body
    ])
    # logging.info(f"privileged_state: {privileged_state.shape}")

    return {
        "state": state,
        "privileged_state": privileged_state,
    }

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
    del metrics  # Unused.
    return {
        # Tracking rewards.
        # "tracking_lin_vel": self._reward_tracking_lin_vel(  in Joystick
        #     info["command"], self.get_local_linvel(data, "pelvis")
        # ),
        # "tracking_ang_vel": self._reward_tracking_ang_vel(  in Joystick
        #     info["command"], self.get_gyro(data, "pelvis")
        # ),
        # Base-related rewards.
        "lin_vel_z": self._cost_lin_vel_z(
            self.get_global_linvel(data)  # , "pelvis"),
            # self.get_global_linvel(data, "torso"),
        ),
        "ang_vel_xy": self._cost_ang_vel_xy(
            self.get_global_angvel(data)  # , "torso"
        ),
        "orientation": self._cost_orientation(self.get_gravity(data)),  # get_gravity(data, "torso")
        # "base_height": self._cost_base_height(data.qpos[2]),  # TODO: fix base_height for Artichar
        # Energy related rewards.
        "torques": self._cost_torques(data.actuator_force),
        "action_rate": self._cost_action_rate(
            action, info["last_act"],
        ),
        "smoothness_jerk": self._cost_smoothness_jerk(
            action, info["last_act"], info["last_last_act"],
        ),
        "energy": self._cost_energy(data.qvel[6:], data.actuator_force),
        "dof_acc": self._cost_dof_acc(data.qacc[6:]),
        # Feet related rewards.
        "feet_slip": self._cost_feet_slip(data, contact, info),
        # TODO: add soft_landing from mjlab velocity https://github.com/mujocolab/mjlab/blob/main/src/mjlab/tasks/velocity/mdp/rewards.py#L262
        "feet_clearance": self._cost_feet_clearance(data, info),
        "feet_height": self._cost_feet_height(
            info["swing_peak"], first_contact, info
        ),
        "feet_air_time": self._reward_feet_air_time(
            info["feet_air_time"], first_contact,  # info["command"] in Joystick
        ),
        # "feet_phase": self._reward_feet_phase( # G1
        #     data,
        #     info["phase"],
        #     self._config.reward_config.max_foot_height,
        #     # info["command"],  # in Joystick
        # ),
        # Other rewards.
        "alive": self._reward_alive(),
        # "episode_length": info["episode_length"],
        "termination": self._cost_termination(done),
        # "stand_still": self._cost_stand_still(info["command"], data.qpos[7:]),  # in Joystick
        "collision": self._cost_collision(data),
        "contact_force": self._cost_contact_force(data),
        # Pose related rewards.
        "joint_deviation_hip": self._cost_joint_deviation_hip(  # in Joystick
            data.qpos
        ),
        "joint_deviation_knee": self._cost_joint_deviation_knee(data.qpos),
        "dof_pos_limits": self._cost_joint_pos_limits(data.qpos),
        "pose": self._cost_pose(data.qpos),
        # DeepMimic imitation.
        "imitation_pos": self._reward_imitation_pos(
            data, info["ref_index"],
        ),
        "imitation_vel": self._reward_imitation_vel(
            data, info["ref_index"], # info["command"],  # in Joystick
        ),
        "imitation_com": self._reward_imitation_com(
            data, info["ref_index"], info["initial_ref_index"], info["ref_loop"],
        ),
        "imitation_com_vel": self._reward_imitation_com_vel(
            data, info["ref_index"],
        ),
        "imitation_endeffector": self._reward_imitation_endeffector(
            data, info["ref_index"],
        ),
    }

  def _cost_contact_force(self, data: mjx.Data) -> jax.Array:
    l_contact_force = mjx_env.get_sensor_data(
        self.mj_model, data, f"{consts.LEFT_FEET_GEOMS[0]}_force"
    )
    r_contact_force = mjx_env.get_sensor_data(
        self.mj_model, data, f"{consts.RIGHT_FEET_GEOMS[0]}_force"
    )
    cost = jp.clip(
        jp.abs(l_contact_force[2])
        - self._config.reward_config.max_contact_force,
        min=0.0,
    )
    cost += jp.clip(
        jp.abs(r_contact_force[2])
        - self._config.reward_config.max_contact_force,
        min=0.0,
    )
    return cost

  def _cost_collision(self, data: mjx.Data) -> jax.Array:
    c = (
        data.sensordata[
            self.mj_model.sensor_adr[self._left_hand_left_thigh_found_sensor]
        ]
        > 0
    )
    c |= (
        data.sensordata[
            self.mj_model.sensor_adr[self._right_hand_right_thigh_found_sensor]
        ]
        > 0
    )
    return jp.any(c)

  # Tracking rewards.

  def _cost_joint_deviation_hip(self, pose: jax.Array) -> jax.Array:
    error = pose[self._hip_indices] - self._default_pose[self._hip_indices]
    # Allow roll deviation when lateral velocity is high.
    weight = jp.array([
        0.0, 1.0,  # left femurr_y hip_roll, femurr_z hip_yaw
        0.0, 1.0  # right femurr_y hip_roll, femurr_z hip_yaw
    ])
    cost = jp.sum(jp.abs(error) * weight)
    return cost

  def _cost_joint_deviation_knee(self, pose: jax.Array) -> jax.Array:
    error = pose[self._knee_indices] - self._default_pose[self._knee_indices]  # - self._default_pose[self._knee_indices]
    return jp.sum(jp.abs(error))

  def _cost_pose(self, pose: jax.Array) -> jax.Array:
    # H1Gait: Penalize deviation from the default pose for certain joints.
    current = pose[self._hx_idxs]
    # return jp.sum(jp.square(joint_angles - self._default_pose))  # G1
    # return jp.sum(jp.square(current - self._hx_default_angles) * self._weights)  # H1Gait
    return jp.sum(jp.square(current - self._hx_default_pose))

  def _cost_joint_pos_limits(self, pose: jax.Array) -> jax.Array:
    out_of_limits = -jp.clip(pose[7:] - self._soft_lowers, None, 0.0)
    out_of_limits += jp.clip(pose[7:] - self._soft_uppers, 0.0, None)
    return jp.sum(out_of_limits)

  # Base-related rewards.

  def _cost_lin_vel_z(
      self,
      global_linvel_torso: jax.Array,
      # global_linvel_pelvis: jax.Array,
  ) -> jax.Array:
    torso_cost = jp.square(global_linvel_torso[2])
    # pelvis_cost = jp.square(global_linvel_pelvis[2])  # G1
    return torso_cost  # + pelvis_cost

  def _cost_ang_vel_xy(self, global_angvel: jax.Array) -> jax.Array:
    return jp.sum(jp.square(global_angvel[:2]))

  def _cost_orientation(self, zaxis: jax.Array) -> jax.Array:
    # return jp.sum(jp.square(zaxis - jp.array([0.073, 0.0, 1.0])))  # G1
    # Penalize non flat base orientation
    return jp.sum(jp.square(zaxis[:2]))  # Apollo, Berkley, H1

  def _cost_base_height(self, base_height: jax.Array) -> jax.Array:
    return jp.square(
        # base_height - self._config.reward_config.base_height_target
        base_height - self._init_q[2]  # TODO: fix base_height for Artichar as z is not necessary qpos[2]
    )

  # Energy related rewards.

  def _cost_torques(self, torques: jax.Array) -> jax.Array:
    return jp.sum(jp.abs(torques))

  def _cost_energy(
      self, qvel: jax.Array, qfrc_actuator: jax.Array
  ) -> jax.Array:
    # Apollo: torques = qfrc_actuator / self.mj_model.jnt_actfrcrange[1:, 1]
    #         jp.sum(jp.abs(qvel[6:] * torques))
    return jp.sum(jp.abs(qvel) * jp.abs(qfrc_actuator))

  def _cost_action_rate(
      self, act: jax.Array, last_act: jax.Array,
  ) -> jax.Array:
    return jp.sum(jp.square(act - last_act))

  def _cost_smoothness_jerk(
      self, act: jax.Array, last_act: jax.Array, last_last_act: jax.Array,
  ) -> jax.Array:
    """VMP-style jerk penalty: finite-difference second derivative of actions."""
    return jp.sum(jp.square(act - 2.0 * last_act + last_last_act))

  def _cost_dof_acc(self, qacc: jax.Array) -> jax.Array:
    return jp.sum(jp.abs(qacc))

  # Other rewards.

  def _cost_termination(self, done: jax.Array) -> jax.Array:
    return done

  def _reward_alive(self) -> jax.Array:
    return jp.array(1.0)

  # Feet related rewards.

  def _cost_feet_slip(
      self, data: mjx.Data, contact: jax.Array, info: dict[str, Any]
  ) -> jax.Array:
    # Penalize foot skating movement when in contact
    del info  # Unused.
    # body_vel = self.get_global_linvel(data)[:2]  # (data, "pelvis")[:2]
    feet_vel = data.sensordata[self._foot_linvel_sensor_adr]
    feet_vel = feet_vel[..., :2]  # only xy vel (horizontal movement)
    # feet_vel_norm = jp.linalg.norm(feet_vel, axis=-1)  # Berkley, G1
    feet_vel_norm_sq = jp.sum(jp.square(feet_vel), axis=-1)  # H1, mjlab velocity
    # Penalize foot movement when in contact (foot skating)
    reward = jp.sum(feet_vel_norm_sq * contact)
    return reward

  def _cost_feet_clearance(
      self, data: mjx.Data, info: dict[str, Any]
  ) -> jax.Array:
    del info  # Unused.
    feet_vel = data.sensordata[self._foot_linvel_sensor_adr]
    vel_xy = feet_vel[..., :2]  # only xy vel (horizontal movement)
    vel_norm = jp.sqrt(jp.linalg.norm(vel_xy, axis=-1))
    foot_pos = data.site_xpos[self._feet_site_id]
    foot_z = foot_pos[..., -1]
    delta = jp.abs(foot_z - self._config.reward_config.max_foot_height)
    return jp.sum(delta * vel_norm)

  def _cost_feet_height(
      self,
      swing_peak: jax.Array,
      first_contact: jax.Array,
      info: dict[str, Any],
  ) -> jax.Array:
    del info  # Unused.
    error = swing_peak / self._config.reward_config.max_foot_height - 1.0
    return jp.sum(jp.square(error) * first_contact)

  def _reward_feet_air_time(
      self,
      air_time: jax.Array,
      first_contact: jax.Array,
      # commands: jax.Array,
      threshold_min: float = 0.2,
      threshold_max: float = 0.5,
  ) -> jax.Array:
    # del commands  # Unused.
    air_time = (air_time - threshold_min) * first_contact
    air_time = jp.clip(air_time, max=threshold_max - threshold_min)
    reward = jp.sum(air_time)
    return reward

  def _reward_feet_phase(
      self,
      data: mjx.Data,
      phase: jax.Array,
      foot_height: jax.Array,
      # command: jax.Array,
  ) -> jax.Array:
    # Reward for tracking the desired foot height.
    foot_pos = data.site_xpos[self._feet_site_id]
    foot_z = foot_pos[..., -1]
    rz = gait.get_rz(phase, swing_height=foot_height)
    error = jp.sum(jp.square(foot_z - rz))
    reward = jp.exp(-error / 0.01)
    body_linvel = self.get_global_linvel(data)[:2]  # G1: self.get_global_linvel(data, "pelvis")[:2]
    body_angvel = self.get_global_angvel(data)[2]  # G1: self.get_global_angvel(data, "pelvis")[2]
    linvel_mask = jp.logical_or(
        jp.linalg.norm(body_linvel) > 0.1,
        jp.abs(body_angvel) > 0.1,
    )
    # linvel_mask = jp.logical_or(linvel_mask, jp.linalg.norm(command) > 0.01)  in Joystick
    reward *= linvel_mask
    return reward

  # AMOR: multi-objective reward aggregation (Alegre et al., SIGGRAPH 2025)

  def _amor_aggregate(
      self, rewards: dict[str, jax.Array], data: mjx.Data, info: dict[str, Any],
  ) -> jax.Array:
    """Group scaled rewards into 7 AMOR objectives and weight by Dirichlet w.

    Objectives:
      0: upper_body — upper joint tracking (imitation_pos on upper joints only)
      1: lower_body — lower joint tracking (imitation_pos on lower joints only)
      2: feet — foot-related (feet_slip, feet_clearance, feet_height, feet_air_time,
                              + imitation_pos on foot joints)
      3: end_effectors — end-effector tracking
      4: root — root stability (orientation, lin_vel_z, ang_vel_xy, imitation_com, alive)
      5: velocity — velocity tracking (imitation_vel, imitation_com_vel)
      6: smoothness — energy/smoothness (action_rate, smoothness_jerk, torques, dof_acc, energy)
    """
    w = info["amor_weights"]

    # Split imitation_pos into upper/lower/feet using body group indices
    ref_index = info["ref_index"]
    joint_diff_sq = jp.square(data.qpos[7:] - self.ref_data[ref_index][7:self.mjx_model.nq])
    pos_scale = self._config.reward_config.scales.imitation_pos
    formulation = self._config.reward_config.formulation

    if formulation == "linear":
      # Linear: max(0, 1 - k*error) per body group, then scale (positive)
      k = 0.005  # DOF-normalized (same k as _reward_imitation_pos)
      r_upper = pos_scale * jp.maximum(0.0, 1.0 - k * jp.sum(joint_diff_sq[self._amor_upper]))
      r_lower = pos_scale * jp.maximum(0.0, 1.0 - k * jp.sum(joint_diff_sq[self._amor_lower]))
      r_feet_pos = pos_scale * jp.maximum(0.0, 1.0 - k * jp.sum(joint_diff_sq[self._amor_feet]))
    elif formulation == "deepmimic":
      # DM: exp(-k*error) per body group → [0,1], then scale
      k = 0.25  # same k as _reward_imitation_pos
      r_upper = pos_scale * jp.exp(-k * jp.sum(joint_diff_sq[self._amor_upper]))
      r_lower = pos_scale * jp.exp(-k * jp.sum(joint_diff_sq[self._amor_lower]))
      r_feet_pos = pos_scale * jp.exp(-k * jp.sum(joint_diff_sq[self._amor_feet]))
    else:
      # raw_l2: raw error × scale (negative scale = penalty)
      r_upper = pos_scale * jp.sum(joint_diff_sq[self._amor_upper])
      r_lower = pos_scale * jp.sum(joint_diff_sq[self._amor_lower])
      r_feet_pos = pos_scale * jp.sum(joint_diff_sq[self._amor_feet])

    # Group other rewards into objectives
    def _g(key):
      return rewards.get(key, jp.array(0.0))

    obj = jp.array([
        r_upper,
        r_lower,
        r_feet_pos + _g('feet_slip') + _g('feet_clearance') + _g('feet_height') + _g('feet_air_time'),
        _g('imitation_endeffector'),
        _g('orientation') + _g('lin_vel_z') + _g('ang_vel_xy') + _g('imitation_com') + _g('alive') + _g('termination'),
        _g('imitation_vel') + _g('imitation_com_vel'),
        _g('action_rate') + _g('smoothness_jerk') + _g('torques') + _g('dof_acc') + _g('energy'),
    ])

    return jp.dot(w, obj)

  # DeepMimic imitation rewards.

  def _reward_imitation_pos(
      self, data: mjx.Data, ref_index: jax.Array,
  ) -> jax.Array:
    """DeepMimic position imitation reward function. Penalizes mean squared error of joint differences.
    """
    error = jp.sum(jp.square(data.qpos[7:] - self.ref_data[ref_index][7:self.mjx_model.nq]))

    formulation = self._config.reward_config.formulation
    if formulation == "raw_l2":
      return error  # raw squared error — scale (negative) applied via config
    if formulation == "linear":
      # k=0.005: normalized for ~47 DOF. Clips at error=200 (vs k=0.25 clipping at 4).
      return jp.maximum(0.0, 1.0 - 0.005 * error)
    # DeepMimic: exp(-0.25 * error)
    reward = jp.exp(-0.25 * error)
    return reward

  def _reward_imitation_vel(
      self, data: mjx.Data, ref_index: jax.Array,  # command: jax.Array, in Joystick
  ) -> jax.Array:
    """DeepMimic velocity imitation reward function. Penalizes mean squared error of joint velocities.
    """

    # TODO: add DeepMimic joints weights
    # joint_err_w: [1.0, 0.6, 0.6, 0.4, 0.0, 0.6, 0.4, 0.0, 1.0, 0.6, 0.4, 1.0, 0.6, 0.4]

    # RC4 fix: optionally exclude root 6DOF from velocity comparison
    exclude_root = self._config.reward_config.get('exclude_root_vel', False)
    if exclude_root:
      error = jp.sum(jp.square(data.qvel[6:] - self.ref_data[ref_index][self.mjx_model.nq+6:self.mjx_model.nq+self.mjx_model.nv]))
    else:
      error = jp.sum(jp.square(data.qvel - self.ref_data[ref_index][self.mjx_model.nq:self.mjx_model.nq+self.mjx_model.nv]))

    formulation = self._config.reward_config.formulation
    if formulation == "raw_l2":
      return error  # raw squared error — scale (negative) applied via config
    if formulation == "linear":
      # k=0.001: velocity errors are large (sum of squares ~100-500 over nv DOF)
      return jp.maximum(0.0, 1.0 - 0.001 * error)

    # DeepMimic: exp(-0.01 * error)
    reward = jp.exp(-0.01 * error)

    # reward *= jp.linalg.norm(command) > 0.01  in Joystick
    return reward

  def _reward_imitation_com(
      self, data: mjx.Data, ref_index: jax.Array, initial_ref_index: jax.Array, ref_loop: jax.Array,
  ) -> jax.Array:
    """DeepMimic center of mass imitation reward function. Penalizes mean squared error of the center of mass position.
    """
    ar_cfg = self._config.reward_config.get('anchor_relative', None)
    if ar_cfg is not None and ar_cfg.get('enable', False) and ar_cfg.get('com_track_z_only', True):
      # BeyondMimic: track only Z height — ignore XY world-space drift
      error = jp.square(data.qpos[2] - self.ref_data[ref_index][2])
      return jp.exp(-5.0 * error)

    ref_com = self.ref_data[ref_index][:2] - self.ref_data[initial_ref_index, :2] + ref_loop * (self.ref_data[-1][:2] + self.ref_data[1, :2] - self.ref_data[0][:2])
    if self._config.absolute_root_xy:
      ref_com = self.ref_data[ref_index][:2]  # agent was reset at the reference xy

    # https://github.com/Balint-H/modular-agents/blob/main/modular-agents/core/Runtime/RL%20Signals/Humanoid%20Signals/DeepMimic%20Signals/DeepMimicRewards.cs#L75
    error = jp.sum(jp.square(data.qpos[:2] - ref_com))  # keep z as it is sometime rotated strangely

    formulation = self._config.reward_config.formulation
    if formulation == "raw_l2":
      return error  # raw squared error — scale (negative) applied via config
    if formulation == "linear":
      # COM XY error is small (~0.01-1.0), k=5.0 is fine
      return jp.maximum(0.0, 1.0 - 5.0 * error)

    # DeepMimic: exp(-5.0 * error)
    reward = jp.exp(-5.0 * error)

    return reward

  def _reward_imitation_com_vel(
      self, data: mjx.Data, ref_index: jax.Array,  # command: jax.Array, in Joystick
  ) -> jax.Array:
    """DeepMimic center of mass imitation reward function. Penalizes mean squared error of the center of mass position.
    """
    ar_cfg = self._config.reward_config.get('anchor_relative', None)
    if ar_cfg is not None and ar_cfg.get('enable', False) and ar_cfg.get('com_vel_local_frame', True):
      # BeyondMimic: compare root linear velocity in root-local frame
      root_quat = data.xquat[self._root_body_id]
      local_vel = math.rotate(data.qvel[:3], math.quat_inv(root_quat))
      ref_vel = self.ref_data[ref_index][self.mjx_model.nq:self.mjx_model.nq+3]
      ref_root_quat = self.ref_data[ref_index][3:7]  # wxyz from qpos
      local_ref_vel = math.rotate(ref_vel, math.quat_inv(ref_root_quat))
      error = jp.sum(jp.square(local_vel - local_ref_vel))
      return jp.exp(-1.0 * error)

    error = jp.sum(jp.square(data.qvel[:3] - self.ref_data[ref_index][self.mjx_model.nq:self.mjx_model.nq+3]))  # keep z

    formulation = self._config.reward_config.formulation
    if formulation == "raw_l2":
      return error  # raw squared error — scale (negative) applied via config
    if formulation == "linear":
      # COM vel error is small (~0.1-10), k=1.0 clips at 1.0 — reduce to 0.1
      return jp.maximum(0.0, 1.0 - 0.1 * error)

    # DeepMimic: exp(-1 * error)
    reward = jp.exp(-1.0 * error)

    # reward *= jp.linalg.norm(command) > 0.01  in Joystick
    return reward

  def _reward_imitation_endeffector(
    self, data: mjx.Data, ref_index: jax.Array,
  ) -> jax.Array:
    """DeepMimic end-effector imitation reward function. Penalizes mean squared error of end-effector world positions.
    """
    # Calculate reference maximal coordinates
    # https://github.com/Balint-H/modular-agents/blob/main/modular-agents/core/Runtime/RL%20Signals/Humanoid%20Signals/DeepMimic%20Signals/DeepMimicRewards.cs#L67
    _ref_data = mjx_env.make_data(
        self.mj_model,
        qpos=self.ref_data[ref_index][:self.mjx_model.nq],
        qvel=self.ref_data[ref_index][self.mjx_model.nq:self.mjx_model.nq+self.mjx_model.nv],
        impl=self.mjx_model.impl.value,
        naconmax=self._config.naconmax,
        njmax=self._config.njmax,
    )
    _ref_data = mjx.kinematics(self.mjx_model, _ref_data)

    ref_root_pos = _ref_data.xpos[self._root_body_id]
    root_pos = data.xpos[self._root_body_id]
    ref_root_quat = _ref_data.xquat[self._root_body_id]
    root_quat = data.xquat[self._root_body_id]
    _xquat = data.xquat[self.end_effector_bodies_index]
    _ref_xquat = _ref_data.xquat[self.end_effector_bodies_index]

    ar_cfg = self._config.reward_config.get('anchor_relative', None)
    use_full_anchor = (ar_cfg is not None and ar_cfg.get('enable', False)
                       and ar_cfg.get('ee_full_anchor_relative', True))

    if use_full_anchor:
      # BeyondMimic: full anchor-relative — remove all 3 root rotation axes
      ee_pos = data.xpos[self.end_effector_bodies_index] - root_pos
      ref_ee_pos = _ref_data.xpos[self.end_effector_bodies_index] - ref_root_pos

      # Full rotation difference: q_diff = q_agent * q_ref^-1
      root_quat_diff = math.quat_mul(root_quat, math.quat_inv(ref_root_quat))
      root_quat_diff_inv = math.quat_inv(root_quat_diff)

      # Align agent EE positions/orientations to reference frame
      ee_pos_aligned = jax.vmap(lambda pos: math.rotate(pos, root_quat_diff_inv))(ee_pos)
      xpos_error = ee_pos_aligned - ref_ee_pos

      ee_quat_aligned = jax.vmap(lambda q: math.quat_mul(root_quat_diff_inv, q))(_xquat)
      xrot_error = jax.vmap(math.quat_sub)(ee_quat_aligned, _ref_xquat)
    else:
      # Original: remove root translation + yaw-only rotation offset
      _ref_xpos = _ref_data.xpos[self.end_effector_bodies_index] - (ref_root_pos - root_pos)
      _xpos = data.xpos[self.end_effector_bodies_index]

      root_axis, root_angle = math.quat_to_axis_angle(root_quat)
      ref_axis, ref_angle = math.quat_to_axis_angle(ref_root_quat)

      root_z_angle = root_angle * root_axis[2]
      ref_z_angle = ref_angle * ref_axis[2]
      z_angle_diff = root_z_angle - ref_z_angle
      root_z_quat_diff = math.axis_angle_to_quat(jp.array([0.0, 0.0, 1.0]), z_angle_diff)

      _xpos = jax.vmap(lambda pos: math.rotate(pos, root_z_quat_diff))(_xpos)
      xpos_error = _xpos - _ref_xpos

      _xquat = jax.vmap(lambda quat: math.quat_mul(quat, root_z_quat_diff))(_xquat)
      xrot_error = jax.vmap(math.quat_sub)(_xquat, _ref_xquat)

    error = jp.sum(jp.square(xpos_error)) + 0.1 * jp.sum(jp.square(xrot_error))

    formulation = self._config.reward_config.formulation
    if formulation == "raw_l2":
      return error  # raw squared error — scale (negative) applied via config
    if formulation == "linear":
      # EE error ~0.01-1.0, k=10 clips too aggressively for 4 EE bodies → use k=1.0
      return jp.maximum(0.0, 1.0 - 1.0 * error)

    reward = jp.exp(-10.0 * error)
    return reward

  # Push perturbation.

  def apply_push(self, state: mjx_env.State) -> mjx_env.State:
    state.info["rng"], push1_rng, push2_rng = jax.random.split(
        state.info["rng"], 3
    )
    push_theta = jax.random.uniform(push1_rng, maxval=2 * jp.pi)
    push_magnitude = jax.random.uniform(
        push2_rng,
        minval=self._config.push_config.magnitude_range[0],
        maxval=self._config.push_config.magnitude_range[1],
    )
    push = jp.array([jp.cos(push_theta), jp.sin(push_theta)])
    push *= (
        jp.mod(state.info["push_step"] + 1, state.info["push_interval_steps"])
        == 0
    )
    push *= self._config.push_config.enable
    state.info["push"] = push
    state.info["push_step"] += 1
    qvel = state.data.qvel
    qvel = qvel.at[:2].set(push * push_magnitude + qvel[:2])  # TODO: fix push with root rotation different than 3rd z-axis
    data = state.data.replace(qvel=qvel)
    state = state.replace(data=data)
    return state
