# mujoco_playground/mujoco_playground/_src/locomotion/g1/g1_constants.py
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
"""Constants for Artichar."""

from etils import epath

from mujoco_playground._src import mjx_env

ROOT_PATH = mjx_env.ROOT_PATH / "locomotion" / "artichar"  # or epath.Path(__file__).parent
FEET_ONLY_FLAT_TERRAIN_XML = (
    ROOT_PATH / "xmls" / "scene_mjx_feetonly_flat_terrain.xml"  # TODO: swap back to scene_mjx_feetonly_flat_terrain.xml 
    # ROOT_PATH / "xmls" / "G1-scene_mjx_feetonly_flat_terrain.xml"  # TODO: swap back to scene_mjx_feetonly_flat_terrain.xml 
)


def task_to_xml(task_name: str) -> epath.Path:
  return {
      "flat_terrain": FEET_ONLY_FLAT_TERRAIN_XML,
  }[task_name]


FEET_SITES = [
    "lfoot",
    "rfoot",
]

HAND_SITES = [
    "lhand",
    "rhand",
]

LEFT_FEET_GEOMS = ["lfoot"]
RIGHT_FEET_GEOMS = ["rfoot"]
FEET_GEOMS = LEFT_FEET_GEOMS + RIGHT_FEET_GEOMS

# ROOT_BODY = "root"  # G1: torso_link
ROOT_SITE = "root"  # Artichar dim: 0, G1: 16
# TORSO_BODY = "MM.Spine2"  # thorax, G1: torso_link
# TORSO_BODY_ID = 12  # Artichar dim: 12,G1: 16
# TORSO_BODY_ID = 14  # Artichar full: 14
# TORSO_BODY_ID = 4  # Artichar MM FBX

GRAVITY_SENSOR = "upvector"  # G1: upvector_pelvis
GLOBAL_LINVEL_SENSOR = "global_linvel"  # G1: global_linvel_pelvis
GLOBAL_ANGVEL_SENSOR = "global_angvel"  # G1: global_angvel_pelvis
LOCAL_LINVEL_SENSOR = "local_linvel"  # G1: local_linvel_pelvis
ACCELEROMETER_SENSOR = "accelerometer"  # G1: accelerometer_pelvis
GYRO_SENSOR = "gyro"  # G1: gyro_pelvis

RESTRICTED_JOINT_RANGE = (  # TODO: tune Artichar restricted_joint_range
    (0., 2.40000051),  # Got current values from actuator_ctrlrange
    (0., 2.40000051),
    (0., 2.40000051),
    (-0.00872665, 2.96705973),
    (-1.22172995, 0.34906602),
    (-0.78539799, 0.79999994),
    (0., 2.40000051),
    (0., 2.40000051),
    (0., 2.40000051),
    (-0.00872665, 2.96705973),
    (-0.34906602, 1.22172995),
    (-0.87266498, 0.79999994),
    (-0.34906602, 0.34906602),
    (-0.34906602, 0.17453293),
    (0., 2.09440034),
    (0., 2.09440034),
    (0., 2.09440034),
    (-0.17453293, 2.96705973),
    (-0.34906602, 0.34906602),
    (-0.17453293, 0.34906602),
    (0., 2.09440034),
    (0., 2.09440034),
    (0., 2.09440034),
    (-0.17453293, 2.96705973),
)

# randomize.py — these are only used as fallbacks;
# domain_randomize() now reads from model.nv / model.nq directly.
DOF = 31 - 6  # Artanim dim (legacy)
QPOS = 35 - 7  # Artanim dim (legacy)
