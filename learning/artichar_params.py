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
"""PPO hyperparameters for the Artichar envs, on top of upstream's G1 defaults."""

from typing import Optional

from ml_collections import config_dict

from mujoco_playground.config import locomotion_params


def brax_ppo_config(
    env_name: str, impl: Optional[str] = None
) -> config_dict.ConfigDict:
  """Returns the G1 Joystick PPO config, with longer training for DeepMimic."""
  rl_config = locomotion_params.brax_ppo_config("G1JoystickFlatTerrain", impl)
  if env_name == "ArticharDeepMimicImitationFlatTerrain":
    rl_config.num_timesteps = 300_000_000
    rl_config.num_evals = 10
  return rl_config
