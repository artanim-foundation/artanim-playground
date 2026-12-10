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
"""AMP (Adversarial Motion Priors) training module.

This module extends Brax's PPO training with AMP-style discriminator-based
imitation learning.

Reference implementations:
- AMP: Adversarial Motion Priors (Peng et al., 2021) https://arxiv.org/abs/2104.02180
- amp-rsl-rl: https://github.com/ami-iit/amp-rsl-rl
- MimicKit: https://github.com/xbpeng/MimicKit
"""

from mujoco_playground._src.agents.amp.losses import (
    compute_style_reward,
    compute_style_reward_mimickit,
    discriminator_loss,
    discriminator_loss_mimickit,
    combine_rewards,
)
from mujoco_playground._src.agents.amp.networks import (
    AMPDiscriminator,
    EmpiricalNormalization,
    make_discriminator,
    get_disc_logit_weights,
    get_disc_weights,
    make_ppo_networks_with_dropout,
    make_inference_fn_with_dropout,
)
from mujoco_playground._src.agents.amp.train import train

__all__ = [
    # Networks
    "AMPDiscriminator",
    "EmpiricalNormalization",
    "make_discriminator",
    "get_disc_logit_weights",  # MimicKit
    "get_disc_weights",  # MimicKit
    "make_ppo_networks_with_dropout",  # Policy dropout
    "make_inference_fn_with_dropout",  # Policy dropout
    # Losses
    "compute_style_reward",
    "compute_style_reward_mimickit",  # MimicKit
    "discriminator_loss",
    "discriminator_loss_mimickit",  # MimicKit
    "combine_rewards",
    # Training
    "train",
]
