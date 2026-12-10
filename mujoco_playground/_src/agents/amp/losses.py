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
"""AMP loss functions for style reward and discriminator training.

This module implements:
1. Style reward computation from discriminator logits
2. Discriminator loss with R1 gradient penalty

Reference implementations:
- AMP: Adversarial Motion Priors (Peng et al., 2021) https://arxiv.org/abs/2104.02180
- amp-rsl-rl: https://github.com/ami-iit/amp-rsl-rl
- MimicKit: https://github.com/xbpeng/MimicKit

Two reward formulations are provided:
1. amp-rsl-rl style: r = scale * softplus(D(s,s'))
2. MimicKit style: r = scale * -log(max(1 - sigmoid(D), eps))

Two loss formulations are provided:
1. amp-rsl-rl style: BCE + R1 gradient penalty + logit regularization
2. MimicKit style: BCE + gradient penalty + logit weight reg + weight decay
"""

from typing import Any, Dict, Optional, Tuple

import jax
import jax.numpy as jp

from mujoco_playground._src.agents.amp.networks import (
    AMPDiscriminator,
    get_disc_logit_weights,
    get_disc_weights,
)


def compute_style_reward(
    discriminator: AMPDiscriminator,
    disc_params: Any,
    amp_obs: jax.Array,
    reward_scale: float = 2.0,
    style_one_hot: jax.Array = None,
) -> jax.Array:
  """Compute AMP style reward from discriminator.

  The style reward encourages the policy to produce motions that the
  discriminator classifies as real (from reference data).

  Following amp-rsl-rl formulation:
    r_style = reward_scale * softplus(D(s, s'))

  Args:
    discriminator: Discriminator network module.
    disc_params: Discriminator parameters.
    amp_obs: AMP transition observations, shape (batch, obs_dim * 2).
    reward_scale: Scaling factor for rewards (default 2.0).
    style_one_hot: Optional style conditioning, shape (batch, num_styles).

  Returns:
    Style rewards, shape (batch,).
  """
  logits = discriminator.apply(
      disc_params,
      amp_obs,
      update_stats=False,
      style_one_hot=style_one_hot,
  )

  rewards = reward_scale * jax.nn.softplus(logits)
  return rewards.squeeze(-1)


def compute_style_reward_mimickit(
    discriminator: AMPDiscriminator,
    disc_params: Any,
    amp_obs: jax.Array,
    reward_scale: float = 2.0,
    eps: float = 1e-4,
    style_one_hot: jax.Array = None,
) -> jax.Array:
  """Compute AMP style reward using MimicKit formulation.

  MimicKit uses a different reward formula based on the classic GAN loss:
    r_style = reward_scale * -log(max(1 - sigmoid(D(s,s')), eps))

  This formulation:
  - Returns higher rewards when discriminator thinks motion is real
  - Uses log transform for sharper gradient signal
  - Clips to avoid log(0) numerical issues

  Reference: MimicKit https://github.com/xbpeng/MimicKit
    ```python
    # MimicKit: amp_agent.py::_calc_disc_rewards
    prob = 1 / (1 + torch.exp(-disc_logits))
    disc_r = -torch.log(torch.maximum(1 - prob, torch.tensor(0.0001)))
    disc_r *= self._disc_reward_scale
    ```

  Comparison with amp-rsl-rl formulation:
  - amp-rsl-rl: r = scale * softplus(D) = scale * log(1 + exp(D))
  - MimicKit:   r = scale * -log(max(1 - sigmoid(D), eps))

  The MimicKit formula provides:
  - Stronger gradient signal near the decision boundary (sigmoid ~ 0.5)
  - More aggressive reward scaling for confident discriminator predictions
  - Similar behavior to classic GAN generator loss

  Args:
    discriminator: Discriminator network module.
    disc_params: Discriminator parameters.
    amp_obs: AMP transition observations, shape (batch, obs_dim * 2).
    reward_scale: Scaling factor for rewards (default 2.0).
    eps: Small constant to avoid log(0) (default 1e-4).
    style_one_hot: Optional style conditioning, shape (batch, num_styles).

  Returns:
    Style rewards, shape (batch,).
  """
  logits = discriminator.apply(
      disc_params,
      amp_obs,
      update_stats=False,
      style_one_hot=style_one_hot,
  )

  # MimicKit formula: -log(max(1 - sigmoid(D), eps))
  # prob = sigmoid(logits) = 1 / (1 + exp(-logits))
  prob = jax.nn.sigmoid(logits)
  # Reward = -log(1 - prob), clipped to avoid log(0)
  rewards = -jp.log(jp.maximum(1 - prob, eps))
  rewards = reward_scale * rewards

  # Squeeze to remove last dimension if needed
  return rewards.squeeze(-1)


# =============================================================================
# PREVIOUS IMPLEMENTATION (amp-rsl-rl style) - kept for reference
# =============================================================================
# def compute_style_reward(
#     discriminator: AMPDiscriminator,
#     disc_params: Any,
#     amp_obs: jax.Array,
#     reward_scale: float = 2.0,
# ) -> jax.Array:
#   """Compute AMP style reward from discriminator (amp-rsl-rl formulation).
#
#   Following amp-rsl-rl formulation:
#     r_style = reward_scale * softplus(D(s, s'))
#   """
#   logits = discriminator.apply(disc_params, amp_obs, update_stats=False)
#   rewards = reward_scale * jax.nn.softplus(logits)
#   return rewards.squeeze(-1)
# =============================================================================


def combine_rewards(
    task_reward: jax.Array,
    style_reward: jax.Array,
    task_weight: float = 0.0,
    style_weight: float = 1.0,
) -> jax.Array:
  """Combine task and style rewards.

  For pure AMP (style imitation only): task_weight=0, style_weight=1
  For task+style: adjust weights based on desired trade-off

  Args:
    task_reward: Task reward from environment, shape (batch,).
    style_reward: Style reward from discriminator, shape (batch,).
    task_weight: Weight for task reward.
    style_weight: Weight for style reward.

  Returns:
    Combined reward, shape (batch,).
  """
  return task_weight * task_reward + style_weight * style_reward


def _compute_grad_penalty(
    discriminator: AMPDiscriminator,
    disc_params: Any,
    amp_obs: jax.Array,
    style_one_hot: jax.Array = None,
) -> jax.Array:
  """Compute per-sample gradient norms squared for gradient penalty.

  Shared helper for R1 (expert) and R2 (agent) gradient penalties.

  Returns:
    grad_norm_sq: Per-sample ||∇D||², shape (batch,).
  """
  def disc_sum(params, x, style):
    return jp.sum(discriminator.apply(
        params, x, update_stats=False, style_one_hot=style,
    ))

  grad_fn = jax.grad(disc_sum, argnums=1)

  def single_grad(x, style):
    s = style[None, ...] if style is not None else None
    return grad_fn(disc_params, x[None, ...], s)[0]

  if style_one_hot is not None:
    grads = jax.vmap(single_grad)(amp_obs, style_one_hot)
  else:
    grads = jax.vmap(lambda x: single_grad(x, None))(amp_obs)

  return jp.sum(grads ** 2, axis=-1)


def discriminator_loss(
    discriminator: AMPDiscriminator,
    disc_params: Any,
    agent_amp_obs: jax.Array,
    expert_amp_obs: jax.Array,
    gradient_penalty_weight: float = 10.0,
    logit_regularization: float = 0.05,
    agent_style_one_hot: jax.Array = None,
    expert_style_one_hot: jax.Array = None,
    r2_gradient_penalty_weight: float = 0.0,
    label_smoothing: float = 0.0,
    dropout_rng: jax.Array = None,
) -> Tuple[jax.Array, Dict[str, jax.Array]]:
  """Compute discriminator loss with R1 gradient penalty.

  The discriminator is trained to classify:
  - Agent (policy) transitions as fake (label 0)
  - Expert (reference) transitions as real (label 1)

  Loss components:
  1. Binary cross-entropy on agent samples (should output low/negative logits)
  2. Binary cross-entropy on expert samples (should output high/positive logits)
  3. R1 gradient penalty on expert samples for stability
  4. Optional R2 gradient penalty on agent samples (R3GAN, ADD paper)
  5. Optional label smoothing for expert targets

  Args:
    discriminator: Discriminator network module.
    disc_params: Discriminator parameters.
    agent_amp_obs: Agent transition observations, shape (batch, obs_dim * 2).
    expert_amp_obs: Expert transition observations, shape (batch, obs_dim * 2).
    gradient_penalty_weight: Weight for R1 gradient penalty (expert samples).
    logit_regularization: Small penalty on logit magnitude for stability.
    agent_style_one_hot: Optional style conditioning for agent, shape (batch, num_styles).
    expert_style_one_hot: Optional style conditioning for expert, shape (batch, num_styles).
    r2_gradient_penalty_weight: Weight for R2 gradient penalty (agent samples).
      0.0 = disabled (default). R3GAN recommends ~half of R1 weight.
    label_smoothing: Smoothing for expert labels (0.0 = hard labels, 0.1 = typical).
      Expert target becomes softplus(-(logits - smoothing_offset)) where
      smoothing_offset = log(smooth / (1 - smooth)).

  Returns:
    Tuple of (total_loss, metrics_dict).
  """
  # Dropout kwargs: apply dropout during disc training when RNG is provided
  _apply_kw = {'deterministic': dropout_rng is None}
  if dropout_rng is not None:
    _apply_kw['rngs'] = {'dropout': dropout_rng}

  agent_logits = discriminator.apply(
      disc_params,
      agent_amp_obs,
      update_stats=False,
      style_one_hot=agent_style_one_hot,
      **_apply_kw,
  )
  expert_logits = discriminator.apply(
      disc_params,
      expert_amp_obs,
      update_stats=False,
      style_one_hot=expert_style_one_hot,
      **_apply_kw,
  )

  # BCE with logits, optional label smoothing on expert target
  # Agent (fake, label=0): softplus(x)
  # Expert (real, label=1-eps): softplus(-x + offset) where offset shifts target
  agent_loss = jp.mean(jax.nn.softplus(agent_logits))
  if label_smoothing > 0.0:
    smooth_offset = jp.log(jp.array(label_smoothing / (1.0 - label_smoothing)))
    expert_loss = jp.mean(jax.nn.softplus(-(expert_logits + smooth_offset)))
  else:
    expert_loss = jp.mean(jax.nn.softplus(-expert_logits))
  bce_loss = 0.5 * (agent_loss + expert_loss)

  # R1 gradient penalty on expert samples
  expert_grad_norm_sq = _compute_grad_penalty(
      discriminator, disc_params, expert_amp_obs, expert_style_one_hot)
  r1_penalty = 0.5 * gradient_penalty_weight * jp.mean(expert_grad_norm_sq)

  # R2 gradient penalty on agent samples (R3GAN / ADD paper)
  r2_penalty = jp.array(0.0)
  agent_grad_norm_sq = jp.zeros(1)
  if r2_gradient_penalty_weight > 0.0:
    agent_grad_norm_sq = _compute_grad_penalty(
        discriminator, disc_params, agent_amp_obs, agent_style_one_hot)
    r2_penalty = 0.5 * r2_gradient_penalty_weight * jp.mean(agent_grad_norm_sq)

  # Logit magnitude regularization
  logit_reg = logit_regularization * (
      jp.mean(agent_logits ** 2) + jp.mean(expert_logits ** 2)
  )

  total_loss = bce_loss + r1_penalty + r2_penalty + logit_reg

  agent_acc = jp.mean(agent_logits < 0)
  expert_acc = jp.mean(expert_logits > 0)
  total_acc = 0.5 * (agent_acc + expert_acc)

  metrics = {
      'disc/bce_loss': bce_loss,
      'disc/grad_penalty': r1_penalty,
      'disc/r2_grad_penalty': r2_penalty,
      'disc/logit_reg': logit_reg,
      'disc/total_loss': total_loss,
      'disc/agent_logit_mean': jp.mean(agent_logits),
      'disc/expert_logit_mean': jp.mean(expert_logits),
      'disc/agent_logit_std': jp.std(agent_logits),
      'disc/expert_logit_std': jp.std(expert_logits),
      'disc/agent_acc': agent_acc,
      'disc/expert_acc': expert_acc,
      'disc/total_acc': total_acc,
      'disc/expert_grad_norm_mean': jp.mean(jp.sqrt(expert_grad_norm_sq)),
      'disc/agent_grad_norm_mean': jp.mean(jp.sqrt(agent_grad_norm_sq)),
  }

  return total_loss, metrics


def discriminator_loss_simple(
    discriminator: AMPDiscriminator,
    disc_params: Any,
    agent_amp_obs: jax.Array,
    expert_amp_obs: jax.Array,
) -> Tuple[jax.Array, Dict[str, jax.Array]]:
  """Simplified discriminator loss without gradient penalty.

  Useful for initial debugging or when gradient penalty causes issues.

  Args:
    discriminator: Discriminator network module.
    disc_params: Discriminator parameters.
    agent_amp_obs: Agent transition observations.
    expert_amp_obs: Expert transition observations.

  Returns:
    Tuple of (total_loss, metrics_dict).
  """
  # Forward pass (stats updates handled externally)
  agent_logits = discriminator.apply(
      disc_params, agent_amp_obs, update_stats=False
  )
  expert_logits = discriminator.apply(
      disc_params, expert_amp_obs, update_stats=False
  )

  # BCE loss
  agent_loss = jp.mean(jax.nn.softplus(agent_logits))
  expert_loss = jp.mean(jax.nn.softplus(-expert_logits))
  total_loss = 0.5 * (agent_loss + expert_loss)

  metrics = {
      'disc/total_loss': total_loss,
      'disc/agent_logit_mean': jp.mean(agent_logits),
      'disc/expert_logit_mean': jp.mean(expert_logits),
      'disc/agent_acc': jp.mean(agent_logits < 0),
      'disc/expert_acc': jp.mean(expert_logits > 0),
  }

  return total_loss, metrics


def discriminator_loss_mimickit(
    discriminator: AMPDiscriminator,
    disc_params: Any,
    agent_amp_obs: jax.Array,
    expert_amp_obs: jax.Array,
    gradient_penalty_weight: float = 10.0,
    logit_reg_weight: float = 0.05,
    weight_decay: float = 0.0001,
    agent_style_one_hot: jax.Array = None,
    expert_style_one_hot: jax.Array = None,
    r2_gradient_penalty_weight: float = 0.0,
    label_smoothing: float = 0.0,
    dropout_rng: jax.Array = None,
) -> Tuple[jax.Array, Dict[str, jax.Array]]:
  """Compute discriminator loss using MimicKit formulation.

  MimicKit regularization + optional R2 gradient penalty and label smoothing.

  The full loss is:
    L = 0.5 * (BCE_agent + BCE_expert) + λ_r1 * R1 + λ_r2 * R2
        + λ_logit * ||logit_weights||² + λ_decay * ||all_weights||²

  Args:
    discriminator: Discriminator network module.
    disc_params: Discriminator parameters.
    agent_amp_obs: Agent transition observations, shape (batch, obs_dim * 2).
    expert_amp_obs: Expert transition observations, shape (batch, obs_dim * 2).
    gradient_penalty_weight: Weight for R1 gradient penalty (expert samples).
    logit_reg_weight: Weight for logit layer regularization (MimicKit: disc_logit_reg).
    weight_decay: Weight decay on all discriminator weights (MimicKit: disc_weight_decay).
    agent_style_one_hot: Optional style conditioning for agent, shape (batch, num_styles).
    expert_style_one_hot: Optional style conditioning for expert, shape (batch, num_styles).
    r2_gradient_penalty_weight: Weight for R2 gradient penalty (agent samples).
    label_smoothing: Smoothing for expert labels (0.0 = disabled).
    dropout_rng: Optional RNG key for dropout. None = deterministic (no dropout).

  Returns:
    Tuple of (total_loss, metrics_dict).
  """
  _apply_kw = {'deterministic': dropout_rng is None}
  if dropout_rng is not None:
    _apply_kw['rngs'] = {'dropout': dropout_rng}

  agent_logits = discriminator.apply(
      disc_params,
      agent_amp_obs,
      update_stats=False,
      style_one_hot=agent_style_one_hot,
      **_apply_kw,
  )
  expert_logits = discriminator.apply(
      disc_params,
      expert_amp_obs,
      update_stats=False,
      style_one_hot=expert_style_one_hot,
      **_apply_kw,
  )

  # BCE with optional label smoothing
  agent_loss = jp.mean(jax.nn.softplus(agent_logits))
  if label_smoothing > 0.0:
    smooth_offset = jp.log(jp.array(label_smoothing / (1.0 - label_smoothing)))
    expert_loss = jp.mean(jax.nn.softplus(-(expert_logits + smooth_offset)))
  else:
    expert_loss = jp.mean(jax.nn.softplus(-expert_logits))
  bce_loss = 0.5 * (agent_loss + expert_loss)

  # R1 gradient penalty on expert samples
  expert_grad_norm_sq = _compute_grad_penalty(
      discriminator, disc_params, expert_amp_obs, expert_style_one_hot)
  r1_penalty = 0.5 * gradient_penalty_weight * jp.mean(expert_grad_norm_sq)

  # R2 gradient penalty on agent samples
  r2_penalty = jp.array(0.0)
  agent_grad_norm_sq = jp.zeros(1)
  if r2_gradient_penalty_weight > 0.0:
    agent_grad_norm_sq = _compute_grad_penalty(
        discriminator, disc_params, agent_amp_obs, agent_style_one_hot)
    r2_penalty = 0.5 * r2_gradient_penalty_weight * jp.mean(agent_grad_norm_sq)

  # MimicKit-specific regularization
  logit_weights = get_disc_logit_weights(disc_params)
  logit_reg_loss = logit_reg_weight * jp.sum(logit_weights ** 2)

  all_weights = get_disc_weights(disc_params)
  weight_decay_loss = weight_decay * jp.sum(all_weights ** 2)

  total_loss = bce_loss + r1_penalty + r2_penalty + logit_reg_loss + weight_decay_loss

  agent_acc = jp.mean(agent_logits < 0)
  expert_acc = jp.mean(expert_logits > 0)
  total_acc = 0.5 * (agent_acc + expert_acc)

  metrics = {
      'disc/bce_loss': bce_loss,
      'disc/grad_penalty': r1_penalty,
      'disc/r2_grad_penalty': r2_penalty,
      'disc/logit_reg_loss': logit_reg_loss,
      'disc/weight_decay_loss': weight_decay_loss,
      'disc/total_loss': total_loss,
      'disc/agent_logit_mean': jp.mean(agent_logits),
      'disc/expert_logit_mean': jp.mean(expert_logits),
      'disc/agent_logit_std': jp.std(agent_logits),
      'disc/expert_logit_std': jp.std(expert_logits),
      'disc/agent_acc': agent_acc,
      'disc/expert_acc': expert_acc,
      'disc/total_acc': total_acc,
      'disc/expert_grad_norm_mean': jp.mean(jp.sqrt(expert_grad_norm_sq)),
      'disc/agent_grad_norm_mean': jp.mean(jp.sqrt(agent_grad_norm_sq)),
  }

  return total_loss, metrics


def add_discriminator_loss(
    discriminator: AMPDiscriminator,
    disc_params: Any,
    agent_displacement: jax.Array,
    gradient_penalty_weight: float = 5.0,
    logit_reg_weight: float = 0.05,
    weight_decay: float = 0.0001,
    label_smoothing: float = 0.0,
    expert_noise_std: float = 0.0,
    rng_key: Optional[jax.Array] = None,
) -> Tuple[jax.Array, Dict[str, jax.Array]]:
  """ADD (Adversarial Differential Discriminator) loss.

  The discriminator receives displacement vectors (ref - agent). The only
  positive sample is the zero vector (perfect tracking). Negative samples
  are actual displacement vectors from agent rollouts.

  Gradient penalty is on NEGATIVE samples (agent displacements) because
  the positive sample is always the same zero vector.

  expert_noise_std > 0 adds Gaussian noise to the expert zero vector,
  preventing the discriminator from trivially separating zero from non-zero
  displacements. This combats discriminator saturation.

  Reference: Physics-Based Motion Imitation with Adversarial Differential
             Discriminators (Zhang et al., SIGGRAPH Asia 2025)

  Args:
    discriminator: Discriminator network module.
    disc_params: Discriminator parameters.
    agent_displacement: Agent displacement vectors, shape (batch, obs_dim * 2).
    gradient_penalty_weight: Weight for gradient penalty (on negative samples).
    logit_reg_weight: Weight for logit layer regularization.
    weight_decay: Weight decay on all discriminator weights.
    label_smoothing: Smoothing for positive (zero vector) labels.
    expert_noise_std: Std of Gaussian noise added to expert zero vector.
    rng_key: PRNG key for noise generation (required if expert_noise_std > 0).

  Returns:
    Tuple of (total_loss, metrics_dict).
  """
  zero_vector = jp.zeros_like(agent_displacement)
  if expert_noise_std > 0.0 and rng_key is not None:
    noise = jax.random.normal(rng_key, agent_displacement.shape) * expert_noise_std
    zero_vector = zero_vector + noise

  agent_logits = discriminator.apply(
      disc_params, agent_displacement, update_stats=False)
  expert_logits = discriminator.apply(
      disc_params, zero_vector, update_stats=False)

  # BCE: agent/displacement (fake) → 0, zero vector (real) → 1
  agent_loss = jp.mean(jax.nn.softplus(agent_logits))
  if label_smoothing > 0.0:
    smooth_offset = jp.log(jp.array(label_smoothing / (1.0 - label_smoothing)))
    expert_loss = jp.mean(jax.nn.softplus(-(expert_logits + smooth_offset)))
  else:
    expert_loss = jp.mean(jax.nn.softplus(-expert_logits))
  bce_loss = 0.5 * (agent_loss + expert_loss)

  # Gradient penalty on NEGATIVE (agent displacement) samples
  agent_grad_norm_sq = _compute_grad_penalty(
      discriminator, disc_params, agent_displacement)
  grad_penalty = 0.5 * gradient_penalty_weight * jp.mean(agent_grad_norm_sq)

  # MimicKit-style regularization
  logit_weights = get_disc_logit_weights(disc_params)
  logit_reg_loss = logit_reg_weight * jp.sum(logit_weights ** 2)

  all_weights = get_disc_weights(disc_params)
  weight_decay_loss = weight_decay * jp.sum(all_weights ** 2)

  total_loss = bce_loss + grad_penalty + logit_reg_loss + weight_decay_loss

  agent_acc = jp.mean(agent_logits < 0)
  expert_acc = jp.mean(expert_logits > 0)
  total_acc = 0.5 * (agent_acc + expert_acc)

  metrics = {
      'disc/bce_loss': bce_loss,
      'disc/grad_penalty': grad_penalty,
      'disc/logit_reg_loss': logit_reg_loss,
      'disc/weight_decay_loss': weight_decay_loss,
      'disc/total_loss': total_loss,
      'disc/agent_logit_mean': jp.mean(agent_logits),
      'disc/expert_logit_mean': jp.mean(expert_logits),
      'disc/agent_logit_std': jp.std(agent_logits),
      'disc/expert_logit_std': jp.std(expert_logits),
      'disc/agent_acc': agent_acc,
      'disc/expert_acc': expert_acc,
      'disc/total_acc': total_acc,
      'disc/agent_grad_norm_mean': jp.mean(jp.sqrt(agent_grad_norm_sq)),
      'disc/displacement_norm_mean': jp.mean(jp.linalg.norm(
          agent_displacement, axis=-1)),
  }

  return total_loss, metrics


def contrastive_style_loss(
    features: jax.Array,
    style_labels: jax.Array,
    temperature: float = 0.1,
) -> tuple[jax.Array, dict]:
  """NT-Xent (InfoNCE) contrastive loss on discriminator features.

  Pulls features from same-style motions together, pushes different-style apart.
  Used alongside standard disc BCE loss for style-aware AMP training.

  Args:
    features: (B, D) penultimate-layer features from discriminator
    style_labels: (B,) integer style/motion IDs
    temperature: softmax temperature (lower = sharper separation)

  Returns:
    (loss, metrics) where loss is mean NT-Xent over all anchors
  """
  features_norm = features / (jp.linalg.norm(features, axis=-1, keepdims=True) + 1e-8)
  # (B, B) cosine similarity matrix
  sim_matrix = features_norm @ features_norm.T / temperature

  # Positive mask: same style, different sample (exclude self-pairs)
  labels_eq = style_labels[:, None] == style_labels[None, :]  # (B, B)
  self_mask = ~jp.eye(len(style_labels), dtype=bool)
  pos_mask = labels_eq & self_mask  # same style, not self

  # Log-sum-exp over all non-self entries (denominator)
  # Subtract max for numerical stability
  logits_max = jp.max(sim_matrix * self_mask, axis=-1, keepdims=True)
  logits_stable = (sim_matrix - logits_max) * self_mask
  log_sum_exp = jp.log(jp.sum(jp.exp(logits_stable) * self_mask, axis=-1) + 1e-8)

  # Mean of positive similarities per anchor
  pos_sim = jp.sum(sim_matrix * pos_mask, axis=-1)
  num_pos = jp.maximum(jp.sum(pos_mask, axis=-1), 1.0)
  mean_pos_sim = pos_sim / num_pos

  # NT-Xent: -log(exp(pos) / sum(exp(all))) = -pos + log_sum_exp
  per_anchor_loss = -mean_pos_sim + logits_max.squeeze(-1) + log_sum_exp

  # Only compute loss for anchors that have at least one positive
  has_pos = jp.sum(pos_mask, axis=-1) > 0
  loss = jp.sum(per_anchor_loss * has_pos) / jp.maximum(jp.sum(has_pos), 1.0)

  metrics = {
      'contrastive/loss': loss,
      'contrastive/mean_pos_sim': jp.mean(mean_pos_sim),
      'contrastive/temperature': temperature,
      'contrastive/num_styles_in_batch': jp.float32(
          len(jp.unique(style_labels, size=style_labels.shape[0], fill_value=-1))
      ),
  }

  return loss, metrics
