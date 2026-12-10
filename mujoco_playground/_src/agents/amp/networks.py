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
"""AMP network architectures: discriminator + policy dropout.

Discriminator: MLP for AMP training — classifies (s, s') transitions as
real (reference) or fake (policy).

Policy dropout: Optional dropout-enabled MLP for the PPO policy network.
Limits policy capacity to prevent co-adaptation with the discriminator,
helping adversarial balance. Applied during rollouts only (not loss computation);
PPO's importance sampling handles the mild off-policy mismatch.

Reference implementations:
- AMP: Adversarial Motion Priors (Peng et al., 2021) https://arxiv.org/abs/2104.02180
- amp-rsl-rl: https://github.com/ami-iit/amp-rsl-rl
- MimicKit: https://github.com/xbpeng/MimicKit (weight access methods, logit initialization)
"""

from typing import Any, Callable, Mapping, Sequence, Tuple

import flax.linen as nn
import jax
import jax.numpy as jp


class EmpiricalNormalization(nn.Module):
  """Running mean/std normalization for AMP observations.

  This module maintains running statistics and normalizes inputs to have
  approximately zero mean and unit variance. Unlike BatchNorm, it has no
  learnable parameters.

  This helps stabilize discriminator training when motion features have
  different scales (e.g., positions in meters vs velocities in rad/s).

  Attributes:
    eps: Small constant for numerical stability.
    momentum: Momentum for running average updates (0.99 = slow update).
  """
  eps: float = 1e-5
  momentum: float = 0.99

  @nn.compact
  def __call__(
      self,
      x: jax.Array,
      update_stats: bool = True,
  ) -> jax.Array:
    """Normalize input using running statistics.

    Args:
      x: Input array, shape (..., features).
      update_stats: Whether to update running statistics.

    Returns:
      Normalized array with same shape as input.
    """
    feature_dim = x.shape[-1]

    # Initialize running statistics as mutable variables
    running_mean = self.variable(
        'stats', 'mean',
        lambda: jp.zeros(feature_dim)
    )
    running_var = self.variable(
        'stats', 'var',
        lambda: jp.ones(feature_dim)
    )
    count = self.variable(
        'stats', 'count',
        lambda: jp.array(0.0)
    )

    if update_stats:
      # Compute batch statistics
      batch_mean = jp.mean(x, axis=tuple(range(x.ndim - 1)))
      batch_var = jp.var(x, axis=tuple(range(x.ndim - 1)))
      batch_count = jp.prod(jp.array(x.shape[:-1]))

      # Update running statistics with momentum
      # Welford's online algorithm for combining means and variances
      new_count = count.value + batch_count
      delta = batch_mean - running_mean.value

      new_mean = running_mean.value + delta * batch_count / jp.maximum(new_count, 1.0)
      new_var = (
          (running_var.value * count.value + batch_var * batch_count) /
          jp.maximum(new_count, 1.0)
      )

      # Alternatively, use exponential moving average (simpler)
      # new_mean = self.momentum * running_mean.value + (1 - self.momentum) * batch_mean
      # new_var = self.momentum * running_var.value + (1 - self.momentum) * batch_var

      running_mean.value = new_mean
      running_var.value = new_var
      count.value = new_count

    # Normalize
    normalized = (x - running_mean.value) / jp.sqrt(running_var.value + self.eps)
    return normalized


class DiffNormalizer(nn.Module):
  """Mean-abs normalization for displacement-based (ADD) discriminator.

  For ADD, the positive sample is always the zero vector. Standard mean/std
  normalization (EmpiricalNormalization) is unstable because the mean is
  driven toward zero by the mix of displacements and zeros, making variance
  estimation noisy.

  Instead, normalize by running mean absolute value:
    normalized = (x - running_mean) / max(running_mean_abs, eps)

  Reference: MimicKit DiffNormalizer (Zhang et al., 2025)
  """
  eps: float = 1e-5

  @nn.compact
  def __call__(self, x: jax.Array, update_stats: bool = True) -> jax.Array:
    feature_dim = x.shape[-1]

    running_mean = self.variable(
        'stats', 'mean', lambda: jp.zeros(feature_dim))
    running_mean_abs = self.variable(
        'stats', 'mean_abs', lambda: jp.ones(feature_dim))
    count = self.variable(
        'stats', 'count', lambda: jp.array(0.0))

    if update_stats:
      batch_mean = jp.mean(x, axis=tuple(range(x.ndim - 1)))
      batch_mean_abs = jp.mean(jp.abs(x), axis=tuple(range(x.ndim - 1)))
      batch_count = jp.prod(jp.array(x.shape[:-1]))

      new_count = count.value + batch_count
      delta = batch_mean - running_mean.value
      new_mean = running_mean.value + delta * batch_count / jp.maximum(new_count, 1.0)
      delta_abs = batch_mean_abs - running_mean_abs.value
      new_mean_abs = running_mean_abs.value + delta_abs * batch_count / jp.maximum(new_count, 1.0)

      running_mean.value = new_mean
      running_mean_abs.value = new_mean_abs
      count.value = new_count

    return (x - running_mean.value) / jp.maximum(running_mean_abs.value, self.eps)


class AMPDiscriminator(nn.Module):
  """Discriminator network for AMP.

  The discriminator takes concatenated state transitions (s, s') as input
  and outputs a single logit. Positive logits indicate the discriminator
  thinks the motion is real (from reference data), negative logits indicate
  fake (from policy).

  Architecture:
    - Optional empirical normalization on inputs
    - MLP with ReLU activations
    - Single output logit (no sigmoid - we use logits directly)

  Attributes:
    hidden_dims: Sizes of hidden layers.
    normalize_input: Whether to apply empirical normalization.
    activation: Activation function (default: ReLU).
    init_output_scale: Scale for logit layer initialization (MimicKit).

  Reference: MimicKit uses init_output_scale=1.0 for uniform initialization
  of the logit layer weights: uniform(-init_output_scale, init_output_scale).
  """
  hidden_dims: Sequence[int] = (1024, 512)
  normalize_input: bool = True
  activation: str = 'relu'
  # MimicKit: Custom initialization scale for output logit layer
  init_output_scale: float = 1.0
  # Style conditioning: 0 = unconditional (backward compatible)
  num_styles: int = 0
  # Dropout rate applied after each hidden layer (0.0 = off)
  dropout_rate: float = 0.0
  # ADD: use DiffNormalizer (mean-abs) instead of EmpiricalNormalization (mean/std)
  use_diff_normalizer: bool = False

  def get_activation(self):
    """Get activation function by name."""
    activations = {
        'relu': nn.relu,
        'elu': nn.elu,
        'tanh': jp.tanh,
        'silu': nn.silu,
        'gelu': nn.gelu,
    }
    return activations.get(self.activation, nn.relu)

  @nn.compact
  def __call__(
      self,
      amp_obs: jax.Array,
      update_stats: bool = True,
      style_one_hot: jax.Array = None,
      deterministic: bool = True,
      return_features: bool = False,
  ) -> jax.Array:
    """Forward pass through discriminator.

    Args:
      amp_obs: AMP transition observations (s, s'), shape (..., obs_dim * 2).
      update_stats: Whether to update normalization statistics.
      style_one_hot: Optional style conditioning vector, shape (..., num_styles).
        When provided, concatenated with amp_obs before the MLP trunk.
      deterministic: If True, disable dropout (eval mode). If False, apply dropout (train mode).
      return_features: If True, return (logit, penultimate_features) tuple.

    Returns:
      Logit values, shape (..., 1). If return_features=True, returns (logit, features).
    """
    x = amp_obs
    act_fn = self.get_activation()

    # Optional input normalization (applied to amp_obs only, not style)
    if self.normalize_input:
      num_frames = max(len(self.hidden_dims), 2)  # Assume at least 2 frames
      # For multi-frame inputs, normalize each frame's obs independently
      # For simplicity, split into first half / second half (works for 2-frame;
      # for N-frame the normalization is approximate but empirically fine)
      obs_dim = x.shape[-1] // 2
      s = x[..., :obs_dim]
      s_next = x[..., obs_dim:]

      NormClass = DiffNormalizer if self.use_diff_normalizer else EmpiricalNormalization
      s = NormClass(name='norm_s')(s, update_stats)
      s_next = NormClass(name='norm_s_next')(s_next, update_stats)

      x = jp.concatenate([s, s_next], axis=-1)

    # Append style conditioning if provided
    if self.num_styles > 0 and style_one_hot is not None:
      x = jp.concatenate([x, style_one_hot], axis=-1)

    # MLP trunk with optional dropout
    for i, dim in enumerate(self.hidden_dims):
      x = nn.Dense(dim, name=f'trunk_{i}')(x)
      x = act_fn(x)
      if self.dropout_rate > 0.0:
        x = nn.Dropout(rate=self.dropout_rate, deterministic=deterministic)(x)

    features = x  # Penultimate layer features (before logit head)

    # Output logit (single scalar per sample)
    logit = nn.Dense(
        1,
        name='head',
        kernel_init=nn.initializers.uniform(scale=self.init_output_scale),
        bias_init=nn.initializers.zeros,
    )(x)

    if return_features:
      return logit, features
    return logit


# =============================================================================
# Weight access utilities for regularization (from MimicKit)
# =============================================================================
# MimicKit provides explicit methods to access discriminator weights for
# regularization. In Flax, we access params directly. These utilities help
# extract specific weights from the params dict.


def get_disc_logit_weights(params: Any) -> jax.Array:
  """Get discriminator logit layer weights for regularization.

  MimicKit applies separate logit regularization:
    disc_logit_loss = disc_logit_reg * sum(logit_weights^2)

  This penalizes large weights in the final classification layer,
  preventing overconfident discriminator predictions.

  Args:
    params: Discriminator parameters dict.

  Returns:
    Flattened logit layer weights.
  """
  # Access head (logit) layer kernel
  # Flax params structure: {'params': {'head': {'kernel': ..., 'bias': ...}}}
  head_params = params.get('params', params).get('head', {})
  kernel = head_params.get('kernel', jp.array([]))
  return jp.ravel(kernel)


def get_disc_weights(params: Any) -> jax.Array:
  """Get all discriminator weights for weight decay.

  MimicKit applies weight decay on all discriminator parameters:
    disc_weight_decay_loss = disc_weight_decay * sum(all_weights^2)

  This is standard L2 regularization to prevent overfitting.

  Args:
    params: Discriminator parameters dict.

  Returns:
    Flattened array of all discriminator weights (excluding biases).
  """
  weights = []
  params_dict = params.get('params', params)

  # Collect trunk layer weights
  for key, value in params_dict.items():
    if key.startswith('trunk_') or key == 'head':
      if isinstance(value, dict) and 'kernel' in value:
        weights.append(jp.ravel(value['kernel']))

  if weights:
    return jp.concatenate(weights)
  return jp.array([])


def make_discriminator(
    input_dim: int,
    hidden_dims: Sequence[int] = (1024, 512),
    normalize_input: bool = True,
    activation: str = 'relu',
    num_styles: int = 0,
    dropout_rate: float = 0.0,
    use_diff_normalizer: bool = False,
) -> Tuple[AMPDiscriminator, Any]:
  """Factory function to create and initialize discriminator.

  Args:
    input_dim: Dimension of input (2 * amp_obs_dim for transitions).
    hidden_dims: Sizes of hidden layers.
    normalize_input: Whether to use input normalization.
    activation: Activation function name.
    num_styles: Number of style classes for conditional discriminator (0=unconditional).
    dropout_rate: Dropout rate after each hidden layer (0.0 = off).
    use_diff_normalizer: Use mean-abs normalization (DiffNormalizer) for ADD mode.

  Returns:
    Tuple of (discriminator module, initial parameters).
  """
  discriminator = AMPDiscriminator(
      hidden_dims=hidden_dims,
      normalize_input=normalize_input,
      activation=activation,
      num_styles=num_styles,
      dropout_rate=dropout_rate,
      use_diff_normalizer=use_diff_normalizer,
  )

  # Initialize with dummy input (deterministic=True for init, no dropout RNG needed)
  rng = jax.random.PRNGKey(0)
  dummy_input = jp.zeros((1, input_dim))
  dummy_style = jp.zeros((1, num_styles)) if num_styles > 0 else None
  variables = discriminator.init(
      rng, dummy_input, update_stats=False, style_one_hot=dummy_style,
      deterministic=True,
  )

  return discriminator, variables


def init_discriminator_params(
    discriminator: AMPDiscriminator,
    input_dim: int,
    rng: jax.Array,
) -> Any:
  """Initialize discriminator parameters.

  Args:
    discriminator: Discriminator module.
    input_dim: Dimension of input.
    rng: Random key for initialization.

  Returns:
    Initial parameters and state.
  """
  dummy_input = jp.zeros((1, input_dim))
  variables = discriminator.init(rng, dummy_input, update_stats=False)
  return variables


# =============================================================================
# Policy dropout: drop-in replacement for Brax's PPO network factory
# =============================================================================
# When policy_dropout_rate > 0, replaces Brax's MLP with a dropout-enabled
# variant. Dropout is applied during rollouts (stochastic exploration/
# regularization) but NOT during loss computation — PPO's importance sampling
# (ρ = π_new/π_old with clipping) handles the mild distribution mismatch.
# At inference/ONNX export time, dropout is disabled (deterministic=True).


class MLPWithDropout(nn.Module):
  """Brax-compatible MLP with dropout between hidden layers.

  Drop-in replacement for brax.training.networks.MLP when dropout is needed.
  When dropout_rate=0.0, behavior is identical to the original MLP.

  Attributes:
    layer_sizes: Sizes of each layer including output.
    activation: Activation function applied after each hidden layer.
    dropout_rate: Dropout probability (0.0 = off).
    kernel_init: Kernel initializer for Dense layers.
  """
  layer_sizes: Sequence[int] = (256, 256)
  activation: Callable = nn.silu
  dropout_rate: float = 0.0
  kernel_init: Callable = nn.initializers.lecun_uniform()

  @nn.compact
  def __call__(self, data: jax.Array, *, deterministic: bool = True):
    hidden = data
    for i, size in enumerate(self.layer_sizes):
      hidden = nn.Dense(
          size, name=f'hidden_{i}', kernel_init=self.kernel_init,
      )(hidden)
      if i != len(self.layer_sizes) - 1:
        hidden = self.activation(hidden)
        if self.dropout_rate > 0.0:
          hidden = nn.Dropout(
              rate=self.dropout_rate, deterministic=deterministic,
          )(hidden)
    return hidden


def make_ppo_networks_with_dropout(
    observation_size: int,
    action_size: int,
    preprocess_observations_fn: Callable = None,
    policy_hidden_layer_sizes: Sequence[int] = (512, 256, 256),
    value_hidden_layer_sizes: Sequence[int] = (512, 256, 256),
    activation: Callable = nn.silu,
    policy_dropout_rate: float = 0.1,
):
  """Create PPO networks with dropout on the policy MLP.

  Returns standard Brax PPONetworks. The policy_network.apply accepts an
  optional dropout_rng kwarg — when provided, dropout is active (training
  rollouts). When omitted, dropout is off (loss computation, inference).

  Args:
    observation_size: Size of observation vector.
    action_size: Size of action vector.
    preprocess_observations_fn: Observation preprocessor (e.g. normalize).
    policy_hidden_layer_sizes: Policy MLP hidden sizes.
    value_hidden_layer_sizes: Value MLP hidden sizes.
    activation: Activation function.
    policy_dropout_rate: Dropout rate for policy hidden layers.

  Returns:
    PPONetworks with dropout-capable policy.
  """
  from brax.training import distribution, networks, types
  from brax.training.agents.ppo import networks as ppo_networks

  if preprocess_observations_fn is None:
    preprocess_observations_fn = types.identity_observation_preprocessor

  # Action distribution (match Brax default: tanh_normal)
  parametric_action_distribution = distribution.NormalTanhDistribution(
      event_size=action_size,
  )
  param_size = parametric_action_distribution.param_size

  # Policy MLP with dropout
  policy_module = MLPWithDropout(
      layer_sizes=list(policy_hidden_layer_sizes) + [param_size],
      activation=activation,
      dropout_rate=policy_dropout_rate,
  )

  # Value MLP without dropout (value function should be stable)
  value_module = networks.MLP(
      layer_sizes=list(value_hidden_layer_sizes) + [1],
      activation=activation,
  )

  # Brax passes obs_size as int, tuple (191,), or dict {'state': (191,)}
  if isinstance(observation_size, Mapping):
    obs_size = observation_size['state']
  else:
    obs_size = observation_size
  if isinstance(obs_size, tuple):
    obs_size = obs_size[0]
  dummy_obs = jp.zeros((1, obs_size))

  # Policy apply: dropout_rng kwarg controls training vs inference mode.
  # Brax's loss function calls apply(proc, params, obs) — no dropout_rng,
  # so dropout is off during gradient computation. This is intentional:
  # PPO's importance sampling handles the rollout/loss distribution mismatch.
  def _preprocess(obs, processor_params):
    """Normalize obs. Handles both plain arrays and Brax dict-wrapped obs."""
    processed = preprocess_observations_fn(obs, processor_params)
    # Brax wraps obs as {'state': array} — extract the flat array for our MLP
    if isinstance(processed, Mapping):
      return processed['state']
    return processed

  def policy_apply(processor_params, policy_params, obs, *, dropout_rng=None):
    obs = _preprocess(obs, processor_params)
    if dropout_rng is not None:
      return policy_module.apply(
          policy_params, obs, deterministic=False,
          rngs={'dropout': dropout_rng},
      )
    return policy_module.apply(policy_params, obs, deterministic=True)

  def value_apply(processor_params, value_params, obs):
    obs = _preprocess(obs, processor_params)
    return jp.squeeze(value_module.apply(value_params, obs), axis=-1)

  policy_network = networks.FeedForwardNetwork(
      init=lambda key: policy_module.init(
          key, dummy_obs, deterministic=True,
      ),
      apply=policy_apply,
  )
  value_network = networks.FeedForwardNetwork(
      init=lambda key: value_module.init(key, dummy_obs),
      apply=value_apply,
  )

  return ppo_networks.PPONetworks(
      policy_network=policy_network,
      value_network=value_network,
      parametric_action_distribution=parametric_action_distribution,
  )


def make_inference_fn_with_dropout(
    ppo_networks_obj,
    policy_dropout_rate: float = 0.0,
):
  """Create inference function that applies dropout during training rollouts.

  During deterministic inference (eval, ONNX export), dropout is disabled.
  During stochastic rollouts, a dropout key is split from key_sample.

  Args:
    ppo_networks_obj: PPONetworks from make_ppo_networks_with_dropout.
    policy_dropout_rate: Dropout rate (must match network construction).

  Returns:
    make_policy function compatible with Brax's training loop.
  """
  def make_policy(params, deterministic=False):
    policy_network = ppo_networks_obj.policy_network
    parametric_action_distribution = (
        ppo_networks_obj.parametric_action_distribution
    )

    def policy(observations, key_sample):
      param_subset = (params[0], params[1])

      # Split key for dropout during training rollouts
      if not deterministic and policy_dropout_rate > 0.0:
        key_sample, dropout_key = jax.random.split(key_sample)
        logits = policy_network.apply(
            *param_subset, observations, dropout_rng=dropout_key,
        )
      else:
        logits = policy_network.apply(*param_subset, observations)

      if deterministic:
        return parametric_action_distribution.mode(logits), {}

      raw_actions = (
          parametric_action_distribution.sample_no_postprocessing(
              logits, key_sample,
          )
      )
      log_prob = parametric_action_distribution.log_prob(
          logits, raw_actions,
      )
      postprocessed_actions = (
          parametric_action_distribution.postprocess(raw_actions)
      )
      return postprocessed_actions, {
          'log_prob': log_prob,
          'raw_action': raw_actions,
          'distribution_params': logits,
      }

    return policy
  return make_policy
