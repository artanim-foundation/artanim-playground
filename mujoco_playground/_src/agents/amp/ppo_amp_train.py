# Copyright 2025 The Brax Authors.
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
"""PPO + AMP training: Brax PPO with Adversarial Motion Prior discriminator.

Forked from brax.training.agents.ppo.train with minimal AMP-specific additions.
All AMP changes are marked with [AMP] comments.

Key differences from vanilla PPO:
1. TrainingState includes discriminator params + optimizer state
2. training_step computes style rewards from discriminator after rollout collection
3. training_step trains discriminator on agent vs expert observations
4. Expert dataset and discriminator are captured in closures (JIT-compatible)
"""

import functools
import time
from typing import Any, Callable, Dict, Optional, Sequence, Tuple, Union

from absl import logging
from brax import base
from brax import envs
from brax.training import acting
from brax.training import gradients
from brax.training import logger as metric_logger
from brax.training import pmap
from brax.training import types
from brax.training.acme import running_statistics
from brax.training.acme import specs
from brax.training.agents.ppo import checkpoint
from brax.training.agents.ppo import losses as ppo_losses
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.agents.ppo import optimizer as ppo_optimizer
from brax.training.agents.ppo.train import (
    _maybe_wrap_env,
    _random_translate_pixels,
    _remove_pixels,
    _strip_weak_type,
    _unpmap,
)
from brax.training.types import Params
from brax.training.types import PRNGKey
import flax
import jax
import jax.numpy as jnp
import numpy as np
import optax

from mujoco_playground._src.agents.amp import losses as amp_losses
from mujoco_playground._src.agents.amp import networks as amp_networks
from mujoco_playground._src.locomotion.artichar import amp_dataset as amp_dataset_module

InferenceParams = Tuple[running_statistics.NestedMeanStd, Params]
Metrics = types.Metrics

_PMAP_AXIS_NAME = 'i'


# [AMP] Extended TrainingState with discriminator parameters
@flax.struct.dataclass
class TrainingState:
  """Contains training state for the learner with AMP discriminator."""
  optimizer_state: optax.OptState
  params: ppo_losses.PPONetworkParams
  normalizer_params: running_statistics.RunningStatisticsState
  env_steps: types.UInt64
  disc_params: Any       # [AMP] Discriminator network params (frozen dict)
  disc_opt_state: Any    # [AMP] Discriminator optimizer state


def train(
    environment: envs.Env,
    num_timesteps: int,
    max_devices_per_host: Optional[int] = None,
    # high-level control flow
    wrap_env: bool = True,
    madrona_backend: bool = False,
    augment_pixels: bool = False,
    # environment wrapper
    num_envs: int = 1,
    episode_length: Optional[int] = None,
    action_repeat: int = 1,
    wrap_env_fn: Optional[Callable[[Any], Any]] = None,
    randomization_fn: Optional[
        Callable[[base.System, jnp.ndarray], Tuple[base.System, base.System]]
    ] = None,
    # ppo params
    learning_rate: float = 1e-4,
    entropy_cost: float = 1e-4,
    discounting: float = 0.9,
    unroll_length: int = 10,
    batch_size: int = 32,
    num_minibatches: int = 16,
    num_updates_per_batch: int = 2,
    num_resets_per_eval: int = 0,
    normalize_observations: bool = False,
    normalize_observations_std_eps: float = 0.0,
    normalize_observations_mode: str = "welford",
    reward_scaling: float = 1.0,
    clipping_epsilon: float = 0.3,
    clipping_epsilon_value: float | None = None,
    gae_lambda: float = 0.95,
    max_grad_norm: Optional[float] = None,
    normalize_advantage: bool = True,
    vf_loss_coefficient: float = 0.5,
    bootstrap_on_timeout: bool = False,
    desired_kl: float = 0.01,
    learning_rate_schedule: Optional[
        Union[str, ppo_optimizer.LRSchedule]
    ] = None,
    network_factory: types.NetworkFactory[
        ppo_networks.PPONetworks
    ] = ppo_networks.make_ppo_networks,
    seed: int = 0,
    use_pmap_on_reset: bool = True,
    # eval
    num_evals: int = 1,
    eval_env: Optional[envs.Env] = None,
    num_eval_envs: int = 128,
    deterministic_eval: bool = False,
    # training metrics
    log_training_metrics: bool = False,
    training_metrics_steps: Optional[int] = None,
    # callbacks
    progress_fn: Callable[[int, Metrics], None] = lambda *args: None,
    policy_params_fn: Callable[..., None] = lambda *args: None,
    # checkpointing
    save_checkpoint_path: Optional[str] = None,
    restore_checkpoint_path: Optional[str] = None,
    restore_params: Optional[Any] = None,
    restore_value_fn: bool = True,
    run_evals: bool = True,
    # [AMP] AMP-specific parameters
    discriminator: Optional[amp_networks.AMPDiscriminator] = None,
    disc_init_params: Optional[Any] = None,
    disc_learning_rate: float = 1e-4,
    disc_max_grad_norm: float = 1.0,
    expert_dataset: Optional[amp_dataset_module.AMPDataset] = None,
    amp_transition_dim: int = 0,
    style_reward_scale: float = 2.0,
    task_reward_weight: float = 0.0,
    style_reward_weight: float = 1.0,
    gradient_penalty_weight: float = 10.0,
    logit_regularization: float = 0.05,
    use_mimickit_reward: bool = False,
    use_mimickit_loss: bool = False,
    disc_logit_reg: float = 0.0,
    disc_weight_decay: float = 0.0,
    # [AMP] R2 gradient penalty on agent samples (R3GAN / ADD paper)
    r2_gradient_penalty_weight: float = 0.0,
    # [AMP] Label smoothing for expert targets (prevents overconfident disc)
    label_smoothing: float = 0.0,
    # [AMP] Discriminator Adam beta1 (R3GAN: 0.0 removes momentum oscillation)
    disc_adam_b1: float = 0.9,
    # [AMP] Style conditioning (CAMP-lite)
    num_styles: int = 0,
    # [AMP] Contrastive style loss weight (NT-Xent on disc features)
    contrastive_weight: float = 0.0,
    contrastive_temperature: float = 0.1,
    # [ADD] Adversarial Differential Discriminator mode
    use_add: bool = False,
    # [ADD] Noise on expert zero vector to prevent disc saturation
    add_expert_noise_std: float = 0.0,
    # [AMP] Expert reference noise for temporal aliasing robustness
    ref_noise_std: float = 0.0,
    # [AMP] Multi-frame discriminator (ProtoMotions-style). 2 = original AMP.
    disc_history_frames: int = 2,
    # [AMP] Dilated history offsets (ProtoMotions-style). Overrides disc_history_frames.
    # E.g. [1, 2, 4, 8, 16] → disc sees [obs(t), obs(t-1), obs(t-2), obs(t-4), obs(t-8), obs(t-16)]
    disc_history_steps: list = None,
    # [AMP] Dropout rate for discriminator (limits disc power, prevents adversarial overfitting)
    disc_dropout_rate: float = 0.0,
    # [AMP] Dropout rate for policy network (limits policy capacity, applied during rollouts only)
    policy_dropout_rate: float = 0.0,
):
  """PPO + AMP training.

  Extends Brax PPO with adversarial motion prior discriminator training.
  The discriminator computes style rewards that replace/supplement task rewards.

  AMP-specific args:
    discriminator: Flax discriminator module.
    disc_init_params: Initial discriminator parameters (from .init()).
    disc_learning_rate: Discriminator learning rate.
    disc_max_grad_norm: Discriminator gradient clipping norm.
    expert_dataset: AMPDataset with precomputed expert transitions.
    amp_transition_dim: Dimension of AMP transition observations.
    style_reward_scale: Scale for style rewards.
    task_reward_weight: Weight for task rewards (0 = pure AMP).
    style_reward_weight: Weight for style rewards.
    gradient_penalty_weight: R1 gradient penalty weight.
    logit_regularization: Logit magnitude regularization.
    use_mimickit_reward: Use MimicKit reward formula.
    use_mimickit_loss: Use MimicKit loss formula.
    disc_logit_reg: MimicKit logit weight regularization.
    disc_weight_decay: MimicKit weight decay.

  Returns:
    Tuple of (make_policy function, network params, metrics)
  """
  # [AMP] Validate AMP requirements
  if discriminator is None or disc_init_params is None:
    raise ValueError("discriminator and disc_init_params required for AMP training")
  if expert_dataset is None:
    raise ValueError("expert_dataset required for AMP training")
  if amp_transition_dim <= 0:
    raise ValueError("amp_transition_dim must be positive")
  if use_add and num_styles > 0:
    raise ValueError("ADD does not support style conditioning (num_styles > 0)")

  amp_enabled = True
  if use_add:
    logging.info("[ADD] Starting PPO+ADD training (displacement-based discriminator)")
  else:
    logging.info("[AMP] Starting PPO+AMP training")
  logging.info(f"[AMP] Expert dataset: {expert_dataset.num_frames} transitions, dim={amp_transition_dim}")
  logging.info(f"[AMP] Style reward: scale={style_reward_scale}, task_w={task_reward_weight}, style_w={style_reward_weight}")

  # [AMP] Pre-convert expert data to JAX array for JIT closure capture
  # ADD does not sample expert transitions (positive sample = zero vector)
  expert_transitions = None if use_add else jnp.array(expert_dataset.amp_observations)

  # [AMP] Style conditioning: pre-convert expert style labels
  expert_style_labels = None
  if num_styles > 0:
    expert_style_labels = jnp.array(expert_dataset.style_labels)
    logging.info(f"[AMP] Style conditioning: {num_styles} styles")
    logging.info(f"[AMP] Expert style distribution: "
                 f"{[int(jnp.sum(expert_style_labels == i)) for i in range(num_styles)]}")

  assert batch_size * num_minibatches % num_envs == 0
  # brax >= 0.14.2 dropped Madrona support (and its `_validate_madrona_args`
  # helper) from ppo.train. We have never used the Madrona batch renderer —
  # it is for vision-based RL and our envs run with vision=False — so fail
  # loudly rather than silently ignoring the flag if someone enables it.
  if madrona_backend:
    raise NotImplementedError(
        'madrona_backend is not supported: brax >= 0.14.2 removed Madrona from '
        'ppo.train.'
    )

  xt = time.time()

  process_count = jax.process_count()
  process_id = jax.process_index()
  local_device_count = jax.local_device_count()
  local_devices_to_use = local_device_count
  if max_devices_per_host:
    local_devices_to_use = min(local_devices_to_use, max_devices_per_host)
  logging.info(
      'Device count: %d, process count: %d (id %d), local device count: %d, '
      'devices to be used count: %d',
      jax.device_count(),
      process_count,
      process_id,
      local_device_count,
      local_devices_to_use,
  )
  device_count = local_devices_to_use * process_count

  env_step_per_training_step = (
      batch_size * unroll_length * num_minibatches * action_repeat
  )
  num_evals_after_init = max(num_evals - 1, 1)
  num_training_steps_per_epoch = np.ceil(
      num_timesteps
      / (
          num_evals_after_init
          * env_step_per_training_step
          * max(num_resets_per_eval, 1)
      )
  ).astype(int)

  key = jax.random.PRNGKey(seed)
  global_key, local_key = jax.random.split(key)
  del key
  local_key = jax.random.fold_in(local_key, process_id)
  local_key, key_env, eval_key = jax.random.split(local_key, 3)
  key_policy, key_value = jax.random.split(global_key)
  del global_key

  assert num_envs % device_count == 0

  env = _maybe_wrap_env(
      environment,
      wrap_env,
      num_envs,
      episode_length,
      action_repeat,
      device_count,
      key_env,
      wrap_env_fn,
      randomization_fn,
  )

  def reset_fn_donated_env_state(env_state_donated, key_envs):
    return env.reset(key_envs)

  key_envs = jax.random.split(key_env, num_envs // process_count)
  key_envs = jnp.reshape(
      key_envs, (local_devices_to_use, -1) + key_envs.shape[1:]
  )
  if local_devices_to_use > 1 or use_pmap_on_reset:
    reset_fn_ = jax.pmap(env.reset, axis_name=_PMAP_AXIS_NAME)
    env_state = reset_fn_(key_envs)
    reset_fn = jax.pmap(
        reset_fn_donated_env_state,
        axis_name=_PMAP_AXIS_NAME,
        donate_argnums=(0,),
    )
  else:
    reset_fn_ = jax.jit(jax.vmap(env.reset))
    env_state = reset_fn_(key_envs)
    reset_fn = jax.jit(
        reset_fn_donated_env_state, donate_argnums=(0,), keep_unused=True
    )

  obs_shape = jax.tree_util.tree_map(lambda x: x.shape[2:], env_state.obs)

  normalize = lambda x, y: x
  if normalize_observations:
    normalize = running_statistics.normalize
  ppo_network = network_factory(
      obs_shape, env.action_size, preprocess_observations_fn=normalize
  )
  if policy_dropout_rate > 0.0:
    from mujoco_playground._src.agents.amp.networks import (
        make_inference_fn_with_dropout,
    )
    make_policy = make_inference_fn_with_dropout(
        ppo_network, policy_dropout_rate=policy_dropout_rate,
    )
  else:
    make_policy = ppo_networks.make_inference_fn(
        ppo_network,
        compute_value=bootstrap_on_timeout or clipping_epsilon_value is not None,
    )

  # Optimizer for policy/value networks
  base_optimizer = optax.adam(learning_rate=learning_rate)
  lr_schedule = learning_rate_schedule or ppo_optimizer.LRSchedule.NONE
  lr_schedule = ppo_optimizer.LRSchedule(lr_schedule)
  lr_is_adaptive_kl = lr_schedule == ppo_optimizer.LRSchedule.ADAPTIVE_KL
  if lr_is_adaptive_kl:
    base_optimizer = optax.inject_hyperparams(optax.adam)(
        learning_rate=learning_rate
    )
  if max_grad_norm is not None:
    optimizer = optax.chain(
        optax.clip_by_global_norm(max_grad_norm),
        base_optimizer,
    )
  else:
    optimizer = base_optimizer

  # [AMP] Discriminator optimizer (beta1 configurable; R3GAN recommends 0.0)
  disc_optimizer = optax.chain(
      optax.clip_by_global_norm(disc_max_grad_norm),
      optax.adam(disc_learning_rate, b1=disc_adam_b1),
  )

  loss_fn = functools.partial(
      ppo_losses.compute_ppo_loss,
      ppo_network=ppo_network,
      entropy_cost=entropy_cost,
      discounting=discounting,
      reward_scaling=reward_scaling,
      gae_lambda=gae_lambda,
      clipping_epsilon=clipping_epsilon,
      normalize_advantage=normalize_advantage,
      vf_coefficient=vf_loss_coefficient,
      clipping_epsilon_value=clipping_epsilon_value,
  )

  loss_and_pgrad_fn = gradients.loss_and_pgrad(
      loss_fn, pmap_axis_name=_PMAP_AXIS_NAME, has_aux=True
  )

  steps_between_logging = training_metrics_steps or env_step_per_training_step
  metrics_aggregator = metric_logger.EpisodeMetricsLogger(
      steps_between_logging=steps_between_logging,
      progress_fn=progress_fn,
  )

  def minibatch_step(
      carry,
      data: types.Transition,
      normalizer_params: running_statistics.RunningStatisticsState,
  ):
    optimizer_state, params, key = carry
    key, key_loss = jax.random.split(key)
    (_, metrics), grads = loss_and_pgrad_fn(
        params, normalizer_params, data, key_loss
    )

    if lr_is_adaptive_kl:
      kl_mean = metrics['kl_mean']
      kl_mean = jax.lax.pmean(kl_mean, axis_name=_PMAP_AXIS_NAME)
      optimizer_state, lr = ppo_optimizer.adaptive_kl_learning_rate(
          optimizer_state, kl_mean, desired_kl
      )
    else:
      lr = jnp.array(learning_rate)
    metrics['learning_rate'] = lr

    params_update, optimizer_state = optimizer.update(grads, optimizer_state)
    params = optax.apply_updates(params, params_update)

    return (optimizer_state, params, key), metrics

  def sgd_step(
      carry,
      unused_t,
      data: types.Transition,
      normalizer_params: running_statistics.RunningStatisticsState,
  ):
    optimizer_state, params, key = carry
    key, key_perm, key_grad = jax.random.split(key, 3)

    if augment_pixels:
      key, key_rt = jax.random.split(key)
      r_translate = functools.partial(_random_translate_pixels, key=key_rt)
      data = types.Transition(
          observation=r_translate(data.observation),
          action=data.action,
          reward=data.reward,
          discount=data.discount,
          next_observation=r_translate(data.next_observation),
          extras=data.extras,
      )

    def convert_data(x: jnp.ndarray):
      x = jax.random.permutation(key_perm, x)
      x = jnp.reshape(x, (num_minibatches, -1) + x.shape[1:])
      return x

    shuffled_data = jax.tree_util.tree_map(convert_data, data)
    (optimizer_state, params, _), metrics = jax.lax.scan(
        functools.partial(minibatch_step, normalizer_params=normalizer_params),
        (optimizer_state, params, key_grad),
        shuffled_data,
        length=num_minibatches,
    )

    return (optimizer_state, params, key), metrics

  # [AMP] Discriminator loss function for JIT (closure captures discriminator module)
  def _disc_loss_fn(disc_trainable, disc_stats, agent_obs, expert_obs,
                    agent_style=None, expert_style=None, dropout_rng=None,
                    agent_style_labels=None, expert_style_labels=None):
    """Discriminator loss: BCE + gradient penalty + optional contrastive.

    Only disc_trainable receives gradients (first arg of value_and_grad).
    Stats (EmpiricalNormalization running mean/var) are frozen during loss
    computation -- updated separately via mutable forward pass afterward.
    """
    full_params = {'params': disc_trainable, 'stats': disc_stats}
    if use_mimickit_loss:
      loss, metrics = amp_losses.discriminator_loss_mimickit(
          discriminator, full_params, agent_obs, expert_obs,
          gradient_penalty_weight, disc_logit_reg, disc_weight_decay,
          agent_style_one_hot=agent_style,
          expert_style_one_hot=expert_style,
          r2_gradient_penalty_weight=r2_gradient_penalty_weight,
          label_smoothing=label_smoothing,
          dropout_rng=dropout_rng,
      )
    else:
      loss, metrics = amp_losses.discriminator_loss(
          discriminator, full_params, agent_obs, expert_obs,
          gradient_penalty_weight, logit_regularization,
          agent_style_one_hot=agent_style,
          expert_style_one_hot=expert_style,
          r2_gradient_penalty_weight=r2_gradient_penalty_weight,
          label_smoothing=label_smoothing,
          dropout_rng=dropout_rng,
      )

    # Contrastive style loss: pull same-style disc features together.
    # Subsample to 256 to avoid OOM from (B,B) similarity matrix inside grad.
    if contrastive_weight > 0.0 and agent_style_labels is not None:
      c_batch = 128  # 128 agent + 128 expert = 256 total
      c_agent_obs = agent_obs[:c_batch]
      c_expert_obs = expert_obs[:c_batch]
      c_all_obs = jnp.concatenate([c_agent_obs, c_expert_obs], axis=0)
      c_all_style = None
      if agent_style is not None:
        c_all_style = jnp.concatenate(
            [agent_style[:c_batch], expert_style[:c_batch]], axis=0)
      _, features = discriminator.apply(
          full_params, c_all_obs, update_stats=False,
          style_one_hot=c_all_style, return_features=True,
      )
      all_labels = jnp.concatenate(
          [agent_style_labels[:c_batch], expert_style_labels[:c_batch]])
      c_loss, c_metrics = amp_losses.contrastive_style_loss(
          features, all_labels, temperature=contrastive_temperature,
      )
      loss = loss + contrastive_weight * c_loss
      metrics = {**metrics, **c_metrics}

    return loss, metrics

  # [ADD] Discriminator loss for displacement-based discriminator
  def _add_disc_loss_fn(disc_trainable, disc_stats, agent_displacement,
                        rng_key=None):
    """ADD loss: zero vector = real, displacement = fake. JIT-compatible."""
    full_params = {'params': disc_trainable, 'stats': disc_stats}
    loss, metrics = amp_losses.add_discriminator_loss(
        discriminator, full_params, agent_displacement,
        gradient_penalty_weight,
        disc_logit_reg if use_mimickit_loss else logit_regularization,
        disc_weight_decay,
        label_smoothing=label_smoothing,
        expert_noise_std=add_expert_noise_std,
        rng_key=rng_key,
    )
    return loss, metrics

  def training_step(
      carry: Tuple[TrainingState, envs.State, PRNGKey], unused_t
  ) -> Tuple[Tuple[TrainingState, envs.State, PRNGKey], Metrics]:
    training_state, state, key = carry
    key_sgd, key_generate_unroll, key_amp, new_key = jax.random.split(key, 4)

    policy = make_policy((
        training_state.normalizer_params,
        training_state.params.policy,
        training_state.params.value,
    ))

    def f(carry, unused_t):
      current_state, current_key = carry
      current_key, next_key = jax.random.split(current_key)
      # [AMP/ADD] Collect discriminator inputs from env state.info
      extra_fields = ['truncation', 'episode_metrics', 'episode_done', 'amp_obs']
      if use_add:
        extra_fields.append('add_obs')
      if num_styles > 0:
        extra_fields.append('style_one_hot')
      if bootstrap_on_timeout:
        extra_fields.append('time_out')
      if disc_history_steps is not None:
        extra_fields.extend(['amp_obs_single', 'amp_obs_history', 'amp_obs_history_ptr'])
      next_state, data = acting.generate_unroll(
          env,
          current_state,
          policy,
          current_key,
          unroll_length,
          extra_fields=tuple(extra_fields),
      )
      return (next_state, next_key), data

    (state, _), data = jax.lax.scan(
        f,
        (state, key_generate_unroll),
        (),
        length=batch_size * num_minibatches // num_envs,
    )
    # Leading dimensions: (batch_size * num_minibatches, unroll_length)
    data = jax.tree_util.tree_map(lambda x: jnp.swapaxes(x, 1, 2), data)
    data = jax.tree_util.tree_map(
        lambda x: jnp.reshape(x, (-1,) + x.shape[2:]), data
    )
    assert data.discount.shape[1:] == (unroll_length,)

    if bootstrap_on_timeout:
      time_out = data.extras['state_extras']['time_out']
      value = data.extras['policy_extras']['value']
      data = types.Transition(
          observation=data.observation,
          action=data.action,
          reward=data.reward + discounting * time_out * value,
          discount=data.discount,
          next_observation=data.next_observation,
          extras=data.extras,
      )

    # =========================================================================
    # [AMP/ADD] Compute style rewards and replace data.reward
    # =========================================================================
    amp_obs_batch = data.extras['state_extras']['amp_obs']
    batch_shape = data.reward.shape  # (batch, unroll_length)

    # Choose discriminator input: displacement (ADD) or absolute transitions (AMP)
    if use_add:
      add_obs_batch = data.extras['state_extras']['add_obs']
      disc_input_flat = add_obs_batch.reshape(-1, amp_transition_dim)
    elif disc_history_steps is not None:
      # Dilated history (ProtoMotions-style): gather from per-env ring buffer.
      # The env maintains amp_obs_history (ring buffer of single obs) and a
      # write pointer. At each unroll timestep we read the buffer snapshot to
      # build [obs(t), obs(t-s1), obs(t-s2), ...] for the disc.
      history_batch = data.extras['state_extras']['amp_obs_history']
      ptr_batch = data.extras['state_extras']['amp_obs_history_ptr']
      curr_obs = data.extras['state_extras']['amp_obs_single']
      # All shapes: (batch, unroll, ...) after Brax's reshape
      steps_arr = jnp.array(disc_history_steps, dtype=jnp.int32)
      buf_size = history_batch.shape[2]  # ring buffer length

      def gather_one_window(history_buf, ptr, curr_t):
        # history_buf: (buf_size, obs_dim), ptr: (), curr_t: (obs_dim,)
        # ptr points to NEXT write slot; obs(t-s) is at (ptr - s) % buf_size
        # (the current obs was written at ptr-1, so t-1 is at ptr-2, etc.)
        lookback_indices = (ptr - steps_arr) % buf_size
        past_frames = history_buf[lookback_indices]  # (num_steps, obs_dim)
        return jnp.concatenate([curr_t[None], past_frames], axis=0).reshape(-1)

      # Vectorize over (batch, unroll) → flat
      flat_history = history_batch.reshape(-1, *history_batch.shape[2:])
      flat_ptr = ptr_batch.reshape(-1)
      flat_curr = curr_obs.reshape(-1, curr_obs.shape[-1])
      disc_input_flat = jax.vmap(gather_one_window)(flat_history, flat_ptr, flat_curr)

    elif disc_history_frames <= 2:
      disc_input_flat = amp_obs_batch.reshape(-1, amp_transition_dim)
    else:
      # Consecutive multi-frame: build N-frame windows from unroll buffer.
      single_dim = amp_obs_batch.shape[-1] // 2
      N = disc_history_frames
      unroll_len = amp_obs_batch.shape[1]

      single_obs_seq = amp_obs_batch[..., single_dim:]
      first_obs_t = amp_obs_batch[:, 0:1, :single_dim]
      all_single = jnp.concatenate([first_obs_t, single_obs_seq], axis=1)

      pad = jnp.broadcast_to(
          all_single[:, 0:1, :],
          (all_single.shape[0], N - 2, single_dim)
      )
      padded = jnp.concatenate([pad, all_single], axis=1)

      def build_windows_for_batch(single_seq):
        windows = jax.lax.map(
            lambda start: jax.lax.dynamic_slice(
                single_seq, (start, 0), (N, single_dim)
            ).reshape(-1),
            jnp.arange(unroll_len),
        )
        return windows

      windowed = jax.vmap(build_windows_for_batch)(padded)
      disc_input_flat = windowed.reshape(-1, amp_transition_dim)

    # [AMP] Style conditioning: extract agent style one-hot if available
    agent_style_flat = None
    if num_styles > 0:
      agent_style_batch = data.extras['state_extras']['style_one_hot']
      agent_style_flat = agent_style_batch.reshape(-1, num_styles)

    # Style reward computation (discriminator forward pass, no gradient)
    disc_logits = discriminator.apply(
        training_state.disc_params,
        disc_input_flat,
        update_stats=False,
        style_one_hot=agent_style_flat,
    )
    # ADD always uses MimicKit reward formula: -log(1-sigmoid(D))
    if use_add or use_mimickit_reward:
      prob = jax.nn.sigmoid(disc_logits)
      style_rewards_flat = style_reward_scale * (-jnp.log(jnp.maximum(1.0 - prob, 1e-4)))
    else:
      style_rewards_flat = style_reward_scale * jax.nn.softplus(disc_logits)
    style_rewards_flat = style_rewards_flat.squeeze(-1)
    style_rewards = style_rewards_flat.reshape(batch_shape)

    # Save original task reward before combining (for metrics)
    task_reward_raw = data.reward

    # Combine task + style rewards
    combined_reward = task_reward_weight * task_reward_raw + style_reward_weight * style_rewards
    data = types.Transition(
        observation=data.observation,
        action=data.action,
        reward=combined_reward,
        discount=data.discount,
        next_observation=data.next_observation,
        extras=data.extras,
    )
    # =========================================================================
    # [AMP/ADD] Train discriminator
    # =========================================================================
    key_disc_sample, key_disc_train, key_disc_dropout, key_disc_noise = jax.random.split(key_amp, 4)

    disc_trainable = training_state.disc_params['params']
    disc_stats = training_state.disc_params.get('stats', {})
    # Dropout RNG: pass to disc loss when dropout_rate > 0, else None
    _dropout_rng = key_disc_dropout if disc_dropout_rate > 0.0 else None

    if use_add:
      # ADD: no expert sampling; positive sample = zero vector (inside loss fn)
      (disc_loss, disc_metrics), disc_grads = jax.value_and_grad(
          _add_disc_loss_fn, has_aux=True
      )(disc_trainable, disc_stats, disc_input_flat, key_disc_noise)
    else:
      # AMP: sample random expert transitions
      num_expert_samples = disc_input_flat.shape[0]
      key_disc_idx, key_disc_noise = jax.random.split(key_disc_sample)
      expert_indices = jax.random.randint(
          key_disc_idx, (num_expert_samples,), 0, expert_transitions.shape[0]
      )
      expert_obs = expert_transitions[expert_indices]

      # Inject noise to expert samples for temporal aliasing robustness.
      # Near-static motions (e.g. Wounded: 92.8% poses identical) cause
      # discriminator collapse; noise forces sensitivity to subtle differences.
      if ref_noise_std > 0.0:
        expert_obs = expert_obs + jax.random.normal(
            key_disc_noise, expert_obs.shape
        ) * ref_noise_std

      expert_style_flat = None
      if num_styles > 0:
        sampled_expert_labels = expert_style_labels[expert_indices]
        expert_style_flat = jax.nn.one_hot(sampled_expert_labels, num_styles)

      # Integer style labels for contrastive loss (argmax of one-hot)
      _agent_labels = None
      _expert_labels = None
      if contrastive_weight > 0.0 and agent_style_flat is not None:
        _agent_labels = jnp.argmax(agent_style_flat, axis=-1)
        _expert_labels = sampled_expert_labels

      (disc_loss, disc_metrics), disc_grads = jax.value_and_grad(
          _disc_loss_fn, has_aux=True
      )(disc_trainable, disc_stats, disc_input_flat, expert_obs,
        agent_style_flat, expert_style_flat, _dropout_rng,
        _agent_labels, _expert_labels)

    disc_updates, new_disc_opt_state = disc_optimizer.update(
        disc_grads, training_state.disc_opt_state
    )
    new_disc_trainable = optax.apply_updates(disc_trainable, disc_updates)

    # Update EmpiricalNormalization running stats via mutable forward pass
    _tmp_params = {'params': new_disc_trainable, 'stats': disc_stats}
    if use_add:
      _zero_batch = jnp.zeros_like(disc_input_flat)
      _stats_obs = jnp.concatenate([disc_input_flat, _zero_batch], axis=0)
      _stats_style = None
    else:
      _stats_obs = jnp.concatenate([disc_input_flat, expert_obs], axis=0)
      _stats_style = None
      if num_styles > 0:
        _stats_style = jnp.concatenate([agent_style_flat, expert_style_flat], axis=0)
    _, _stats_updates = discriminator.apply(
        _tmp_params, _stats_obs, update_stats=True, mutable=['stats'],
        style_one_hot=_stats_style,
    )
    new_disc_params = {'params': new_disc_trainable, 'stats': _stats_updates['stats']}
    # =========================================================================

    normalizer_params = training_state.normalizer_params
    if not lr_is_adaptive_kl:
      normalizer_params = running_statistics.update(
          normalizer_params,
          _remove_pixels(data.observation),
          pmap_axis_name=_PMAP_AXIS_NAME,
      )

    (optimizer_state, params, _), metrics = jax.lax.scan(
        functools.partial(
            sgd_step, data=data, normalizer_params=normalizer_params
        ),
        (training_state.optimizer_state, training_state.params, key_sgd),
        (),
        length=num_updates_per_batch,
    )

    if lr_is_adaptive_kl:
      normalizer_params = running_statistics.update(
          normalizer_params,
          _remove_pixels(data.observation),
          pmap_axis_name=_PMAP_AXIS_NAME,
      )

    new_training_state = TrainingState(
        optimizer_state=optimizer_state,
        params=params,
        normalizer_params=normalizer_params,
        env_steps=training_state.env_steps + env_step_per_training_step,
        disc_params=new_disc_params,        # [AMP]
        disc_opt_state=new_disc_opt_state,  # [AMP]
    )

    # [AMP] Add AMP metrics to training metrics
    amp_metrics = {
        'amp/style_reward_mean': jnp.mean(style_rewards),
        'amp/style_reward_std': jnp.std(style_rewards),
        'amp/task_reward_mean': jnp.mean(task_reward_raw),
        'amp/disc_loss': disc_loss,
        **disc_metrics,
    }
    metrics = {**metrics, **amp_metrics}

    if log_training_metrics:
      jax.debug.callback(
          metrics_aggregator.update_episode_metrics,
          data.extras['state_extras']['episode_metrics'],
          data.extras['state_extras']['episode_done'],
          metrics,
      )

    return (new_training_state, state, new_key), metrics

  def training_epoch(
      training_state: TrainingState, state: envs.State, key: PRNGKey
  ) -> Tuple[TrainingState, envs.State, Metrics]:
    (training_state, state, _), loss_metrics = jax.lax.scan(
        training_step,
        (training_state, state, key),
        (),
        length=num_training_steps_per_epoch,
    )
    loss_metrics = jax.tree_util.tree_map(jnp.mean, loss_metrics)
    return training_state, state, loss_metrics

  training_epoch = jax.pmap(
      training_epoch,
      axis_name=_PMAP_AXIS_NAME,
      donate_argnums=(
          0,
          1,
      ),
  )

  # Not a pure jittable method.
  def training_epoch_with_timing(
      training_state: TrainingState, env_state: envs.State, key: PRNGKey
  ) -> Tuple[TrainingState, envs.State, Metrics]:
    nonlocal training_walltime
    t = time.time()
    training_state, env_state = _strip_weak_type((training_state, env_state))
    result = training_epoch(training_state, env_state, key)
    training_state, env_state, metrics = _strip_weak_type(result)

    metrics = jax.tree_util.tree_map(jnp.mean, metrics)
    jax.tree_util.tree_map(lambda x: x.block_until_ready(), metrics)

    epoch_training_time = time.time() - t
    training_walltime += epoch_training_time
    sps = (
        num_training_steps_per_epoch
        * env_step_per_training_step
        * max(num_resets_per_eval, 1)
    ) / epoch_training_time
    metrics = {
        'training/sps': sps,
        'training/walltime': training_walltime,
        **{f'training/{name}': value for name, value in metrics.items()},
    }
    return training_state, env_state, metrics

  # Initialize model params and training state.
  init_params = ppo_losses.PPONetworkParams(
      policy=ppo_network.policy_network.init(key_policy),
      value=ppo_network.value_network.init(key_value),
  )

  obs_shape = jax.tree_util.tree_map(
      lambda x: specs.Array(x.shape[-1:], jnp.dtype('float32')), env_state.obs
  )

  # [AMP] Initialize discriminator state
  disc_opt_state_init = disc_optimizer.init(disc_init_params['params'])

  training_state = TrainingState(
      optimizer_state=optimizer.init(init_params),
      params=init_params,
      normalizer_params=running_statistics.init_state(
          _remove_pixels(obs_shape),
          std_eps=normalize_observations_std_eps,
          mode=normalize_observations_mode,
      ),
      env_steps=types.UInt64(hi=0, lo=0),
      disc_params=disc_init_params,       # [AMP]
      disc_opt_state=disc_opt_state_init,  # [AMP]
  )

  if restore_checkpoint_path is not None:
    params = checkpoint.load(restore_checkpoint_path)
    value_params = params[2] if restore_value_fn else init_params.value
    training_state = training_state.replace(
        normalizer_params=params[0],
        params=training_state.params.replace(
            policy=params[1], value=value_params
        ),
    )

  if restore_params is not None:
    logging.info('Restoring TrainingState from `restore_params`.')
    value_params = restore_params[2] if restore_value_fn else init_params.value
    training_state = training_state.replace(
        normalizer_params=restore_params[0],
        params=training_state.params.replace(
            policy=restore_params[1], value=value_params
        ),
    )

  if num_timesteps == 0:
    return (
        make_policy,
        (
            training_state.normalizer_params,
            training_state.params.policy,
            training_state.params.value,
        ),
        {},
    )

  training_state = jax.device_put_replicated(
      training_state, jax.local_devices()[:local_devices_to_use]
  )

  eval_env = _maybe_wrap_env(
      eval_env or environment,
      wrap_env,
      num_eval_envs,
      episode_length,
      action_repeat,
      device_count=1,
      key_env=eval_key,
      wrap_env_fn=wrap_env_fn,
      randomization_fn=randomization_fn,
  )
  evaluator = acting.Evaluator(
      eval_env,
      functools.partial(make_policy, deterministic=deterministic_eval),
      num_eval_envs=num_eval_envs,
      episode_length=episode_length,
      action_repeat=action_repeat,
      key=eval_key,
  )

  training_metrics = {}
  training_walltime = 0
  current_step = 0

  # Run initial eval
  metrics = {}
  if process_id == 0 and num_evals > 1 and run_evals:
    metrics = evaluator.run_evaluation(
        _unpmap((
            training_state.normalizer_params,
            training_state.params.policy,
            training_state.params.value,
        )),
        training_metrics={},
    )
    logging.info(metrics)
    progress_fn(0, metrics)

  # Run initial policy_params_fn
  params = _unpmap((
      training_state.normalizer_params,
      training_state.params.policy,
      training_state.params.value,
  ))
  policy_params_fn(current_step, make_policy, params)

  for it in range(num_evals_after_init):
    logging.info('starting iteration %s %s', it, time.time() - xt)

    for _ in range(max(num_resets_per_eval, 1)):
      epoch_key, local_key = jax.random.split(local_key)
      epoch_keys = jax.random.split(epoch_key, local_devices_to_use)
      (training_state, env_state, training_metrics) = (
          training_epoch_with_timing(training_state, env_state, epoch_keys)
      )
      current_step = int(_unpmap(training_state.env_steps))

      key_envs = jax.vmap(
          lambda x, s: jax.random.split(x[0], s), in_axes=(0, None)
      )(key_envs, key_envs.shape[1])
      if num_resets_per_eval > 0:
        env_state = reset_fn(env_state, key_envs)

    if process_id != 0:
      continue

    params = _unpmap((
        training_state.normalizer_params,
        training_state.params.policy,
        training_state.params.value,
    ))

    policy_params_fn(current_step, make_policy, params)

    if save_checkpoint_path is not None:
      ckpt_config = checkpoint.network_config(
          observation_size=obs_shape,
          action_size=env.action_size,
          normalize_observations=normalize_observations,
          network_factory=network_factory,
      )
      checkpoint.save(
          save_checkpoint_path, current_step, params, ckpt_config
      )

    if num_evals > 0:
      metrics = training_metrics
      if run_evals:
        metrics = evaluator.run_evaluation(
            params,
            training_metrics,
        )
      logging.info(metrics)
      progress_fn(current_step, metrics)

  total_steps = current_step
  if not total_steps >= num_timesteps:
    raise AssertionError(
        f'Total steps {total_steps} is less than `num_timesteps`='
        f' {num_timesteps}.'
    )

  pmap.assert_is_replicated(training_state)
  params = _unpmap((
      training_state.normalizer_params,
      training_state.params.policy,
      training_state.params.value,
  ))
  logging.info('total steps: %s', total_steps)
  pmap.synchronize_hosts()
  return (make_policy, params, metrics)
