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
"""Train an AMP (Adversarial Motion Priors) agent using JAX with Hydra config.

This script trains a policy using AMP-style imitation learning, where
a discriminator network learns to distinguish real motion from generated
motion, and the policy is rewarded for fooling the discriminator.

Reference: AMP: Adversarial Motion Priors for Stylized Physics-Based Character Control
           (Peng et al., 2021) https://arxiv.org/abs/2104.02180

Usage:
  # Default config
  python train_artichar_amp.py

  # Override parameters
  python train_artichar_amp.py ppo.num_envs=2048 amp.style_reward_scale=3.0

  # Use different motion
  python train_artichar_amp.py motion=walkcycle_neutral_mm_mink

  # Debug mode (works with any config)
  python train_artichar_amp.py --debug

  # Sweep (hyperparameter search)
  python train_artichar_amp.py --multirun amp.style_reward_scale=1.0,2.0,3.0
"""

import os
import sys
from pathlib import Path

# Set MuJoCo to use EGL for headless rendering on Linux (must be before mujoco import)
if 'MUJOCO_GL' not in os.environ and sys.platform == 'linux':
  os.environ['MUJOCO_GL'] = 'egl'

# Change to project root directory (parent of learning/)
# This is necessary for MuJoCo to find MJCF files with relative paths
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
os.chdir(PROJECT_ROOT)

# Add project root to path for imports
sys.path.insert(0, str(PROJECT_ROOT))

import datetime
import functools
import json
import time
from typing import Any, Dict, Tuple

from etils import epath
import hydra
from omegaconf import DictConfig, OmegaConf
import numpy as np

from brax import envs
from brax.training import types
from brax.training.agents.ppo import networks as ppo_networks
import jax
import jax.numpy as jp
import mediapy as media
from ml_collections import config_dict
import mujoco
import mujoco_playground
from mujoco_playground import registry
from mujoco_playground import wrapper
from mujoco_playground._src.agents import amp as amp_module
from mujoco_playground._src.agents.amp import ppo_amp_train
from mujoco_playground._src.locomotion.artichar import amp_dataset
from mujoco_playground._src.locomotion.artichar import amp_imitation
from mujoco_playground._src.locomotion.artichar import amp_obs
import tensorboardX
from absl import logging

# Try to import utils if available
try:
  from utils import create_mj_video, scene_option
except ImportError:
  create_mj_video = None
  scene_option = None

from mujoco_playground._src.gait import draw_joystick_command
from learning.artichar_rollout import run_reference_rollout


class EarlyStoppingError(Exception):
  """Raised when training should stop early due to detected failure or plateau."""

  def __init__(self, reason: str, metrics: Dict[str, Any] = None):
    self.reason = reason
    self.metrics = metrics or {}
    super().__init__(reason)


class EarlyStoppingMonitor:
  """Monitors training metrics for early stopping conditions.

  Detects:
  - NaN/Inf in losses or rewards
  - Reward plateau (no improvement for N evaluations)
  - Loss divergence (loss explodes beyond threshold)
  - Discriminator overfitting (for AMP training)
  """

  def __init__(
      self,
      patience: int = 10,
      min_improvement: float = 0.01,
      max_loss: float = 1e6,
      check_nan: bool = True,
      check_plateau: bool = True,
      check_divergence: bool = True,
      verbose: bool = True,
  ):
    """Initialize early stopping monitor.

    Args:
      patience: Number of evaluations without improvement before stopping.
      min_improvement: Minimum relative improvement to reset patience counter.
      max_loss: Maximum allowed loss value before divergence is declared.
      check_nan: Whether to check for NaN/Inf values.
      check_plateau: Whether to check for reward plateau.
      check_divergence: Whether to check for loss divergence.
      verbose: Whether to print warnings.
    """
    self.patience = patience
    self.min_improvement = min_improvement
    self.max_loss = max_loss
    self.check_nan = check_nan
    self.check_plateau = check_plateau
    self.check_divergence = check_divergence
    self.verbose = verbose

    # Tracking state
    self.best_reward = -float('inf')
    self.no_improve_count = 0
    self.eval_count = 0
    self.reward_history = []
    self.loss_history = []

  def check(self, metrics: Dict[str, Any]) -> None:
    """Check metrics for early stopping conditions.

    Args:
      metrics: Dictionary of training/eval metrics.

    Raises:
      EarlyStoppingError: If any stopping condition is met.
    """
    self.eval_count += 1

    # Check for NaN/Inf values
    if self.check_nan:
      self._check_nan_inf(metrics)

    # Check for loss divergence
    if self.check_divergence:
      self._check_divergence(metrics)

    # Check for reward plateau
    if self.check_plateau:
      self._check_plateau(metrics)

  def _check_nan_inf(self, metrics: Dict[str, Any]) -> None:
    """Check for NaN or Inf values in critical metrics."""
    critical_keys = [
        'training/total_loss', 'training/policy_loss', 'training/v_loss',
        'eval/episode_reward', 'disc/loss',
    ]

    for key in critical_keys:
      if key in metrics:
        value = metrics[key]
        if jp.isnan(value) or jp.isinf(value):
          raise EarlyStoppingError(
              f"NaN/Inf detected in {key}={value} at eval {self.eval_count}",
              metrics,
          )

    # Also check all metrics for NaN
    for key, value in metrics.items():
      try:
        if jp.isnan(value):
          if self.verbose:
            logging.warning(f"NaN detected in metric {key} at eval {self.eval_count}")
      except (TypeError, ValueError):
        pass  # Skip non-numeric values

  def _check_divergence(self, metrics: Dict[str, Any]) -> None:
    """Check for loss divergence."""
    loss_keys = ['training/total_loss', 'training/policy_loss', 'training/v_loss']

    for key in loss_keys:
      if key in metrics:
        loss = float(metrics[key])
        self.loss_history.append(loss)

        if abs(loss) > self.max_loss:
          raise EarlyStoppingError(
              f"Loss divergence: {key}={loss:.2e} exceeds max_loss={self.max_loss:.2e}",
              metrics,
          )

  def _check_plateau(self, metrics: Dict[str, Any]) -> None:
    """Check for reward plateau."""
    reward_key = 'eval/episode_reward'
    if reward_key not in metrics:
      return

    reward = float(metrics[reward_key])
    self.reward_history.append(reward)

    # Check if reward improved
    improvement_threshold = self.best_reward * (1 + self.min_improvement)

    if reward > improvement_threshold:
      self.best_reward = reward
      self.no_improve_count = 0
      if self.verbose and self.eval_count > 1:
        logging.info(f"New best reward: {reward:.3f} (eval {self.eval_count})")
    else:
      self.no_improve_count += 1
      if self.verbose and self.no_improve_count > self.patience // 2:
        logging.warning(
            f"No improvement for {self.no_improve_count}/{self.patience} evals "
            f"(best={self.best_reward:.3f}, current={reward:.3f})"
        )

    if self.no_improve_count >= self.patience:
      raise EarlyStoppingError(
          f"Reward plateau: no improvement for {self.patience} evaluations "
          f"(best={self.best_reward:.3f}, current={reward:.3f})",
          metrics,
      )

  def get_summary(self) -> Dict[str, Any]:
    """Get summary of monitoring state."""
    return {
        'eval_count': self.eval_count,
        'best_reward': self.best_reward,
        'no_improve_count': self.no_improve_count,
        'reward_history': self.reward_history[-10:],  # Last 10
        'loss_history': self.loss_history[-10:],
    }


class MetricsVarianceMonitor:
  """Tracks _std metrics silently and warns on high variance via EWMA of CV.

  Coefficient of Variation (CV = std / |mean|) measures relative dispersion.
  An EWMA over CV smooths noise and detects sustained instability trends.

  Usage:
    monitor = MetricsVarianceMonitor()
    # Each eval step:
    monitor.update(metrics)          # ingest all metrics, returns filtered (no _std)
    # End of training:
    monitor.final_report()           # print summary
    monitor.get_final_summary()      # get final stats dict
  """

  def __init__(self, alpha: float = 0.3, cv_warn_threshold: float = 2.0):
    self._alpha = alpha
    self._cv_warn_threshold = cv_warn_threshold
    # metric_base_name -> list of (mean, std) over evals
    self._history: Dict[str, list] = {}
    # metric_base_name -> EWMA of CV
    self._ewma_cv: Dict[str, float] = {}
    self._eval_count = 0

  def update(self, metrics: Dict[str, Any]) -> Dict[str, Any]:
    """Ingest metrics, check variance, return dict without _std keys.

    Pairs up `foo` with `foo_std` automatically. Tracks EWMA of CV
    and emits a warning when it crosses the threshold.
    """
    self._eval_count += 1

    std_keys = {k for k in metrics if k.endswith('_std')}
    mean_keys = {k.removesuffix('_std') for k in std_keys}

    for base in mean_keys:
      std_key = f'{base}_std'
      if base not in metrics:
        continue
      try:
        mean_val = float(metrics[base])
        std_val = float(metrics[std_key])
      except (TypeError, ValueError):
        continue

      # Track history
      self._history.setdefault(base, []).append((mean_val, std_val))

      # Compute CV (avoid div-by-zero)
      cv = std_val / max(abs(mean_val), 1e-8)

      # Update EWMA
      prev = self._ewma_cv.get(base, cv)
      self._ewma_cv[base] = self._alpha * cv + (1 - self._alpha) * prev

      if self._ewma_cv[base] > self._cv_warn_threshold and self._eval_count > 2:
        logging.warning(
            f"High variance: {base} — CV(ewma)={self._ewma_cv[base]:.2f} "
            f"(mean={mean_val:.3g}, std={std_val:.3g})"
        )

    # Return metrics without _std keys
    return {k: v for k, v in metrics.items() if k not in std_keys}

  def final_report(self) -> str:
    """Build a text report of mean vs std for every tracked metric."""
    lines = [
        '',
        '=' * 70,
        'METRICS VARIANCE REPORT',
        '=' * 70,
        f'{"Metric":<45} {"Mean":>8} {"Std":>8} {"CV":>6} {"Trend":>8}',
        '-' * 70,
    ]
    for base, history in sorted(self._history.items()):
      if len(history) < 2:
        continue
      last_mean, last_std = history[-1]
      last_cv = last_std / max(abs(last_mean), 1e-8)

      # Trend: compare first-half CV to second-half CV
      mid = len(history) // 2
      first_cvs = [s / max(abs(m), 1e-8) for m, s in history[:mid]]
      second_cvs = [s / max(abs(m), 1e-8) for m, s in history[mid:]]
      avg_first = sum(first_cvs) / max(len(first_cvs), 1)
      avg_second = sum(second_cvs) / max(len(second_cvs), 1)

      if avg_second < avg_first * 0.8:
        trend = 'better'
      elif avg_second > avg_first * 1.2:
        trend = 'WORSE'
      else:
        trend = 'stable'

      flag = ' !!!' if last_cv > self._cv_warn_threshold else ''
      lines.append(
          f'{base:<45} {last_mean:>8.3g} {last_std:>8.3g} {last_cv:>6.2f} {trend:>8}{flag}'
      )
    lines.append('=' * 70)
    report = '\n'.join(lines)
    print(report)
    return report

  def get_final_summary(self) -> Dict[str, Any]:
    """Return a flat dict of final stats suitable for TensorBoard logging."""
    summary: Dict[str, Any] = {}
    for base, history in self._history.items():
      if not history:
        continue
      last_mean, last_std = history[-1]
      last_cv = last_std / max(abs(last_mean), 1e-8)
      summary[f'final/{base}/mean'] = last_mean
      summary[f'final/{base}/std'] = last_std
      summary[f'final/{base}/cv'] = last_cv
      summary[f'final/{base}/ewma_cv'] = self._ewma_cv.get(base, last_cv)
    summary['final/eval_count'] = self._eval_count
    return summary


def run_validation_rollouts(
    env,
    make_inference_fn,
    params,
    num_episodes: int = 10,
    max_steps: int = 1000,
    seed: int = 0,
    min_upright_height: float = 0.3,
) -> Dict[str, float]:
  """Run trained policy rollouts and collect quality metrics.

  Runs Python-loop rollouts (not vmapped) to collect per-step statistics.
  Acceptable overhead for small num_episodes used at end of training.

  Args:
    env: MJX environment instance.
    make_inference_fn: Policy factory from ppo_amp_train.train().
    params: Trained policy parameters.
    num_episodes: Number of rollout episodes.
    max_steps: Maximum steps per episode.
    seed: RNG seed for reproducibility.
    min_upright_height: Root z-height threshold for "upright" (meters).

  Returns:
    Dict with validation/ prefixed metrics:
      - upright_fraction: fraction of steps where root height > threshold
      - mean_episode_length: average episode length before done
      - root_displacement: mean total XY displacement per episode
      - root_velocity_mean: mean root XY speed (m/s at control dt)
  """
  inference_fn = make_inference_fn(params, deterministic=True)
  jit_inference = jax.jit(inference_fn)
  jit_reset = jax.jit(env.reset)
  jit_step = jax.jit(env.step)

  lengths = []
  uprights = []
  displacements = []
  velocities = []

  for ep in range(num_episodes):
    rng = jax.random.PRNGKey(seed + ep)
    state = jit_reset(rng)

    start_xy = np.array(state.data.qpos[:2])
    upright_count = 0
    total_vel = 0.0
    step_i = 0

    for step_i in range(max_steps):
      rng, act_rng = jax.random.split(rng)
      action = jit_inference(state.obs, act_rng)[0]
      state = jit_step(state, action)

      root_z = float(state.data.qpos[2])
      if root_z > min_upright_height:
        upright_count += 1

      vel_xy = np.array(state.data.qvel[:2])
      total_vel += float(np.linalg.norm(vel_xy))

      if bool(state.done):
        break

    ep_length = step_i + 1
    end_xy = np.array(state.data.qpos[:2])

    lengths.append(ep_length)
    uprights.append(upright_count / ep_length)
    displacements.append(float(np.linalg.norm(end_xy - start_xy)))
    velocities.append(total_vel / ep_length)

  results = {
      'validation/upright_fraction': float(np.mean(uprights)),
      'validation/mean_episode_length': float(np.mean(lengths)),
      'validation/root_displacement': float(np.mean(displacements)),
      'validation/root_velocity_mean': float(np.mean(velocities)),
  }

  print("\n" + "-" * 40)
  print("Validation Rollouts")
  print("-" * 40)
  for k, v in results.items():
    print(f"  {k}: {v:.3f}")
  print("-" * 40)

  return results


def _detect_task_type(env_name: str) -> str:
  """Detect task type from environment name for ONNX metadata."""
  name_lower = env_name.lower()
  if 'gototarget' in name_lower:
    return 'go_to_target'
  if 'joystick' in name_lower:
    return 'joystick'
  if 'amp' in name_lower:
    return 'amp_imitation'
  if 'imitation' in name_lower:
    return 'imitation'
  if 'standing' in name_lower:
    return 'standing'
  return 'unknown'


def hydra_to_ml_collections(cfg: DictConfig) -> config_dict.ConfigDict:
  """Convert Hydra DictConfig to ml_collections ConfigDict.

  This conversion is necessary because:
  1. Brax/MuJoCo Playground uses ml_collections internally
  2. Hydra provides better CLI/sweep support
  3. We want both ecosystems to work together

  Args:
    cfg: Hydra DictConfig from config.yaml

  Returns:
    ml_collections ConfigDict with the same structure
  """
  cfg_dict = OmegaConf.to_container(cfg, resolve=True)

  def to_config_dict(d):
    if isinstance(d, dict):
      result = config_dict.ConfigDict()
      for k, v in d.items():
        result[k] = to_config_dict(v)
      return result
    elif isinstance(d, list):
      return [to_config_dict(item) for item in d]
    else:
      return d

  return to_config_dict(cfg_dict)


def _deep_merge_missing(target, source):
  """Add keys from source that don't exist in target (recursive).

  Hydra values take priority. Env-specific defaults (command_config,
  target_config, tracking_sigma, etc.) are preserved from the registry
  default config.
  """
  for key in source:
    if key not in target:
      target[key] = source[key]
    elif (isinstance(target[key], config_dict.ConfigDict)
          and isinstance(source[key], config_dict.ConfigDict)):
      _deep_merge_missing(target[key], source[key])


def build_env_config(cfg: DictConfig) -> config_dict.ConfigDict:
  """Build environment ConfigDict from Hydra config.

  Merges env, motion, reward, noise, and push configs into a single
  ml_collections ConfigDict compatible with Artichar environments.
  Env-specific defaults (command_config for Joystick, target_config
  for GoToTarget, tracking_sigma, etc.) are preserved from the
  registry default config via deep-merge.

  Args:
    cfg: Full Hydra config

  Returns:
    ml_collections ConfigDict for environment initialization
  """
  env_cfg = config_dict.ConfigDict()

  # Environment parameters
  env_cfg.ctrl_dt = cfg.env.ctrl_dt
  env_cfg.sim_dt = cfg.env.sim_dt
  env_cfg.iterations = cfg.env.iterations
  env_cfg.ls_iterations = cfg.env.ls_iterations
  env_cfg.integrator = cfg.env.integrator
  env_cfg.episode_length = cfg.env.episode_length
  env_cfg.action_repeat = cfg.env.action_repeat
  env_cfg.action_scale = cfg.env.action_scale
  env_cfg.residual_ctrl = cfg.env.residual_ctrl
  env_cfg.obs_history_len = cfg.env.obs_history_len
  env_cfg.action_history_len = cfg.env.action_history_len
  env_cfg.soft_joint_pos_limit_factor = cfg.env.soft_joint_pos_limit_factor
  env_cfg.convert_ball_joints_to_hinge = cfg.env.convert_ball_joints_to_hinge
  env_cfg.include_cvel = getattr(cfg.env, 'include_cvel', True)
  env_cfg.impl = cfg.env.impl

  # Motion files (from motion config)
  # ref_data can be a single string or list of strings
  env_cfg.mjcf_file = cfg.motion.mjcf_file
  ref_data = cfg.motion.ref_data
  if OmegaConf.is_list(ref_data):
    # Fully resolve OmegaConf ListConfig to native Python list
    env_cfg.ref_data = OmegaConf.to_container(ref_data, resolve=True)
  elif isinstance(ref_data, (list, tuple)):
    env_cfg.ref_data = list(ref_data)
  else:
    env_cfg.ref_data = ref_data  # Single file path
  env_cfg.naconmax = cfg.motion.naconmax
  env_cfg.njmax = cfg.motion.njmax

  # Noise config
  env_cfg.noise_config = config_dict.ConfigDict()
  env_cfg.noise_config.level = cfg.noise.level
  env_cfg.noise_config.scales = config_dict.ConfigDict()
  env_cfg.noise_config.scales.joint_pos = cfg.noise.scales.joint_pos
  env_cfg.noise_config.scales.joint_vel = cfg.noise.scales.joint_vel
  env_cfg.noise_config.scales.gravity = cfg.noise.scales.gravity
  env_cfg.noise_config.scales.linvel = cfg.noise.scales.linvel
  env_cfg.noise_config.scales.gyro = cfg.noise.scales.gyro

  # Reward config — Hydra scales override, extra params forwarded
  env_cfg.reward_config = config_dict.ConfigDict()
  env_cfg.reward_config.scales = config_dict.ConfigDict()
  for key, value in cfg.reward.scales.items():
    env_cfg.reward_config.scales[key] = value
  env_cfg.reward_config.max_foot_height = cfg.reward.max_foot_height
  env_cfg.reward_config.max_contact_force = cfg.reward.max_contact_force
  # VMP/AMOR reward formulation: "deepmimic" (exp(-k*MSE)) or "raw_l2" (-c*L2)
  if 'formulation' in cfg.reward:
    env_cfg.reward_config.formulation = cfg.reward.formulation
  # Forward optional reward params (tracking_sigma, base_height_target)
  for extra_key in ('tracking_sigma', 'base_height_target'):
    if extra_key in cfg.reward:
      env_cfg.reward_config[extra_key] = cfg.reward[extra_key]

  # BeyondMimic anchor-relative tracking config
  if 'anchor_relative' in cfg.reward:
    ar = cfg.reward.anchor_relative
    env_cfg.reward_config.anchor_relative = config_dict.ConfigDict()
    env_cfg.reward_config.anchor_relative.enable = ar.get('enable', False)
    env_cfg.reward_config.anchor_relative.anchor_weight = ar.get('anchor_weight', 0.5)
    env_cfg.reward_config.anchor_relative.body_weight = ar.get('body_weight', 1.0)
    env_cfg.reward_config.anchor_relative.com_track_z_only = ar.get('com_track_z_only', True)
    env_cfg.reward_config.anchor_relative.com_vel_local_frame = ar.get('com_vel_local_frame', True)
    env_cfg.reward_config.anchor_relative.ee_full_anchor_relative = ar.get('ee_full_anchor_relative', True)
    if ar.get('enable', False):
      print(f"BeyondMimic anchor-relative tracking: anchor_weight={ar.anchor_weight}, body_weight={ar.body_weight}")

  # Transfer robustness
  env_cfg.action_noise_std = cfg.robustness.action_noise_std
  env_cfg.substep_jitter = cfg.robustness.substep_jitter

  # Push config
  env_cfg.push_config = config_dict.ConfigDict()
  env_cfg.push_config.enable = cfg.push.enable
  env_cfg.push_config.interval_range = list(cfg.push.interval_range)
  env_cfg.push_config.magnitude_range = list(cfg.push.magnitude_range)

  # AMP-specific config
  env_cfg.amp = config_dict.ConfigDict()
  env_cfg.amp.include_joint_pos = cfg.amp_obs.include_joint_pos
  env_cfg.amp.include_joint_vel = cfg.amp_obs.include_joint_vel
  env_cfg.amp.include_root_vel = cfg.amp_obs.include_root_vel
  env_cfg.amp.include_root_angvel = cfg.amp_obs.include_root_angvel
  env_cfg.amp.include_ee_pos = cfg.amp_obs.include_ee_pos
  env_cfg.amp.include_ee_vel = cfg.amp_obs.include_ee_vel
  env_cfg.amp.ee_body_names = list(cfg.amp_obs.ee_body_names)
  env_cfg.amp.root_body_id = cfg.amp_obs.root_body_id
  env_cfg.amp.task_reward_weight = cfg.amp.task_reward_weight
  env_cfg.amp.style_reward_weight = cfg.amp.style_reward_weight

  # Style conditioning (forwarded to AMPWrapper via factory functions)
  style_cfg = cfg.get('style', {})
  env_cfg.style = config_dict.ConfigDict()
  env_cfg.style.num_styles = style_cfg.get('num_styles', 0)

  # Multi-motion: per-motion episode sampling + motion_id one-hot in obs
  mm_cfg = cfg.get('multi_motion', {})
  if mm_cfg:
    env_cfg.multi_motion = config_dict.ConfigDict()
    env_cfg.multi_motion.enable = mm_cfg.get('enable', False)

  # AMOR: multi-objective Dirichlet weight sampling
  amor_cfg = cfg.get('amor', {})
  if amor_cfg:
    env_cfg.amor = config_dict.ConfigDict()
    env_cfg.amor.enable = amor_cfg.get('enable', False)
    env_cfg.amor.num_objectives = amor_cfg.get('num_objectives', 7)
    env_cfg.amor.dirichlet_alpha = amor_cfg.get('dirichlet_alpha', 1.0)

  # Deep-merge env-specific defaults from registry (command_config for
  # Joystick, target_config for GoToTarget, etc.). Hydra values already
  # set above take priority; only missing keys are filled from defaults.
  default_cfg = registry.get_default_config(cfg.env.name)
  _deep_merge_missing(env_cfg, default_cfg)

  return env_cfg


@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(cfg: DictConfig) -> None:
  """Run AMP training with Hydra configuration."""

  # Print resolved config
  print("=" * 60)
  print("AMP Training Configuration")
  print("=" * 60)
  print(OmegaConf.to_yaml(cfg))
  print("=" * 60)

  # Build environment config from Hydra config
  env_cfg = build_env_config(cfg)

  # Load environment
  print(f"Loading environment: {cfg.env.name}")
  print(f"  MJCF: {cfg.motion.mjcf_file}")
  print(f"  Motion: {cfg.motion.ref_data}")
  base_env = registry.load(cfg.env.name, config=env_cfg)

  # Create AMP observation config
  amp_obs_config = amp_obs.AMPObsConfig(
      include_joint_pos=cfg.amp_obs.include_joint_pos,
      include_joint_vel=cfg.amp_obs.include_joint_vel,
      include_root_vel=cfg.amp_obs.include_root_vel,
      include_root_angvel=cfg.amp_obs.include_root_angvel,
      include_ee_pos=cfg.amp_obs.include_ee_pos,
      include_ee_vel=cfg.amp_obs.include_ee_vel,
      ee_body_names=tuple(cfg.amp_obs.ee_body_names),
      root_body_id=cfg.amp_obs.root_body_id,
  )

  # Create expert dataset from reference motion
  print("Creating AMP expert dataset from reference motion...")
  # Pass motion boundaries so cross-clip transitions are excluded
  motion_boundaries = getattr(base_env, 'ref_motion_boundaries', None)
  disc_history_frames = cfg.amp.get('disc_history_frames', 2)
  disc_history_steps_raw = cfg.amp.get('disc_history_steps', None)
  # Convert OmegaConf list to plain Python list if present
  disc_history_steps = list(disc_history_steps_raw) if disc_history_steps_raw else None

  expert_ds = amp_dataset.create_amp_dataset(
      ref_data=base_env.ref_data,
      model=base_env.mjx_model,
      mj_model=base_env.mj_model,
      ee_body_names=tuple(cfg.amp_obs.ee_body_names),
      naconmax=cfg.motion.naconmax,
      njmax=cfg.motion.njmax,
      include_ee_pos=cfg.amp_obs.include_ee_pos,
      include_ee_vel=cfg.amp_obs.include_ee_vel,
      motion_boundaries=motion_boundaries,
      disc_history_frames=disc_history_frames,
      disc_history_steps=disc_history_steps,
  )
  # Use the dataset's computed values (dilated mode may override disc_history_frames)
  disc_history_frames = expert_ds.disc_history_frames
  print(f"Expert dataset: {expert_ds.num_frames} transitions, dim={expert_ds.transition_dim}")

  # Dilated history: configure the environment's ring buffer
  if disc_history_steps:
    base_env.set_disc_history_steps(disc_history_steps)
    print(f"Dilated history: steps={disc_history_steps}, "
          f"buffer_size={max(disc_history_steps)+1}, "
          f"{disc_history_frames} frames per disc input")

  # ADD: pass precomputed per-frame reference observations to the training environment
  if cfg.amp.get('use_add', False):
    ref_single_obs = jp.array(expert_ds.single_observations)
    base_env.set_ref_amp_obs(ref_single_obs)
    print(f"ADD mode: Loaded {len(ref_single_obs)} reference single observations")

  # Create AMP observation function
  single_obs_fn, transition_obs_fn, obs_dim, ee_body_ids = amp_obs.create_amp_obs_fn(
      base_env.mjx_model,
      amp_obs_config,
      ee_body_names=cfg.amp_obs.ee_body_names,
  )

  # Set up experiment
  now = datetime.datetime.now()
  timestamp = now.strftime("%Y%m%d-%H%M%S")
  # Handle both single motion and list of motions
  ref_data = cfg.motion.ref_data
  if OmegaConf.is_list(ref_data) or isinstance(ref_data, (list, tuple)):
    motion_name = f"diverse_{len(ref_data)}motions"
  else:
    motion_name = Path(ref_data).stem
  exp_name = f"AMP-{motion_name}-{timestamp}"

  # Use Hydra's output directory
  logdir = epath.Path(hydra.core.hydra_config.HydraConfig.get().runtime.output_dir)
  print(f"Experiment: {exp_name}")
  print(f"Logs: {logdir}")

  # Initialize TensorBoard (always on, except debug mode)
  writer = None
  if not cfg.debug:
    writer = tensorboardX.SummaryWriter(str(logdir))

  # Set up checkpoints
  ckpt_path = logdir / "checkpoints"
  ckpt_path.mkdir(parents=True, exist_ok=True)

  # Set up videos directory
  videos_path = logdir / "videos"
  videos_path.mkdir(parents=True, exist_ok=True)

  # Save configuration (both formats for compatibility)
  with open(ckpt_path / "env_config.json", "w") as f:
    json.dump(env_cfg.to_dict(), f, indent=2)
  with open(ckpt_path / "hydra_config.yaml", "w") as f:
    f.write(OmegaConf.to_yaml(cfg))

  # Create evaluation environment (separate from training env)
  eval_env = registry.load(cfg.env.name, config=env_cfg)

  # ADD: also pass reference observations to eval environment
  if cfg.amp.get('use_add', False) and hasattr(eval_env, 'set_ref_amp_obs'):
    eval_env.set_ref_amp_obs(ref_single_obs)

  # Style conditioning
  num_styles = cfg.get('style', {}).get('num_styles', 0)

  # Create discriminator (with optional style conditioning input)
  disc_activation = cfg.amp.get('discriminator_activation', 'relu')
  disc_dropout_rate = cfg.amp.get('disc_dropout_rate', 0.0)
  use_diff_normalizer = cfg.amp.get('use_diff_normalizer', False)
  discriminator = amp_module.AMPDiscriminator(
      hidden_dims=tuple(cfg.amp.discriminator_hidden_dims),
      normalize_input=True,
      num_styles=num_styles,
      activation=disc_activation,
      dropout_rate=disc_dropout_rate,
      use_diff_normalizer=use_diff_normalizer,
  )
  if disc_dropout_rate > 0.0:
    print(f"Discriminator dropout: {disc_dropout_rate}")
  if use_diff_normalizer:
    print("Discriminator normalization: DiffNormalizer (mean-abs)")

  # Initialize discriminator (deterministic=True for init, no dropout RNG needed)
  rng = jax.random.PRNGKey(cfg.training.seed)
  rng, disc_init_rng = jax.random.split(rng)
  disc_dummy = jp.zeros((1, expert_ds.transition_dim))
  disc_style_dummy = jp.zeros((1, num_styles)) if num_styles > 0 else None
  disc_params = discriminator.init(
      disc_init_rng, disc_dummy, style_one_hot=disc_style_dummy,
      deterministic=True,
  )

  times = [time.monotonic()]

  # Initialize early stopping monitor (disabled in debug mode)
  es_config = cfg.get('early_stopping', {})
  early_stopping_enabled = es_config.get('enable', True) and not cfg.debug
  early_stopping_monitor = None

  if early_stopping_enabled:
    early_stopping_monitor = EarlyStoppingMonitor(
        patience=es_config.get('patience', 10),
        min_improvement=es_config.get('min_improvement', 0.01),
        max_loss=es_config.get('max_loss', 1e6),
        check_nan=es_config.get('check_nan', True),
        check_plateau=es_config.get('check_plateau', True),
        check_divergence=es_config.get('check_divergence', True),
        verbose=True,
    )
    logging.info(
        f"Early stopping enabled: patience={early_stopping_monitor.patience}, "
        f"min_improvement={early_stopping_monitor.min_improvement:.1%}"
    )

  variance_monitor = MetricsVarianceMonitor()

  def progress_fn(num_steps: int, metrics: Dict):
    """Progress callback with AMP metrics and early stopping."""
    times.append(time.monotonic())

    # Add AMP-specific metrics
    metrics['amp/style_reward_scale'] = cfg.amp.style_reward_scale
    metrics['amp/task_weight'] = cfg.amp.task_reward_weight
    metrics['amp/style_weight'] = cfg.amp.style_reward_weight

    # Track _std metrics silently; returns dict without _std keys for logging
    filtered = variance_monitor.update(metrics)

    # Log to TensorBoard
    if writer is not None:
      for key, value in filtered.items():
        writer.add_scalar(key, value, num_steps)
      writer.flush()

    # Console logging + checkpoint pruning
    if 'eval/episode_reward' in metrics:
      elapsed = times[-1] - times[0]
      sps = num_steps / elapsed if elapsed > 0 else 0
      print(
          f"Step {num_steps:,}: reward={metrics['eval/episode_reward']:.3f} "
          f"({sps:.0f} steps/s)"
      )
      _prune_checkpoints(metrics['eval/episode_reward'], num_steps)

    # Early stopping check
    if early_stopping_monitor is not None:
      early_stopping_monitor.check(metrics)

  def _draw_target_marker(scn, pos, rgba=None, radius=0.15):
    """Draw a sphere marker at the target position in the MuJoCo scene."""
    if rgba is None:
      rgba = [0.2, 0.6, 0.2, 0.6]
    scn.ngeom += 1
    mujoco.mjv_initGeom(
        geom=scn.geoms[scn.ngeom - 1],
        type=mujoco.mjtGeom.mjGEOM_SPHERE.value,
        size=np.array([radius, 0, 0]),
        pos=np.asarray(pos, dtype=np.float64),
        mat=np.eye(3).flatten(),
        rgba=np.asarray(rgba, dtype=np.float32),
    )
    scn.geoms[scn.ngeom - 1].category = mujoco.mjtCatBit.mjCAT_DECOR

  # Track best checkpoint for pruning (keep best N + latest)
  _best_checkpoints: list[tuple[float, int]] = []  # (reward, step) sorted desc
  _keep_best_n = cfg.training.get('keep_best_n', 0)  # 0 = keep all

  def _prune_checkpoints(current_reward: float, current_step: int):
    """Keep only the best N checkpoints + the latest. Remove the rest."""
    if _keep_best_n <= 0:
      return
    _best_checkpoints.append((current_reward, current_step))
    _best_checkpoints.sort(key=lambda x: x[0], reverse=True)
    # Steps to keep: top N by reward + the current (latest)
    keep_steps = {s for _, s in _best_checkpoints[:_keep_best_n]}
    keep_steps.add(current_step)
    # Remove checkpoints not in keep set
    for _, step in _best_checkpoints:
      if step not in keep_steps:
        ckpt_dir = ckpt_path / f'{step:012d}'
        if ckpt_dir.exists():
          import shutil
          shutil.rmtree(ckpt_dir)
          logging.info(f'Pruned checkpoint {step:,} (keeping best {_keep_best_n} + latest)')
    _best_checkpoints[:] = [(r, s) for r, s in _best_checkpoints if s in keep_steps]

  def policy_params_fn(current_step, make_policy, params, **kwargs):
    """Policy checkpoint callback with video rendering and checkpoint pruning."""
    print(f"Step {current_step:,}: Saving checkpoint")

    # Skip video rendering if utils not available or not enough videos requested
    if create_mj_video is None or cfg.training.num_videos < 1:
      return

    # Create inference function
    inference_fn = make_policy(params, deterministic=True)
    jit_inference_fn = jax.jit(inference_fn)

    # Detect task type for eval video customization
    task_type = _detect_task_type(cfg.env.name)
    is_joystick = task_type == 'joystick'
    is_go_to_target = task_type == 'go_to_target'
    eval_length = 200

    # Scripted joystick commands: slow → medium → fast → turn left → lateral → turn right
    if is_joystick:
      scripted_cmds = jp.array([
          [0.3, 0.0, 0.0],   # 0-39: slow forward
          [0.7, 0.0, 0.0],   # 40-79: medium forward
          [1.0, 0.0, 0.0],   # 80-109: fast forward
          [0.5, 0.0, 0.8],   # 110-139: turn left while walking
          [0.3, 0.4, 0.0],   # 140-169: lateral movement
          [0.5, 0.0, -0.8],  # 170-199: turn right while walking
      ])
      cmd_boundaries = jp.array([0, 40, 80, 110, 140, 170, eval_length])

      def _get_scripted_cmd(step_idx):
        """Return scripted command for the given step index."""
        segment = jp.searchsorted(cmd_boundaries[1:], step_idx, side='right')
        return scripted_cmds[segment]

    # Run evaluation rollouts
    def do_rollout(rng, state):
      empty_data = state.data.__class__(
          **{k: None for k in state.data.__annotations__}
      )
      empty_traj = state.__class__(**{k: None for k in state.__annotations__})
      empty_traj = empty_traj.replace(data=empty_data)

      def step(carry, step_idx):
        state, rng = carry

        # Override joystick command with scripted sequence
        if is_joystick:
          state.info["command"] = _get_scripted_cmd(step_idx)
          state.info["steps_until_next_cmd"] = jp.int32(9999)

        # For GoToTarget, set target 5m away on first step
        if is_go_to_target:
          root_xy = state.data.qpos[:2]
          rng, target_rng = jax.random.split(rng)
          angle = jax.random.uniform(target_rng, minval=-jp.pi, maxval=jp.pi)
          new_target = root_xy + 5.0 * jp.array([jp.cos(angle), jp.sin(angle)])
          new_yaw = jax.random.uniform(target_rng, minval=-jp.pi, maxval=jp.pi)
          # Only set target at step 0 (keep subsequent targets from env resampling)
          state.info["target_pos"] = jp.where(
              step_idx == 0, new_target, state.info["target_pos"])
          state.info["target_yaw"] = jp.where(
              step_idx == 0, new_yaw, state.info["target_yaw"])

        rng, act_key = jax.random.split(rng)
        act = jit_inference_fn(state.obs, act_key)[0]
        state = eval_env.step(state, act)
        traj_data = empty_traj.tree_replace({
            "data.qpos": state.data.qpos,
            "data.qvel": state.data.qvel,
            "data.time": state.data.time,
            "data.ctrl": state.data.ctrl,
            "data.mocap_pos": state.data.mocap_pos,
            "data.mocap_quat": state.data.mocap_quat,
            "data.xfrc_applied": state.data.xfrc_applied,
            "data.site_xpos": state.data.site_xpos,
            "data.site_xmat": state.data.site_xmat,
            "done": state.done,
            "info": state.info,
            "reward": state.reward,
        })
        return (state, rng), traj_data

      _, traj = jax.lax.scan(
          step,
          (state, rng),
          jp.arange(eval_length),
          length=eval_length,
      )
      return traj

    # Generate rollouts
    num_videos = cfg.training.num_videos
    rng_keys = jax.random.split(jax.random.PRNGKey(cfg.training.seed + current_step), num_videos)
    reset_states = jax.jit(jax.vmap(eval_env.reset))(rng_keys)
    traj_stacked = jax.jit(jax.vmap(do_rollout))(rng_keys, reset_states)

    # Convert to list of trajectories
    trajectories = []
    for i in range(num_videos):
      t = jax.tree.map(lambda x, i=i: x[i], traj_stacked)
      trajectories.append([
          jax.tree.map(lambda x, j=j: x[j], t)
          for j in range(eval_length)
      ])

    # Render and save videos
    for i, rollout in enumerate(trajectories):
      cameras = [eval_env._mj_model.camera(c).name for c in range(eval_env._mj_model.ncam)]
      if len(cameras) < 2:
        cameras = [-1] + cameras  # Add freeview camera

      _scene_option = scene_option
      _scene_option.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = False

      # Build per-frame scene modification functions
      modify_scene_fns = []
      for j in range(len(rollout)):
        fns_for_frame = []

        # Draw joystick command arrow
        if is_joystick and "command" in rollout[j].info:
          xyz = np.array(rollout[j].data.site_xpos[eval_env._pelvis_imu_site_id])
          xyz += np.array([0, 0.1, 0.3])
          x_axis = rollout[j].data.site_xmat[eval_env._pelvis_imu_site_id, 0]
          yaw = -np.arctan2(x_axis[1], x_axis[0])
          cmd = np.array(rollout[j].info["command"])
          fns_for_frame.append(functools.partial(
              draw_joystick_command,
              cmd=cmd,
              xyz=xyz,
              theta=yaw,
              scl=max(float(np.linalg.norm(cmd[:2])), 0.1),
              rgba=[0.6, 0.2, 0.2, 0.8],
          ))

        # Draw target marker for GoToTarget
        if is_go_to_target and "target_pos" in rollout[j].info:
          target_xy = np.array(rollout[j].info["target_pos"])
          target_pos = np.array([target_xy[0], target_xy[1], 0.5])
          fns_for_frame.append(functools.partial(
              _draw_target_marker, pos=target_pos,
              rgba=[0.2, 0.6, 0.2, 0.6],
          ))

        if fns_for_frame:
          def _combined(scn, _fns=fns_for_frame):
            for fn in _fns:
              fn(scn)
          modify_scene_fns.append(_combined)
        else:
          modify_scene_fns.append(lambda scn: None)

      frames = create_mj_video(
          eval_env.mj_model,
          rollout,
          eval_env.ref_data if hasattr(eval_env, 'ref_data') else None,
          cfg.motion.ref_data if hasattr(eval_env, 'ref_data') else None,
          render_every=1,
          _scene_option=_scene_option,
          modify_scene_fns=modify_scene_fns,
          cameras=cameras[:3],
          height=360, width=960,
      )

      fps = 1.0 / eval_env.dt
      vid_name = f'{videos_path}/step_{current_step:08d}_{i}.mp4'
      media.write_video(vid_name, frames, fps=fps, qp=26)
      logging.info(f'Step {current_step}. Video written to {vid_name}. {len(frames)} frames at {fps:.1f}fps.')

      # Log video to TensorBoard
      if writer is not None:
        frames_tb = np.expand_dims(np.moveaxis(np.array(frames), 3, 1), axis=0)
        writer.add_video(f'video_{i}', frames_tb, global_step=current_step, fps=fps)

  # PPO training parameters from Hydra config
  ppo_params = {
      'num_timesteps': cfg.ppo.num_timesteps,
      'episode_length': cfg.ppo.episode_length,
      'num_envs': cfg.ppo.num_envs,
      'num_evals': cfg.training.num_evals,
      'learning_rate': cfg.ppo.learning_rate,
      'entropy_cost': cfg.ppo.entropy_cost,
      'discounting': cfg.ppo.discounting,
      'unroll_length': cfg.ppo.unroll_length,
      'batch_size': cfg.ppo.batch_size,
      'num_minibatches': cfg.ppo.num_minibatches,
      'num_updates_per_batch': cfg.ppo.num_updates_per_batch,
      'reward_scaling': cfg.ppo.reward_scaling,
      'normalize_observations': cfg.ppo.normalize_observations,
      'seed': cfg.training.seed,
  }

  # Debug mode: override everything needed for fast iteration on any config
  if cfg.debug:
    print("DEBUG MODE: Using reduced parameters")
    ppo_params['num_timesteps'] = 1000
    ppo_params['num_envs'] = 16
    ppo_params['num_evals'] = 2
    ppo_params['batch_size'] = 16
    ppo_params['num_minibatches'] = 2

  # Network factory — use dropout-enabled variant when policy_dropout_rate > 0
  policy_dropout_rate = cfg.amp.get('policy_dropout_rate', 0.0)
  if policy_dropout_rate > 0.0:
    print(f"Policy dropout: {policy_dropout_rate}")
    network_factory = functools.partial(
        amp_module.make_ppo_networks_with_dropout,
        policy_hidden_layer_sizes=tuple(cfg.network.policy_hidden_layer_sizes),
        value_hidden_layer_sizes=tuple(cfg.network.value_hidden_layer_sizes),
        policy_dropout_rate=policy_dropout_rate,
    )
  else:
    network_factory = functools.partial(
        ppo_networks.make_ppo_networks,
        policy_hidden_layer_sizes=tuple(cfg.network.policy_hidden_layer_sizes),
        value_hidden_layer_sizes=tuple(cfg.network.value_hidden_layer_sizes),
    )

  print("\nStarting AMP training...")
  print(f"  Timesteps: {ppo_params['num_timesteps']:,}")
  print(f"  Environments: {ppo_params['num_envs']}")
  print(f"  Batch size: {ppo_params['batch_size']}")
  print(f"  Style reward scale: {cfg.amp.style_reward_scale}")
  print(f"  Task weight: {cfg.amp.task_reward_weight}")
  if num_styles > 0:
    style_names = list(cfg.get('style', {}).get('style_names', []))
    print(f"  Style conditioning: {num_styles} styles")
    if style_names:
      print(f"    Styles: {style_names}")
  if early_stopping_enabled:
    print(f"  Early stopping: patience={es_config.get('patience', 10)}")
  print()

  # Train with PPO + AMP discriminator
  early_stopped = False
  early_stop_reason = None

  try:
    # Domain randomization (friction, mass, armature per env instance)
    randomization_fn = None
    if cfg.robustness.get('domain_randomization', False):
      randomization_fn = registry.get_domain_randomizer(cfg.env.name)
      if randomization_fn:
        print(f"Domain randomization enabled for {cfg.env.name}")

    # Resume from checkpoint if specified
    restore_path = cfg.training.get('restore_checkpoint_path', None)
    if restore_path:
      print(f"Restoring from checkpoint: {restore_path}")

    make_inference_fn, params, metrics = ppo_amp_train.train(
        environment=base_env,
        progress_fn=progress_fn,
        policy_params_fn=policy_params_fn,
        network_factory=network_factory,
        wrap_env_fn=wrapper.wrap_for_brax_training,
        randomization_fn=randomization_fn,
        save_checkpoint_path=ckpt_path,
        restore_checkpoint_path=restore_path,
        # AMP-specific parameters
        discriminator=discriminator,
        disc_init_params=disc_params,
        disc_learning_rate=cfg.amp.discriminator_lr,
        expert_dataset=expert_ds,
        amp_transition_dim=expert_ds.transition_dim,
        style_reward_scale=cfg.amp.style_reward_scale,
        task_reward_weight=cfg.amp.task_reward_weight,
        style_reward_weight=cfg.amp.style_reward_weight,
        gradient_penalty_weight=cfg.amp.gradient_penalty,
        logit_regularization=cfg.amp.logit_regularization,
        use_mimickit_reward=cfg.amp.use_mimickit_reward,
        use_mimickit_loss=cfg.amp.use_mimickit_loss,
        disc_logit_reg=cfg.amp.disc_logit_reg,
        disc_weight_decay=cfg.amp.disc_weight_decay,
        r2_gradient_penalty_weight=cfg.amp.get('r2_gradient_penalty', 0.0),
        label_smoothing=cfg.amp.get('label_smoothing', 0.0),
        disc_adam_b1=cfg.amp.get('disc_adam_b1', 0.9),
        num_styles=num_styles,
        contrastive_weight=cfg.amp.get('contrastive_weight', 0.0),
        contrastive_temperature=cfg.amp.get('contrastive_temperature', 0.1),
        use_add=cfg.amp.get('use_add', False),
        add_expert_noise_std=cfg.amp.get('add_expert_noise_std', 0.0),
        ref_noise_std=cfg.amp.get('ref_noise_std', 0.0),
        disc_history_frames=disc_history_frames,
        disc_history_steps=disc_history_steps,
        disc_dropout_rate=disc_dropout_rate,
        policy_dropout_rate=policy_dropout_rate,
        **ppo_params,
    )
  except EarlyStoppingError as e:
    early_stopped = True
    early_stop_reason = e.reason
    logging.warning(f"Early stopping triggered: {e.reason}")
    print(f"\n{'=' * 60}")
    print(f"EARLY STOPPING: {e.reason}")
    if early_stopping_monitor:
      summary = early_stopping_monitor.get_summary()
      print(f"  Evaluations completed: {summary['eval_count']}")
      print(f"  Best reward achieved: {summary['best_reward']:.3f}")
    print(f"{'=' * 60}\n")

  elapsed = time.monotonic() - times[0]
  print("\n" + "=" * 60)
  if early_stopped:
    print(f"Training stopped early: {early_stop_reason}")
  else:
    print("Training complete!")
  print(f"Total time: {elapsed:.1f}s")
  print(f"Checkpoints saved to: {ckpt_path}")
  if early_stopping_monitor:
    summary = early_stopping_monitor.get_summary()
    print(f"Final best reward: {summary['best_reward']:.3f}")
  print("=" * 60)

  # Export ONNX + generate Unity C# (only when training completed normally)
  if not cfg.debug and not early_stopped:
    try:
      from types import SimpleNamespace
      from utils import convert_brax_to_onnx

      # Build a namespace matching what convert_brax_to_onnx expects
      ppo_params_ns = SimpleNamespace(
          network_factory=SimpleNamespace(
              policy_hidden_layer_sizes=tuple(cfg.network.policy_hidden_layer_sizes),
          ),
          action_repeat=cfg.env.action_repeat,
          num_timesteps=cfg.ppo.num_timesteps,
          episode_length=cfg.ppo.episode_length,
          normalize_observations=cfg.ppo.normalize_observations,
      )

      task_type = _detect_task_type(cfg.env.name)
      extra_metadata = {
          'training_type': 'amp',
          'task_type': task_type,
          'amp_style_reward_scale': cfg.amp.style_reward_scale,
          'amp_task_weight': cfg.amp.task_reward_weight,
          'amp_style_weight': cfg.amp.style_reward_weight,
          'num_styles': num_styles,
      }

      convert_brax_to_onnx(
          env_name=cfg.env.name,
          env=eval_env,
          ppo_params=ppo_params_ns,
          params=params,
          ckpt_path=ckpt_path,
          validate=True,
          extra_metadata=extra_metadata,
      )
    except Exception as e:
      logging.warning(f"ONNX export failed: {e}")

  # Run reference rollout for metrics validation pipeline.
  # Build a noise-off eval env so the rollout matches eval_policy.py (CPU
  # MuJoCo C) and the Unity headless test exactly. base_env has training-time
  # obs noise (~0.1), action noise, and push perturbations active, which would
  # drag the MJX trajectory ~0.04 AFI below CPU/Unity.
  validation_metrics = {}
  if not early_stopped:
    try:
      eval_only_cfg = env_cfg.copy_and_resolve_references()
      if 'noise_config' in eval_only_cfg and 'level' in eval_only_cfg.noise_config:
        eval_only_cfg.noise_config.level = 0.0
      if 'action_noise_std' in eval_only_cfg:
        eval_only_cfg.action_noise_std = 0.0
      if 'push_config' in eval_only_cfg and 'enable' in eval_only_cfg.push_config:
        eval_only_cfg.push_config.enable = False
      eval_only_env = registry.load(cfg.env.name, config=eval_only_cfg)
      ref_metrics = run_reference_rollout(
          env=eval_only_env,
          make_inference_fn=make_inference_fn,
          params=params,
          cfg=cfg,
          ckpt_path=ckpt_path,
      )
      validation_metrics = {
          f'validation/{k}': v['mean'] if isinstance(v, dict) else v
          for k, v in ref_metrics.get('aggregate', {}).items()
      }
    except Exception as e:
      logging.warning(f"Reference rollout failed: {e}")
      import traceback; traceback.print_exc()

  # Variance report (always printed, even in debug)
  variance_monitor.final_report()

  # Log final summary to TensorBoard
  if writer is not None:
    final_step = cfg.ppo.num_timesteps
    if early_stopped:
      writer.add_scalar('early_stopping/triggered', 1, final_step)
    for k, v in variance_monitor.get_final_summary().items():
      writer.add_scalar(f'final/{k}', v, final_step)
    for k, v in validation_metrics.items():
      writer.add_scalar(f'validation/{k}', v, final_step)
    writer.close()


if __name__ == "__main__":
  # Intercept --debug flag before Hydra parses args
  # This allows: python train_artichar_amp.py --config-name=release_amp_mm --debug
  if '--debug' in sys.argv:
    sys.argv.remove('--debug')
    sys.argv.append('debug=true')
  main()
