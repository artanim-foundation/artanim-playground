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
"""Train a PPO agent on the Artichar DeepMimic and Joystick environments."""

import sys
from pathlib import Path

# Add parent directory to path to import utils
sys.path.insert(0, str(Path(__file__).parent.parent))
from utils import *

import datetime
import functools
import json
import math
import os
import time
from typing import Tuple

from absl import app
from absl import flags
from absl import logging
from etils import epath

from brax import envs
from brax.training import types
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.agents.ppo import networks_vision as ppo_networks_vision
from brax.training.agents.ppo import train as ppo
import jax
import jax.numpy as jp
import mediapy as media
from ml_collections import config_dict
import mujoco
import mujoco_playground
from mujoco_playground import registry
from mujoco_playground import wrapper
from mujoco_playground.config import dm_control_suite_params
from mujoco_playground.config import locomotion_params
from mujoco_playground.config import manipulation_params
from mujoco_playground._src.locomotion import artichar  # registers the envs
from learning import artichar_params
import tensorboardX
try:
  import wandb
except ImportError:
  wandb = None
import warp


_ENV_NAME = flags.DEFINE_string(
    "env_name",
    "LeapCubeReorient",
    f"Name of the environment. One of {', '.join(registry.ALL_ENVS)}",
)
_IMPL = flags.DEFINE_enum("impl", "jax", ["jax", "warp"], "MJX implementation")
_VISION = flags.DEFINE_boolean("vision", False, "Use vision input")
_LOAD_CHECKPOINT_PATH = flags.DEFINE_string(
    "load_checkpoint_path", None, "Path to load checkpoint from"
)
_SUFFIX = flags.DEFINE_string("suffix", None, "Suffix for the experiment name")
_PLAY_ONLY = flags.DEFINE_boolean(
    "play_only", False, "If true, only play with the model and do not train"
)
_DEBUG = flags.DEFINE_boolean(
    "debug", False, "Debug mode"
)
_USE_WANDB = flags.DEFINE_boolean(
    "use_wandb", False,
    "Use Weights & Biases for logging (ignored in play-only mode)",
)
_USE_TB = flags.DEFINE_boolean(
    "use_tb", True, "Use TensorBoard for logging (ignored in play-only mode)"
)
_DOMAIN_RANDOMIZATION = flags.DEFINE_boolean(
    "domain_randomization", False, "Use domain randomization"
)
_ACTION_NOISE_STD = flags.DEFINE_float(
    "action_noise_std", None, "Action noise σ for transfer robustness (0.03 recommended)"
)
_SUBSTEP_JITTER = flags.DEFINE_integer(
    "substep_jitter", None, "Substep jitter ±N for transfer robustness (1 recommended)"
)
_CTRL_DT = flags.DEFINE_float(
    "ctrl_dt", None, "Control dt override (0.024 matches AMP, reduces transfer gap)"
)
_NOISE_LEVEL = flags.DEFINE_float(
    "noise_level", None, "Observation noise level override (0.3 = robust, default 0.1)"
)
_TRACKING_LIN_VEL = flags.DEFINE_float(
    "tracking_lin_vel", None, "Tracking linear velocity reward scale"
)
_TRACKING_ANG_VEL = flags.DEFINE_float(
    "tracking_ang_vel", None, "Tracking angular velocity reward scale"
)
_TRACKING_SIGMA = flags.DEFINE_float(
    "tracking_sigma", None, "Tracking reward sigma (sharpness)"
)
_MJCF_FILE = flags.DEFINE_string(
    "mjcf_file", None, "MJCF file override (avoids patching imitation.py)"
)
_REF_DATA = flags.DEFINE_string(
    "ref_data", None, "Reference data CSV override (avoids patching imitation.py)"
)
# Joystick improvement experiment flags
_SMOOTHNESS_JERK = flags.DEFINE_float(
    "smoothness_jerk", None, "Smoothness jerk penalty scale (e.g. -0.01)"
)
_IMITATION_POS_SCALE = flags.DEFINE_float(
    "imitation_pos_scale", None, "Override imitation_pos scale (default 5.0)"
)
_ACTION_SCALE = flags.DEFINE_float(
    "action_scale", None, "Action scale (default 1.0, G1:0.5, H1Gait:0.6)")
_ACTION_RATE = flags.DEFINE_float(
    "action_rate", None, "Action rate penalty scale (default -0.002)")
_IMITATION_UPPER_SCALE = flags.DEFINE_float(
    "imitation_upper_scale", None, "Upper body imitation weight multiplier"
)
_IMITATION_LOWER_SCALE = flags.DEFINE_float(
    "imitation_lower_scale", None, "Lower body imitation weight multiplier"
)
_JOYSTICK_MODE = flags.DEFINE_string(
    "joystick_mode", None, "Joystick mode: tracking, dir_speed, path_frame"
)
_CONTACT_SCHEDULE = flags.DEFINE_float(
    "contact_schedule", None, "Contact schedule reward scale (e.g. 2.0)"
)
_ALIVE_BONUS = flags.DEFINE_float(
    "alive_bonus", None, "Alive bonus scale override"
)
# Joystick v2 flags — BeyondMimic anchor-relative + phase-speed coupling
_ANCHOR_RELATIVE = flags.DEFINE_boolean(
    "anchor_relative", False, "BeyondMimic anchor-relative tracking (com_z_only, com_vel_local, ee_anchor)"
)
_EXCLUDE_ROOT_VEL = flags.DEFINE_boolean(
    "exclude_root_vel", False, "Exclude root 6DOF from imitation_vel reward"
)
_PHASE_SPEED = flags.DEFINE_boolean(
    "phase_speed", False, "Scale ref playback speed by commanded velocity magnitude"
)
_IMITATION_COM_SCALE = flags.DEFINE_float(
    "imitation_com_scale", None, "Override imitation_com scale (0.0 to disable)"
)
_TRACKING_LIN_VEL_SCALE = flags.DEFINE_float(
    "tracking_lin_vel_scale", None, "Override tracking_lin_vel scale"
)
_TRACKING_ANG_VEL_SCALE = flags.DEFINE_float(
    "tracking_ang_vel_scale", None, "Override tracking_ang_vel scale"
)
# Joystick v3 flags — Path Frame (BDX/Olaf-style velocity control)
_PATH_FRAME = flags.DEFINE_boolean(
    "path_frame", False, "Olaf-style path frame: velocity cmd → PF position → imitation rewards"
)
_PATH_FRAME_MAX_DIST = flags.DEFINE_float(
    "path_frame_max_dist", 0.5, "Max distance (m) path frame can lead ahead of torso"
)
_PATH_FRAME_COM_SCALE = flags.DEFINE_float(
    "path_frame_com_scale", 5.0, "COM reward kernel: exp(-scale * dist²). Lower=softer gradient at distance"
)
_PATH_FRAME_KEEP_LIN_VEL = flags.DEFINE_boolean(
    "path_frame_keep_lin_vel", False, "Keep tracking_lin_vel active in path_frame mode (hybrid: PF heading + lin vel tracking)"
)
_PF_COM_AUXILIARY = flags.DEFINE_float(
    "pf_com_auxiliary", None, "PF COM as auxiliary reward scale (v2+PF hybrid). Runs PF integration + adds PF COM reward alongside normal tracking."
)
# Architecture experiments — action smoothing and temporal context
_ACTION_EMA_ALPHA = flags.DEFINE_float(
    "action_ema_alpha", None, "Action EMA alpha (0=off, 0.3=strong smoothing, 0.5=light). Structural IIR low-pass on actions."
)
_ACTION_HIST_IN_POLICY = flags.DEFINE_boolean(
    "action_hist_in_policy", False, "Use 3-step action_history in policy obs instead of last_act (191→285 dims)"
)
# Wounded Joystick curriculum + phase improvements
_CMD_SMOOTHING = flags.DEFINE_float(
    "cmd_smoothing", 0.0, "Command smoothing half-life in seconds (0=off, 0.5=recommended). Exponential filter on joystick commands."
)
_BIDIR_PHASE = flags.DEFINE_boolean(
    "bidir_phase", False, "Bidirectional phase: sign speed ratio by cmd projection onto ref forward dir (stop/reverse/strafe)"
)
_CURRICULUM = flags.DEFINE_string(
    "curriculum", None, "Curriculum schedule: 'wounded' for progressive command difficulty (5 stages over training)"
)
_SEED = flags.DEFINE_integer("seed", 1, "Random seed")
_NUM_TIMESTEPS = flags.DEFINE_integer(
    "num_timesteps", 1_000_000, "Number of timesteps"
)
_NUM_VIDEOS = flags.DEFINE_integer(
    "num_videos", 1, "Number of videos to record after training."
)
_NUM_EVALS = flags.DEFINE_integer("num_evals", 5, "Number of evaluations")
_REWARD_SCALING = flags.DEFINE_float("reward_scaling", 0.1, "Reward scaling")
_EPISODE_LENGTH = flags.DEFINE_integer("episode_length", 1000, "Episode length")
_NORMALIZE_OBSERVATIONS = flags.DEFINE_boolean(
    "normalize_observations", True, "Normalize observations"
)
_ACTION_REPEAT = flags.DEFINE_integer("action_repeat", 1, "Action repeat")
_UNROLL_LENGTH = flags.DEFINE_integer("unroll_length", 10, "Unroll length")
_NUM_MINIBATCHES = flags.DEFINE_integer(
    "num_minibatches", 8, "Number of minibatches"
)
_NUM_UPDATES_PER_BATCH = flags.DEFINE_integer(
    "num_updates_per_batch", 8, "Number of updates per batch"
)
_DISCOUNTING = flags.DEFINE_float("discounting", 0.97, "Discounting")
_LEARNING_RATE = flags.DEFINE_float("learning_rate", 5e-4, "Learning rate")
_ENTROPY_COST = flags.DEFINE_float("entropy_cost", 5e-3, "Entropy cost")
_NUM_ENVS = flags.DEFINE_integer("num_envs", 1024, "Number of environments")
_NUM_EVAL_ENVS = flags.DEFINE_integer(
    "num_eval_envs", 128, "Number of evaluation environments"
)
_BATCH_SIZE = flags.DEFINE_integer("batch_size", 256, "Batch size")
_MAX_GRAD_NORM = flags.DEFINE_float("max_grad_norm", 1.0, "Max grad norm")
_CLIPPING_EPSILON = flags.DEFINE_float(
    "clipping_epsilon", 0.2, "Clipping epsilon for PPO"
)
_POLICY_HIDDEN_LAYER_SIZES = flags.DEFINE_list(
    "policy_hidden_layer_sizes",
    [64, 64, 64],
    "Policy hidden layer sizes",
)
_VALUE_HIDDEN_LAYER_SIZES = flags.DEFINE_list(
    "value_hidden_layer_sizes",
    [64, 64, 64],
    "Value hidden layer sizes",
)
_POLICY_OBS_KEY = flags.DEFINE_string(
    "policy_obs_key", "state", "Policy obs key"
)
_VALUE_OBS_KEY = flags.DEFINE_string("value_obs_key", "state", "Value obs key")
_RSCOPE_ENVS = flags.DEFINE_integer(
    "rscope_envs",
    None,
    "Number of parallel environment rollouts to save for the rscope viewer",
)
_DETERMINISTIC_RSCOPE = flags.DEFINE_boolean(
    "deterministic_rscope",
    True,
    "Run deterministic rollouts for the rscope viewer",
)
_RUN_EVALS = flags.DEFINE_boolean(
    "run_evals",
    True,
    "Run evaluation rollouts between policy updates.",
)
_LOG_TRAINING_METRICS = flags.DEFINE_boolean(
    "log_training_metrics",
    False,
    "Whether to log training metrics and callback to progress_fn. Significantly"
    " slows down training if too frequent.",
)
_TRAINING_METRICS_STEPS = flags.DEFINE_integer(
    "training_metrics_steps",
    1_000_000,
    "Number of steps between logging training metrics. Increase if training"
    " experiences slowdown.",
)


def get_rl_config(env_name: str) -> config_dict.ConfigDict:
  impl = None
  if _IMPL.present:
    impl = _IMPL.value
  if env_name in mujoco_playground.manipulation._envs:
    if _VISION.value:
      return manipulation_params.brax_vision_ppo_config(env_name, impl)
    return manipulation_params.brax_ppo_config(env_name, impl)
  elif env_name.startswith("Artichar"):
    return artichar_params.brax_ppo_config(env_name, impl)
  elif env_name in mujoco_playground.locomotion._envs:
    return locomotion_params.brax_ppo_config(env_name, impl)
  elif env_name in mujoco_playground.dm_control_suite._envs:
    if _VISION.value:
      return dm_control_suite_params.brax_vision_ppo_config(
          env_name, impl
      )
    return dm_control_suite_params.brax_ppo_config(env_name, impl)

  raise ValueError(f"Env {env_name} not found in {registry.ALL_ENVS}.")


def rscope_fn(full_states, obs, rew, done):
  """
  All arrays are of shape (unroll_length, rscope_envs, ...)
  full_states: dict with keys 'qpos', 'qvel', 'time', 'metrics'
  obs: nd.array or dict obs based on env configuration
  rew: nd.array rewards
  done: nd.array done flags
  """
  # Calculate cumulative rewards per episode, stopping at first done flag
  done_mask = jp.cumsum(done, axis=0)
  valid_rewards = rew * (done_mask == 0)
  episode_rewards = jp.sum(valid_rewards, axis=0)
  logging.info(
      "Collected rscope rollouts with reward"
      f" {episode_rewards.mean():.3f} +- {episode_rewards.std():.3f}"
  )


def main(argv):
  """Run training and evaluation for the specified environment."""

  del argv

  # Load environment configuration
  env_cfg = registry.get_default_config(_ENV_NAME.value)
  if _IMPL.present:
    env_cfg["impl"] = _IMPL.value
  if env_cfg["impl"] == "jax":  # Fix precision issue with Ampere architecture
    jax.config.update("jax_default_matmul_precision", "highest")
    logging.warning("jax_default_matmul_precision set to highest")

  ppo_params = get_rl_config(_ENV_NAME.value)

  if _NUM_TIMESTEPS.present:
    ppo_params.num_timesteps = _NUM_TIMESTEPS.value
  if _PLAY_ONLY.present:
    ppo_params.num_timesteps = 0
  if _NUM_EVALS.present:
    ppo_params.num_evals = _NUM_EVALS.value
  if _REWARD_SCALING.present:
    ppo_params.reward_scaling = _REWARD_SCALING.value
  if _EPISODE_LENGTH.present:
    ppo_params.episode_length = _EPISODE_LENGTH.value
  if _NORMALIZE_OBSERVATIONS.present:
    ppo_params.normalize_observations = _NORMALIZE_OBSERVATIONS.value
  if _ACTION_REPEAT.present:
    ppo_params.action_repeat = _ACTION_REPEAT.value
  if _UNROLL_LENGTH.present:
    ppo_params.unroll_length = _UNROLL_LENGTH.value
  if _NUM_MINIBATCHES.present:
    ppo_params.num_minibatches = _NUM_MINIBATCHES.value
  if _NUM_UPDATES_PER_BATCH.present:
    ppo_params.num_updates_per_batch = _NUM_UPDATES_PER_BATCH.value
  if _DISCOUNTING.present:
    ppo_params.discounting = _DISCOUNTING.value
  if _LEARNING_RATE.present:
    ppo_params.learning_rate = _LEARNING_RATE.value
  if _ENTROPY_COST.present:
    ppo_params.entropy_cost = _ENTROPY_COST.value
  if _NUM_ENVS.present:
    ppo_params.num_envs = _NUM_ENVS.value
  if _NUM_EVAL_ENVS.present:
    ppo_params.num_eval_envs = _NUM_EVAL_ENVS.value
  if _BATCH_SIZE.present:
    ppo_params.batch_size = _BATCH_SIZE.value
  if _MAX_GRAD_NORM.present:
    ppo_params.max_grad_norm = _MAX_GRAD_NORM.value
  if _CLIPPING_EPSILON.present:
    ppo_params.clipping_epsilon = _CLIPPING_EPSILON.value
  if _POLICY_HIDDEN_LAYER_SIZES.present:
    ppo_params.network_factory.policy_hidden_layer_sizes = list(
        map(int, _POLICY_HIDDEN_LAYER_SIZES.value)
    )
  if _VALUE_HIDDEN_LAYER_SIZES.present:
    ppo_params.network_factory.value_hidden_layer_sizes = list(
        map(int, _VALUE_HIDDEN_LAYER_SIZES.value)
    )
  if _POLICY_OBS_KEY.present:
    ppo_params.network_factory.policy_obs_key = _POLICY_OBS_KEY.value
  if _VALUE_OBS_KEY.present:
    ppo_params.network_factory.value_obs_key = _VALUE_OBS_KEY.value
  # Transfer robustness overrides
  if _ACTION_NOISE_STD.present:
    env_cfg.action_noise_std = _ACTION_NOISE_STD.value
  if _SUBSTEP_JITTER.present:
    env_cfg.substep_jitter = _SUBSTEP_JITTER.value
  if _CTRL_DT.present:
    env_cfg.ctrl_dt = _CTRL_DT.value
  if _NOISE_LEVEL.present:
    env_cfg.noise_config.level = _NOISE_LEVEL.value
  # Joystick tracking reward overrides
  if _TRACKING_LIN_VEL.present:
    env_cfg.reward_config.scales.tracking_lin_vel = _TRACKING_LIN_VEL.value
  if _TRACKING_ANG_VEL.present:
    env_cfg.reward_config.scales.tracking_ang_vel = _TRACKING_ANG_VEL.value
  if _TRACKING_SIGMA.present:
    env_cfg.reward_config.tracking_sigma = _TRACKING_SIGMA.value
  if _IMITATION_POS_SCALE.present:
    env_cfg.reward_config.scales.imitation_pos = _IMITATION_POS_SCALE.value
  if _ACTION_SCALE.present:
    env_cfg.action_scale = _ACTION_SCALE.value
  if _ACTION_RATE.present:
    env_cfg.reward_config.scales.action_rate = _ACTION_RATE.value
  # Joystick improvement experiment overrides
  if _SMOOTHNESS_JERK.present:
    env_cfg.reward_config.scales.smoothness_jerk = _SMOOTHNESS_JERK.value
  if _IMITATION_UPPER_SCALE.present:
    env_cfg.reward_config.imitation_upper_scale = _IMITATION_UPPER_SCALE.value
  if _IMITATION_LOWER_SCALE.present:
    env_cfg.reward_config.imitation_lower_scale = _IMITATION_LOWER_SCALE.value
  if _JOYSTICK_MODE.present:
    env_cfg.reward_config.joystick_mode = _JOYSTICK_MODE.value
  if _CONTACT_SCHEDULE.present:
    env_cfg.reward_config.scales.contact_schedule = _CONTACT_SCHEDULE.value
  if _ALIVE_BONUS.present:
    env_cfg.reward_config.scales.alive = _ALIVE_BONUS.value
  # Joystick v2: BeyondMimic anchor-relative features (already implemented in imitation.py)
  if _ANCHOR_RELATIVE.value:
    env_cfg.reward_config.anchor_relative = config_dict.create(
        enable=True, anchor_weight=0.5, body_weight=1.0,
        com_track_z_only=True, com_vel_local_frame=True, ee_full_anchor_relative=True)
  if _EXCLUDE_ROOT_VEL.value:
    env_cfg.reward_config.exclude_root_vel = True
  if _PHASE_SPEED.value:
    env_cfg.reward_config.phase_speed_coupling = True
  if _IMITATION_COM_SCALE.present:
    env_cfg.reward_config.scales.imitation_com = _IMITATION_COM_SCALE.value
  if _TRACKING_LIN_VEL_SCALE.present:
    env_cfg.reward_config.scales.tracking_lin_vel = _TRACKING_LIN_VEL_SCALE.value
  if _TRACKING_ANG_VEL_SCALE.present:
    env_cfg.reward_config.scales.tracking_ang_vel = _TRACKING_ANG_VEL_SCALE.value
  # PF COM auxiliary: PF position tracking as extra reward in tracking mode (v2+PF hybrid)
  if _PF_COM_AUXILIARY.present:
    env_cfg.reward_config.pf_com_auxiliary = True
    env_cfg.reward_config.scales.pf_com = _PF_COM_AUXILIARY.value
    env_cfg.reward_config.path_frame_max_dist = _PATH_FRAME_MAX_DIST.value
    env_cfg.reward_config.path_frame_com_scale = _PATH_FRAME_COM_SCALE.value
  # Joystick v3: Path Frame mode — velocity commands → moving spatial reference
  if _PATH_FRAME.value:
    env_cfg.reward_config.joystick_mode = "path_frame"
    env_cfg.reward_config.path_frame_max_dist = _PATH_FRAME_MAX_DIST.value
    env_cfg.reward_config.path_frame_com_scale = _PATH_FRAME_COM_SCALE.value
    env_cfg.reward_config.phase_speed_coupling = True  # natural with path frame
    env_cfg.reward_config.path_frame_keep_lin_vel = _PATH_FRAME_KEEP_LIN_VEL.value
    # Force anchor-relative rewards — PF handles XY, so COM vel and EE
    # must be rotation-invariant (com_track_z_only=False: PF handles XY)
    env_cfg.reward_config.anchor_relative = config_dict.create(
        enable=True, com_vel_local_frame=True, ee_full_anchor_relative=True,
        com_track_z_only=False)
    # Angular tracking zeroed (PF heading handles it). Linear tracking:
    # zeroed by default, or kept if --path_frame_keep_lin_vel is set.
    if not _PATH_FRAME_KEEP_LIN_VEL.value:
      env_cfg.reward_config.scales.tracking_lin_vel = 0.0
    env_cfg.reward_config.scales.tracking_ang_vel = 0.0
  # Architecture experiments — action smoothing and temporal context
  if _ACTION_EMA_ALPHA.present:
    env_cfg.action_ema_alpha = _ACTION_EMA_ALPHA.value
  if _ACTION_HIST_IN_POLICY.value:
    env_cfg.action_hist_in_policy = True
  # Wounded Joystick curriculum + phase improvements
  if _CMD_SMOOTHING.value > 0:
    env_cfg.cmd_smoothing = _CMD_SMOOTHING.value
  if _BIDIR_PHASE.value:
    env_cfg.reward_config.bidir_phase = True
    # Bidirectional phase requires phase-speed coupling
    env_cfg.reward_config.phase_speed_coupling = True
  if _CURRICULUM.value:
    env_cfg.curriculum = _CURRICULUM.value
    # global_step in env counts per-env steps, so divide total by num_envs
    env_cfg.curriculum_total_steps = _NUM_TIMESTEPS.value // ppo_params.num_envs
  # MJCF/ref_data overrides (avoids patching imitation.py for different skeletons)
  if _MJCF_FILE.present:
    env_cfg.mjcf_file = _MJCF_FILE.value
  if _REF_DATA.present:
    env_cfg.ref_data = _REF_DATA.value
  if _VISION.value:
    env_cfg.vision = True
    env_cfg.vision_config.render_batch_size = ppo_params.num_envs
  env = registry.load(_ENV_NAME.value, config=env_cfg)
  # if _RUN_EVALS.present:
  ppo_params.run_evals = _RUN_EVALS.value
  if _LOG_TRAINING_METRICS.present:
    ppo_params.log_training_metrics = _LOG_TRAINING_METRICS.value
  if _TRAINING_METRICS_STEPS.present:
    ppo_params.training_metrics_steps = _TRAINING_METRICS_STEPS.value

  if _DEBUG.value:
    ppo_params.num_timesteps = 10
    num_envs = 2
    # ppo_params.nconmax = num_envs * (ppo_params.nconmax // ppo_params.num_envs)
    ppo_params.num_envs = num_envs
    ppo_params.num_evals = 2
    ppo_params.num_eval_envs = 1
    ppo_params.unroll_length = 100
    ppo_params.num_minibatches = 2
    ppo_params.num_updates_per_batch = 1
    ppo_params.batch_size = 2
    ppo_params.log_training_metrics = True
    logging.set_verbosity(logging.INFO)
    # flags.FLAGS["verbosity"].value = 1

  if flags.FLAGS["verbosity"].value > 0:
    logging.set_verbosity(logging.DEBUG)
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '0'  # verbose
    os.environ['TF_CPP_MIN_VLOG_LEVEL'] = '0'  # verbose
    warp.config.quiet = False
    warp.config.verbose = True
    warp.config.verbose_warnings = True

  logging.info(f"Environment Config:\n{env_cfg}")
  logging.info(f"PPO Training Parameters:\n{ppo_params}")

  # Generate unique experiment name
  now = datetime.datetime.now()
  timestamp = now.strftime("%Y%m%d-%H%M%S")
  exp_name = f"{_ENV_NAME.value}-{timestamp}"
  if _SUFFIX.value is not None:
    exp_name += f"-{_SUFFIX.value}"
  logging.info(f"Experiment name: {exp_name}")

  # Set up logging directory
  logdir = epath.Path("logs").resolve() / exp_name
  logdir.mkdir(parents=True, exist_ok=True)
  logging.info(f"Logs are being stored in: {logdir}")

  # Save effective config for experiment tracking
  effective_config = {
      "env_name": _ENV_NAME.value,
      "env_config": env_cfg.to_dict(),
      "ppo": {k: getattr(ppo_params, k) for k in [
          "num_timesteps", "episode_length", "num_envs", "learning_rate",
          "entropy_cost", "discounting", "reward_scaling", "unroll_length",
          "num_minibatches", "num_updates_per_batch", "batch_size",
      ] if hasattr(ppo_params, k)},
      "domain_randomization": _DOMAIN_RANDOMIZATION.value,
      "seed": _SEED.value,
  }
  import yaml
  config_path = os.path.join(str(logdir), "config.yaml")
  with open(config_path, "w") as f:
      yaml.dump(effective_config, f, default_flow_style=False, sort_keys=False)
  logging.info(f"Config saved to: {config_path}")

  # Initialize Weights & Biases (opt-in, off by default)
  if _USE_WANDB.value and not _PLAY_ONLY.value:
    if wandb is None:
      raise ImportError("wandb is required when --use_wandb is set. Install with: pip install wandb")
    wandb.init(project="mjxrl", name=exp_name)
    wandb.config.update(env_cfg.to_dict())
    wandb.config.update({"env_name": _ENV_NAME.value})

  # Initialize TensorBoard
  if _USE_TB.value and not _PLAY_ONLY.value:
    writer = tensorboardX.SummaryWriter(logdir)

  # Handle checkpoint loading
  if _LOAD_CHECKPOINT_PATH.value is not None:
    # Convert to absolute path
    ckpt_path = epath.Path(_LOAD_CHECKPOINT_PATH.value).resolve()
    if ckpt_path.is_dir():
      latest_ckpts = list(ckpt_path.glob("*"))
      latest_ckpts = [ckpt for ckpt in latest_ckpts if ckpt.is_dir()]
      latest_ckpts.sort(key=lambda x: int(x.name))
      latest_ckpt = latest_ckpts[-1]
      restore_checkpoint_path = latest_ckpt
      logging.warning(f"Restoring from: {restore_checkpoint_path}")
    else:
      restore_checkpoint_path = ckpt_path
      logging.warning(f"Restoring from checkpoint: {restore_checkpoint_path}")
  else:
    logging.info("No checkpoint path provided, not restoring from checkpoint")
    restore_checkpoint_path = None

  # Set up checkpoint directory
  ckpt_path = logdir / "checkpoints"
  ckpt_path.mkdir(parents=True, exist_ok=True)
  logging.info(f"Checkpoint path: {ckpt_path}")

  # Save environment configuration
  with open(ckpt_path / "config.json", "w", encoding="utf-8") as fp:
    json.dump(env_cfg.to_dict(), fp, indent=4)

  if _RUN_EVALS.value:
    videos_path = logdir / "videos"
    videos_path.mkdir(parents=True, exist_ok=True)
    logging.info(f"Videos path: {videos_path}")

  training_params = dict(ppo_params)
  if "network_factory" in training_params:
    del training_params["network_factory"]

  network_fn = (
      ppo_networks_vision.make_ppo_networks_vision
      if _VISION.value
      else ppo_networks.make_ppo_networks
  )
  if hasattr(ppo_params, "network_factory"):
    network_factory = functools.partial(
        network_fn, **ppo_params.network_factory
    )
  else:
    network_factory = network_fn

  if _DOMAIN_RANDOMIZATION.value:
    training_params["randomization_fn"] = registry.get_domain_randomizer(
        _ENV_NAME.value
    )

  if _VISION.value:
    env = wrapper.wrap_for_brax_training(
        env,
        vision=True,
        num_vision_envs=env_cfg.vision_config.render_batch_size,
        episode_length=ppo_params.episode_length,
        action_repeat=ppo_params.action_repeat,
        randomization_fn=training_params.get("randomization_fn"),
    )

  num_eval_envs = (
      ppo_params.num_envs
      if _VISION.value
      else ppo_params.get("num_eval_envs", 128)
  )

  if "num_eval_envs" in training_params:
    del training_params["num_eval_envs"]

  train_fn = functools.partial(
      ppo.train,
      **training_params,
      network_factory=network_factory,
      seed=_SEED.value,
      restore_checkpoint_path=restore_checkpoint_path,
      save_checkpoint_path=ckpt_path,
      wrap_env_fn=None if _VISION.value else wrapper.wrap_for_brax_training,
      num_eval_envs=num_eval_envs,
  )

  times = [time.monotonic()]

  # Progress function for logging
  def progress(num_steps, metrics):
    # in train.py: `progress_fn()` is called after `policy_params()`
    times.append(time.monotonic())
    if len(times) == 2: logging.warning(f"Time to JIT compile: {(times[1] - times[0]):.2f}s")

    gib_in_use = round(jax.local_devices()[0].memory_stats()['bytes_in_use'] / math.pow(1024, 3), 2)  # Bytes to GiB
    peak_gib_in_use = round(jax.local_devices()[0].memory_stats()['peak_bytes_in_use'] / math.pow(1024, 3), 2)  # Bytes to GiB
    metrics['mem/gib_in_use'] = gib_in_use
    metrics['mem/peak_gib_in_use'] = peak_gib_in_use

    # Log to Weights & Biases
    if _USE_WANDB.value and not _PLAY_ONLY.value:
      wandb.log(metrics, step=num_steps)

    # Log to TensorBoard
    if _USE_TB.value and not _PLAY_ONLY.value:
      for key, value in metrics.items():
        writer.add_scalar(key, value, num_steps)
      writer.flush()
    if _RUN_EVALS.value:
      if "eval/episode_reward" in metrics:
        # Build SOTA raw error suffix if available
        raw_suffix = ""
        if "raw_error/pos_mse" in metrics:
          raw_suffix = f" pos_mse={metrics['raw_error/pos_mse']:.1f}"
        if "raw_error/vel_mse" in metrics:
          raw_suffix += f" vel_mse={metrics['raw_error/vel_mse']:.0f}"
        logging.warning(
          f"Eval {int(num_steps // (ppo_params.num_timesteps / ppo_params.num_evals))}/{ppo_params.num_evals}. "
          f"Step {num_steps}/{ppo_params.num_timesteps}. "
          f"Epoch duration {(time.monotonic() - times[-2]):.1f}s. "
          f"{(time.monotonic() - times[0]):.1f}s from start. "
          f"eval/episode_reward={metrics['eval/episode_reward']:.3f}"
          f"{raw_suffix}"
        )
    if _LOG_TRAINING_METRICS.value:
      if "episode/sum_reward" in metrics:
        logging.warning(
            f"{num_steps}: mean episode"
            f" reward={metrics['episode/sum_reward']:.3f}"
        )

    for key, v in metrics.items():
      # assert not jp.isnan(v), f'metric {key} is NaN at step {num_steps}'
      if jp.isnan(v): logging.warning(f'Step {num_steps}: metric {key} is NaN')

  # Load evaluation environment.
  eval_env = None
  if not _VISION.value:
    eval_env = registry.load(_ENV_NAME.value, config=env_cfg)
  num_envs = 1
  if _VISION.value:
    num_envs = env_cfg.vision_config.render_batch_size
  policy_params_rscope = lambda *args: None
  if _RSCOPE_ENVS.value:
    # Interactive visualisation of policy checkpoints
    from rscope import brax as rscope_utils

    if not _VISION.value:
      rscope_env = registry.load(_ENV_NAME.value, config=env_cfg)
      rscope_env = wrapper.wrap_for_brax_training(
          rscope_env,
          episode_length=ppo_params.episode_length,
          action_repeat=ppo_params.action_repeat,
          randomization_fn=training_params.get("randomization_fn"),
      )
    else:
      rscope_env = env

    rscope_handle = rscope_utils.BraxRolloutSaver(
        rscope_env,
        ppo_params,
        _VISION.value,
        _RSCOPE_ENVS.value,
        _DETERMINISTIC_RSCOPE.value,
        jax.random.PRNGKey(_SEED.value),
        rscope_fn,
    )

    def policy_params_rscope(current_step, make_policy, params):  # pylint: disable=unused-argument
      rscope_handle.set_make_policy(make_policy)
      rscope_handle.dump_rollout(params)

  def policy_params(current_step, make_policy, params,
                    plot_ref_data=True, plot_contacts=True):
    # in train.py: `policy_params()` is called before `progress_fn()`
    logging.debug(f'Step {current_step} policy_params()')
    policy_params_rscope(current_step, make_policy, params)

    if _RUN_EVALS.value and _NUM_VIDEOS.value > 0:
      # Create inference function.
      inference_fn = make_policy(params, deterministic=True)  # eq to run.py make_policy()
      jit_inference_fn = jax.jit(inference_fn)  # No JIT in rscope set_make_policy()

      # Run evaluation rollouts.
      def do_rollout(rng, state):
        empty_data = state.data.__class__(
            **{k: None for k in state.data.__annotations__}
        )  # pytype: disable=attribute-error
        empty_traj = state.__class__(**{k: None for k in state.__annotations__})  # pytype: disable=attribute-error
        empty_traj = empty_traj.replace(data=empty_data)

        def step(carry, _) -> Tuple[Tuple[envs.State, types.PRNGKey], types.Transition]:
          state, rng = carry
          rng, act_key = jax.random.split(rng)
          act = jit_inference_fn(state.obs, act_key)[0]  # Difference from mujoco_playground: `jit_inference_fn()[0]`
          state = eval_env.step(state, act)
          traj_data = empty_traj.tree_replace({
              "data.qpos": state.data.qpos,
              "data.qvel": state.data.qvel,
              "data.time": state.data.time,
              "data.ctrl": state.data.ctrl,
              "data.mocap_pos": state.data.mocap_pos,
              "data.mocap_quat": state.data.mocap_quat,
              "data.xfrc_applied": state.data.xfrc_applied,
              "data.site_xpos": state.data.site_xpos,  # for drawing joystick command
              "data.site_xmat": state.data.site_xmat,  # for drawing joystick command
              "done": state.done,
              "info": state.info,
              "reward": state.reward,
          })
          return (state, rng), traj_data

        _, traj = jax.lax.scan(
            step,
            (state, rng),
            (),  # None,
            length=200  # cfg.env.rl.episode_length
        )
        return traj

      rng = jax.random.split(jax.random.PRNGKey(_SEED.value), _NUM_VIDEOS.value)
      reset_states = jax.jit(jax.vmap(eval_env.reset))(rng)
      traj_stacked = jax.jit(jax.vmap(do_rollout))(rng, reset_states)
      trajectories = [None] * _NUM_VIDEOS.value
      for i in range(_NUM_VIDEOS.value):
        t = jax.tree.map(lambda x, i=i: x[i], traj_stacked)
        trajectories[i] = [
            jax.tree.map(lambda x, j=j: x[j], t)
            for j in range(200)  # cfg.env.rl.episode_length
        ]

      # Render and save the rollout.
      modify_scene_fns = None
      render_every = 1  # default: 2
      # ref_qpos = eval_env.ref_data[:, :eval_env.mj_model.nq].copy()
      # ref_qpos = ref_qpos.at[:, :2].set(ref_qpos[:, :2] - ref_qpos[0, :2])  # Offset root position (xy) from first frame
      for i, rollout in enumerate(trajectories):  # multiple rollouts
        # Draw joystick command
        if hasattr(env_cfg.reward_config.scales, "tracking_lin_vel") and env_cfg.reward_config.scales.tracking_lin_vel > 0 or \
            hasattr(env_cfg.reward_config.scales, "tracking_ang_vel") and env_cfg.reward_config.scales.tracking_ang_vel > 0:
          modify_scene_fns = []
          for j in range(len(rollout)):
            xyz = np.array(rollout[j].data.site_xpos[eval_env._pelvis_imu_site_id])
            xyz += np.array([0, 0.1, 0.3])
            x_axis = rollout[j].data.site_xmat[eval_env._pelvis_imu_site_id, 0]
            yaw = -np.arctan2(x_axis[1], x_axis[0])
            modify_scene_fns.append( functools.partial(
                mujoco_playground._src.gait.draw_joystick_command,
                cmd=rollout[j].info["command"],
                xyz=xyz,
                theta=yaw,
                scl=np.linalg.norm(rollout[j].info["command"][:2]),
                rgba=[0.6, 0.2, 0.2, 0.8] ) )

        cameras = [eval_env._mj_model.camera(i).name for i in range(eval_env._mj_model.ncam)]
        if len(cameras) < 2: cameras = [-1] + cameras  # Add freeview camera
        _scene_option = scene_option  # from utils import *
        _scene_option.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = plot_contacts
        frames = create_mj_video(
            eval_env.mj_model,   # env.sys.mj_model_path,
            rollout,
            eval_env.ref_data if (plot_ref_data and hasattr(eval_env, 'ref_data')) else None,
            env_cfg.ref_data if (plot_ref_data and hasattr(env_cfg, 'ref_data')) else None,
            render_every=render_every,
            _scene_option=_scene_option,
            modify_scene_fns=modify_scene_fns,
            cameras=cameras[:3],  # only show first 3 cameras
            height=360, width=960,  # first cam width//2, then  other cams width//(2 * len(cameras[1:]))
            absolute_root_xy=env_cfg.get('absolute_root_xy', False),
        )
        fps = 1.0 / eval_env.dt / render_every
        vid_name = f'{videos_path}/{exp_name}_{current_step}_{("r" if plot_ref_data else "")}{i}.mp4'
        if _USE_TB.value and hasattr(writer, '_writer') and writer._writer is not None:
          try:
            writer._writer.add_video(
                f'video_r{i}',
                vid_tensor=frames, global_step=current_step, fps=fps)
          except Exception as e:
            logging.warning(f'TB video write failed: {e}')
        media.write_video(vid_name, frames, fps=fps, qp=26)  # crf=26
        logging.info(f'Step {current_step}. Video written to {vid_name}. {len(frames)} frames at {fps}fps.')

  # Train or load the model
  make_inference_fn, params, metrics = train_fn(  # pylint: disable=no-value-for-parameter
      environment=env,
      progress_fn=progress,
      policy_params_fn=policy_params,
      eval_env=eval_env,
  )

  logging.warning("Done training.")
  if len(times) > 1:
    logging.warning(f"Time to JIT compile: {times[1] - times[0]}")
    logging.warning(f"Time to train: {times[-1] - times[1]}")

  # Final video without reference data
  policy_params(ppo_params.num_timesteps, make_inference_fn, params,
                plot_ref_data=False, plot_contacts=False)

  # Reference rollout — saves representative_qpos + aggregate metrics so
  # validation figures can always plot the "MJX stage" (float32 GPU) bar
  # without retraining. Matches train_artichar_amp.py's end-of-training step.
  if not _PLAY_ONLY.value and ppo_params.num_timesteps > 0:
    try:
      from learning.artichar_rollout import run_reference_rollout
      mjcf_file_str = env_cfg.get('mjcf_file', '') if hasattr(env_cfg, 'get') else getattr(env_cfg, 'mjcf_file', '')
      ref_data_str = env_cfg.get('ref_data', '') if hasattr(env_cfg, 'get') else getattr(env_cfg, 'ref_data', '')
      run_reference_rollout(
          env=eval_env if eval_env is not None else env,
          make_inference_fn=make_inference_fn,
          params=params,
          cfg=None,
          ckpt_path=ckpt_path,
          ref_motion_csv=str(ref_data_str) if not isinstance(ref_data_str, list) else str(ref_data_str[0]),
          mjcf_file=str(mjcf_file_str),
      )
    except Exception as e:
      logging.warning(f"Reference rollout failed: {e}")
      import traceback; traceback.print_exc()

  # Convert to ONNX
  if not _PLAY_ONLY.value and ppo_params.num_timesteps > 0:
    convert_brax_to_onnx(
        env_name=_ENV_NAME.value,
        env=eval_env if eval_env is not None else env,
        ppo_params=ppo_params,
        params=params,
        ckpt_path=ckpt_path,
        validate=True,
    )

if __name__ == "__main__":
  app.run(main)
