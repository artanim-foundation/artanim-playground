# mujoco_playground/_src/locomotion/g1/joystick.py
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
"""Imitation task for Artichar with DeepMimic."""

from typing import Any, Dict, Optional, Union

import jax
import jax.numpy as jp
from ml_collections import config_dict
from mujoco import mjx
from mujoco.mjx._src import math
import numpy as np
# from omegaconf import DictConfig

from mujoco_playground._src import gait
from mujoco_playground._src import mjx_env
from mujoco_playground._src.locomotion.artichar import constants as consts
from mujoco_playground._src.locomotion.artichar.go_to_target import (
    _extract_yaw, _normalize_angle,
)
from mujoco_playground._src.locomotion.artichar.imitation import Imitation


def default_config() -> config_dict.ConfigDict:
  # Start from Imitation default (has mjcf_file, ref_data, obs/action history, etc.)
  from mujoco_playground._src.locomotion.artichar.imitation import default_config as imitation_default_config
  cfg = imitation_default_config()

  # Joystick-specific overrides
  cfg.reward_config.scales.tracking_lin_vel = 1.0
  cfg.reward_config.scales.tracking_ang_vel = 0.75
  cfg.reward_config.scales.feet_air_time = 2.0
  cfg.reward_config.scales.feet_phase = 0.0  # Incompatible with DeepMimic 9-dim phase
  cfg.reward_config.scales.stand_still = -1.0
  cfg.reward_config.scales.contact_schedule = 0.0  # Idea 5: BDX/Olaf contact timing match
  cfg.reward_config.scales.pf_com = 0.0  # PF COM auxiliary reward (v2+PF hybrid)
  cfg.reward_config.tracking_sigma = 0.25

  # Joystick mode: "tracking" (default), "path_frame" (Olaf-style), "dir_speed" (ExBody2-style)
  cfg.reward_config.joystick_mode = "tracking"
  # Path frame: max distance (meters) PF can lead ahead of torso before clamping
  cfg.reward_config.path_frame_max_dist = 0.5
  # Split body weights: scale for upper vs lower body imitation tracking
  cfg.reward_config.imitation_upper_scale = 1.0
  cfg.reward_config.imitation_lower_scale = 1.0

  # Joystick command sampling
  cfg.command_config = config_dict.create(
      a=[1.0, 0.8, 1.0],  # Max amplitude per axis
      b=[0.9, 0.25, 0.5],  # Probability of non-zero command per axis
  )
  cfg.lin_vel_x = [-1.0, 1.0]
  cfg.lin_vel_y = [-0.5, 0.5]
  cfg.ang_vel_yaw = [-1.0, 1.0]

  return cfg


class Joystick(Imitation):
  """Track a joystick command with DeepMimic imitation."""

  def __init__(
      self,
      config: config_dict.ConfigDict,
      task: str = "flat_terrain",
      config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None,
  ):
    super().__init__(config, task, config_overrides)
    self._cmd_max = jp.array(self._config.command_config.a)  # G1: _cmd_max, Apollo: _cmd_max
    self._cmd_zero_prob = jp.array(self._config.command_config.b)  # G1: _cmd_b, Apollo: _cmd_zero_prob

    # fmt: off
    self._weights = jp.array([  # TODO: adapt _weights for artichars command
        5.0, 5.0, 5.0,  # Torso.
        1.0, 1.0, 1.0,  # Neck.
        1.0, 1.0, 0.1, 1.0, 1.0, 1.0, 1.0,  # Left arm.
        1.0, 1.0, 0.1, 1.0, 1.0, 1.0, 1.0,  # Right arm.
        1.0, 1.0, 0.01, 0.01, 1.0, 1.0,  # Left leg.
        1.0, 1.0, 0.01, 0.01, 1.0, 1.0,  # Right leg.
    ])
    # fmt: on

    # Idea 2: Per-body-group imitation weights (HOVER/BDX split upper/lower body)
    # Upper body = spine(9) + neck(3) + head(3) + shoulders+arms(20) = 35 DOFs (qpos[7:42])
    # Lower body = legs(12) = 12 DOFs (qpos[42:54])
    nq_body = self.mjx_model.nq - 7  # total DOFs minus root
    upper_scale = self._config.reward_config.get('imitation_upper_scale', 1.0)
    lower_scale = self._config.reward_config.get('imitation_lower_scale', 1.0)
    n_upper = min(35, nq_body)  # Handle both MM (47 DOF) and LL skeletons
    self._imitation_body_weights = jp.concatenate([
        jp.ones(n_upper) * upper_scale,
        jp.ones(nq_body - n_upper) * lower_scale,
    ])

    self._joystick_mode = self._config.reward_config.get('joystick_mode', 'tracking')
    # PF COM auxiliary: run path frame integration in tracking mode, add PF COM as extra reward
    self._pf_com_auxiliary = self._config.reward_config.get('pf_com_auxiliary', False)

    # Phase-speed coupling: scale ref playback by cmd_speed / ref_walk_speed
    self._phase_speed_coupling = self._config.reward_config.get('phase_speed_coupling', False)
    if self._phase_speed_coupling:
      ref_root_vels = self.ref_data[:, self.mjx_model.nq:self.mjx_model.nq+2]  # root vx, vy
      self._ref_walk_speed = float(np.mean(np.linalg.norm(ref_root_vels, axis=-1)))
      self._ref_walk_speed = max(self._ref_walk_speed, 0.1)

    # Command smoothing: exponential filter to prevent instant velocity jumps
    # Inspired by Motion-Matching spring-damper on gamepad input
    self._cmd_smoothing = self._config.get('cmd_smoothing', 0.0)

    # Bidirectional phase: cmd[0] (forward vel) controls phase direction
    self._bidir_phase = self._config.reward_config.get('bidir_phase', False)

    # Curriculum: progressive command difficulty for hard motions
    self._curriculum = self._config.get('curriculum', None)

  def reset(self, rng: jax.Array) -> mjx_env.State:
    # super().reset() calls self._get_obs() which needs info["command"],
    # but command is sampled below. _get_obs uses .get() with zeros fallback.
    state = super().reset(rng)

    # Sample joystick command.
    rng, cmd_rng, next_cmd_rng = jax.random.split(rng, 3)
    time_until_next_cmd = jax.random.exponential(next_cmd_rng) * 5.0
    steps_until_next_cmd = jp.round(time_until_next_cmd / self.dt).astype(
        jp.int32
    )
    cmd = self.sample_command(cmd_rng)
    state.info["command"] = cmd
    state.info["steps_until_next_cmd"] = steps_until_next_cmd

    # Idea 4: Path Frame — virtual point that moves at commanded velocity.
    # Reference root position gets offset to follow this point.
    state.info["path_pos"] = jp.zeros(2)  # xy world-space position
    state.info["path_heading"] = jp.float32(0.0)  # heading angle

    # Phase-speed coupling: continuous phase for fractional ref_index advancement
    state.info["ref_phase"] = jp.float32(state.info["ref_index"])
    state.info["phase_rate"] = jp.float32(1.0)  # default: normal speed
    # Command smoothing: initialize smoothed command to current command
    state.info["smoothed_command"] = cmd
    # Track training step count for curriculum scheduling
    state.info["global_step"] = jp.int32(0)

    # Recompute obs with actual command (initial obs used zeros fallback)
    contact = jp.array([
        state.data.sensordata[self.mjx_model.sensor_adr[sid]] > 0
        for sid in self._feet_floor_found_sensor
    ])
    obs = self._get_obs(state.data, state.info, contact)
    return state.replace(obs=obs)
  
  def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
    state = super().step(state, action)

    state.info["steps_until_next_cmd"] -= 1
    state.info["rng"], cmd_rng = jax.random.split(state.info["rng"])
    state.info["rng"], cmd_rng, next_cmd_rng = jax.random.split(state.info["rng"], 3)
    state.info["command"] = jp.where(
        state.info["steps_until_next_cmd"] <= 0,
        self.sample_command(cmd_rng, state.info["global_step"]),
        state.info["command"],
    )
    state.info["steps_until_next_cmd"] = jp.where(
        jp.logical_or(state.done > 0.0, state.info["steps_until_next_cmd"] <= 0),
        jp.round(jax.random.exponential(next_cmd_rng) * 5.0 / self.dt).astype(jp.int32),
        state.info["steps_until_next_cmd"],
    )

    # Command smoothing: exponential filter prevents instant velocity jumps
    # that topple asymmetric gaits (Wounded). Inspired by Motion-Matching spring-damper.
    if self._cmd_smoothing > 0:
      alpha = 1.0 - jp.exp(-self.dt / self._cmd_smoothing)
      smoothed = state.info["smoothed_command"] * (1 - alpha) + state.info["command"] * alpha
      state.info["smoothed_command"] = smoothed
    else:
      state.info["smoothed_command"] = state.info["command"]

    # Use smoothed command for phase coupling (raw command still used for reward targets)
    phase_cmd = state.info["smoothed_command"]

    # Phase-speed coupling: scale ref playback by commanded speed / ref walk speed
    if self._phase_speed_coupling:
      cmd_speed = jp.linalg.norm(phase_cmd[:2])

      if self._bidir_phase:
        # Bidirectional: cmd[0] (forward velocity) controls phase direction.
        # Positive cmd[0] → advance phase, negative → reverse, zero → freeze.
        # Lateral component (cmd[1]) doesn't affect phase — strafing isn't walking.
        # NOTE: Previous version projected local-frame cmd onto world-frame
        # ref_forward_dir, causing a frame mismatch that made phase depend only
        # on the lateral component (vy). This crashed LL Fashion (21% survival).
        cmd_fwd = phase_cmd[0]
        signed_ratio = jp.clip(cmd_fwd / self._ref_walk_speed, -1.0, 2.0)
        # Near-zero forward → freeze phase entirely
        speed_ratio = jp.where(jp.abs(cmd_fwd) < 0.05, 0.0, signed_ratio)
      else:
        speed_ratio = jp.clip(cmd_speed / self._ref_walk_speed, 0.1, 2.0)

      state.info["ref_phase"] = state.info["ref_phase"] + speed_ratio
      state.info["phase_rate"] = speed_ratio  # expose for obs
      new_ref_index = jp.floor(state.info["ref_phase"]).astype(jp.int32) % len(self.ref_data)
      state.info["ref_index"] = new_ref_index

    # Increment global step for curriculum scheduling
    state.info["global_step"] = state.info["global_step"] + 1

    # Path Frame (BDX/Olaf): virtual point that moves at commanded velocity.
    # Reference motion is placed at this point — velocity errors become position
    # errors handled by existing imitation rewards. No competing tracking rewards.
    # Also runs in pf_com_auxiliary mode (PF COM as extra reward alongside tracking).
    if self._joystick_mode == "path_frame" or self._pf_com_auxiliary:
      cmd = state.info["command"]
      heading = state.info["path_heading"]
      cos_h, sin_h = jp.cos(heading), jp.sin(heading)
      # Rotate local velocity command to world frame
      dx = cmd[0] * cos_h - cmd[1] * sin_h
      dy = cmd[0] * sin_h + cmd[1] * cos_h
      state.info["path_pos"] = state.info["path_pos"] + jp.array([dx, dy]) * self.dt
      state.info["path_heading"] = state.info["path_heading"] + cmd[2] * self.dt

      # Clamp: prevent path frame from running too far ahead of robot
      torso_xy = state.data.qpos[:2]
      pf_delta = state.info["path_pos"] - torso_xy
      pf_dist = jp.linalg.norm(pf_delta)
      max_dist = self._config.reward_config.get('path_frame_max_dist', 0.5)
      scale = jp.minimum(1.0, max_dist / jp.maximum(pf_dist, 1e-6))
      pf_clamped = torso_xy + pf_delta * scale
      state.info["path_pos"] = jp.where(pf_dist > max_dist, pf_clamped, state.info["path_pos"])

      # Standing convergence: when velocity command ≈ 0, drift PF toward robot
      cmd_speed = jp.linalg.norm(cmd[:2])
      standing = cmd_speed < 0.05
      alpha = 0.02  # convergence rate per step
      root_yaw = _extract_yaw(state.data.qpos[3:7])
      pf_pos_converged = state.info["path_pos"] + alpha * (torso_xy - state.info["path_pos"])
      heading_err = _normalize_angle(root_yaw - state.info["path_heading"])
      pf_heading_converged = state.info["path_heading"] + alpha * heading_err
      state.info["path_pos"] = jp.where(standing, pf_pos_converged, state.info["path_pos"])
      state.info["path_heading"] = jp.where(standing, pf_heading_converged, state.info["path_heading"])

    # Recompute contact for reward/obs (state.data is post-step from Imitation)
    contact = jp.array([
        state.data.sensordata[self.mjx_model.sensor_adr[sid]] > 0
        for sid in self._feet_floor_found_sensor
    ])
    contact_filt = jp.logical_or(contact, state.info["last_contact"] > 0.0)
    first_contact = (state.info["feet_air_time"] > 0.0) * contact_filt

    obs = self._get_obs(state.data, state.info, contact)

    rewards = self._get_reward(
      state.data, action, state.info, state.metrics, state.done, first_contact, contact)
    rewards = {
        k: v * self._config.reward_config.scales[k] for k, v in rewards.items()
    }

    amor_cfg = self._config.get('amor', None)
    if amor_cfg is not None and amor_cfg.get('enable', False):
      # AMOR handles imitation objectives via Dirichlet weighting;
      # tracking + misc penalties added directly outside AMOR
      _AMOR_KEYS = {'imitation_pos', 'imitation_vel', 'imitation_com', 'imitation_com_vel',
                     'imitation_endeffector', 'feet_slip', 'feet_clearance', 'feet_height',
                     'feet_air_time', 'orientation', 'lin_vel_z', 'ang_vel_xy', 'alive',
                     'termination', 'action_rate', 'smoothness_jerk', 'torques', 'dof_acc', 'energy'}
      amor_reward = self._amor_aggregate(rewards, state.data, state.info)
      extra = sum(v for k, v in rewards.items() if k not in _AMOR_KEYS)
      reward = (amor_reward + extra) * self.dt
    else:
      reward = sum(rewards.values()) * self.dt

    for k, v in rewards.items():
      state.metrics[f"reward/{k}"] = v

    return state.replace(obs=obs, reward=reward)

  def _get_obs(
      self, data: mjx.Data, info: dict[str, Any], contact: jax.Array
  ) -> mjx_env.Observation:

    obs = super()._get_obs(data, info, contact)
    # .get() fallback for initial reset where command isn't set yet
    command = info.get("command", jp.zeros(3))

    extra_obs = [command]  # 3 dims always

    # Phase rate: tells policy how fast to animate ([-1, 2] range)
    # Only added when bidirectional phase is active (policy needs to know direction/speed)
    if self._bidir_phase:
      phase_rate = info.get("phase_rate", jp.float32(1.0))
      extra_obs.append(jp.array([phase_rate]))  # 1 dim

    # Path frame: add torso displacement + heading error relative to PF (3 dims)
    if self._joystick_mode == "path_frame":
      torso_xy = data.qpos[:2]
      pf_xy = info.get("path_pos", jp.zeros(2))
      pf_heading = info.get("path_heading", jp.float32(0.0))

      # Torso position in path frame local coordinates
      delta = torso_xy - pf_xy
      cos_h, sin_h = jp.cos(pf_heading), jp.sin(pf_heading)
      torso_in_pf_x = delta[0] * cos_h + delta[1] * sin_h
      torso_in_pf_y = -delta[0] * sin_h + delta[1] * cos_h

      # Heading error: robot yaw vs path frame heading
      root_yaw = _extract_yaw(data.qpos[3:7])
      heading_error = _normalize_angle(root_yaw - pf_heading)

      extra_obs.append(jp.array([torso_in_pf_x, torso_in_pf_y, heading_error]))

    extra = jp.concatenate(extra_obs)
    obs["state"] = jp.hstack([obs["state"], extra])
    obs["privileged_state"] = jp.hstack([obs["privileged_state"], extra])
    return obs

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
    rewards = super()._get_reward(data, action, info, metrics, done, first_contact, contact)

    # Tracking rewards — mode-dependent (Idea 3: dir_speed, Idea 4: path_frame)
    if self._joystick_mode == "dir_speed":
      rewards["tracking_lin_vel"] = self._reward_tracking_lin_vel_dir_speed(
        info["command"], self.get_local_linvel(data)
      )
    elif self._joystick_mode != "path_frame":
      # Default "tracking" mode — standard instantaneous velocity matching
      rewards["tracking_lin_vel"] = self._reward_tracking_lin_vel(
        info["command"], self.get_local_linvel(data)
      )

    if self._joystick_mode != "path_frame":
      rewards["tracking_ang_vel"] = self._reward_tracking_ang_vel(
        info["command"], self.get_gyro(data)
      )

    # Path frame mode: heading tracked via PF obs, angular reward zeroed.
    # Linear velocity optionally kept (path_frame_keep_lin_vel) for speed control.
    # COM reward replaced with path-frame-relative version.
    if self._joystick_mode == "path_frame":
      keep_lin = self._config.reward_config.get('path_frame_keep_lin_vel', False)
      if keep_lin:
        rewards["tracking_lin_vel"] = self._reward_tracking_lin_vel(
          info["command"], self.get_local_linvel(data))
      else:
        rewards["tracking_lin_vel"] = jp.float32(0.0)
      rewards["tracking_ang_vel"] = jp.float32(0.0)
      rewards["imitation_com"] = self._reward_imitation_com_path_frame(
          data, info["ref_index"], info["path_pos"])

    # PF COM auxiliary: add PF COM as extra reward alongside normal tracking
    if self._pf_com_auxiliary and self._joystick_mode != "path_frame":
      rewards["pf_com"] = self._reward_imitation_com_path_frame(
          data, info["ref_index"], info["path_pos"])

    # Feet related rewards.
    rewards["feet_air_time"] = self._reward_feet_air_time(
        info["feet_air_time"], first_contact
    )
    # feet_phase uses gait.get_rz which expects 2-dim gait phase,
    # incompatible with DeepMimic 9-dim positional encoding phase.
    # Only compute when scale is non-zero (e.g. non-DeepMimic envs).
    if self._config.reward_config.scales.get('feet_phase', 0.0) != 0.0:
      rewards["feet_phase"] = self._reward_feet_phase(
          data,
          info["phase"],
          self._config.reward_config.max_foot_height,
          info["command"],
      )

    # Idea 5: Contact schedule reward (BDX/Olaf — binary foot contact timing match)
    if self._config.reward_config.scales.get('contact_schedule', 0.0) != 0.0:
      rewards["contact_schedule"] = self._reward_contact_schedule(data, info, contact)

    # Other rewards
    rewards["stand_still"] = self._cost_stand_still(info["command"], data.qpos)
    return rewards


  # Tracking rewards.

  def _cost_joint_deviation_hip(
      self, qpos: jax.Array, cmd: jax.Array = None
  ) -> jax.Array:
    # When called from Imitation._get_reward (no cmd), use parent implementation
    if cmd is None:
      return super()._cost_joint_deviation_hip(qpos)
    # _hip_indices are full-qpos indices (from qposadr)
    error = qpos[self._hip_indices] - self._default_pose[self._hip_indices]
    # Allow roll deviation when lateral velocity is high.
    weight = jp.where(
        cmd[1] > 0.1,
        jp.array([0.0, 1.0, 0.0, 1.0]),
        jp.array([1.0, 1.0, 1.0, 1.0]),
    )
    cost = jp.sum(jp.abs(error) * weight)
    return cost

  def _reward_tracking_lin_vel(
      self,
      commands: jax.Array,
      local_vel: jax.Array,
  ) -> jax.Array:
    lin_vel_error = jp.sum(jp.square(commands[:2] - local_vel[:2]))
    return jp.exp(-lin_vel_error / self._config.reward_config.tracking_sigma)

  def _reward_tracking_lin_vel_dir_speed(
      self,
      commands: jax.Array,
      local_vel: jax.Array,
  ) -> jax.Array:
    """Idea 3 (ExBody2): Separate direction and speed matching.
    Prevents 'fast but wrong direction' from getting partial reward."""
    sigma = self._config.reward_config.tracking_sigma
    cmd_xy = commands[:2]
    vel_xy = local_vel[:2]
    speed_cmd = jp.linalg.norm(cmd_xy)
    speed_actual = jp.linalg.norm(vel_xy)

    # Speed reward: match magnitude
    speed_error = jp.square(speed_cmd - speed_actual)
    speed_reward = jp.exp(-speed_error / sigma)

    # Direction reward: cosine similarity (only when commanded speed > threshold)
    dir_cmd = cmd_xy / jp.maximum(speed_cmd, 1e-6)
    dir_actual = vel_xy / jp.maximum(speed_actual, 1e-6)
    cos_sim = jp.dot(dir_cmd, dir_actual)
    dir_error = 1.0 - cos_sim  # 0 when aligned, 2 when opposite
    dir_reward = jp.exp(-dir_error / sigma)

    # Only penalize direction when actually commanding movement
    is_moving = speed_cmd > 0.1
    dir_reward = jp.where(is_moving, dir_reward, 1.0)

    return 0.5 * speed_reward + 0.5 * dir_reward

  def _reward_tracking_ang_vel(
      self,
      commands: jax.Array,
      ang_vel: jax.Array,
  ) -> jax.Array:
    ang_vel_error = jp.square(commands[2] - ang_vel[2])
    return jp.exp(-ang_vel_error / self._config.reward_config.tracking_sigma)

  def _reward_imitation_com_path_frame(
      self, data: mjx.Data, ref_index: jax.Array, path_pos: jax.Array,
  ) -> jax.Array:
    """COM tracking relative to path frame. Robot-in-PF vs reference root position.

    The path frame integrates velocity commands, so if the robot doesn't match
    commanded velocity it drifts away from the path frame origin. The reference
    root XY is relative to its own start (zeroed in load_ref_data), so comparing
    robot_in_pf vs ref_local gives a position error that encodes velocity tracking.
    """
    robot_in_pf = data.qpos[:2] - path_pos
    # Reference root XY is zero-centered (load_ref_data removes offset)
    ref_local = self.ref_data[ref_index][:2]
    error = jp.sum(jp.square(robot_in_pf - ref_local))
    com_scale = self._config.reward_config.get('path_frame_com_scale', 5.0)
    return jp.exp(-com_scale * error)

  def _reward_contact_schedule(
      self,
      data: mjx.Data,
      info: dict[str, Any],
      contact: jax.Array,
  ) -> jax.Array:
    """Idea 5 (BDX/Olaf): Binary reward when foot contact matches reference timing.
    Reference contact inferred from reference foot height (near ground = contact)."""
    ref_index = info["ref_index"]
    # Get reference foot positions from ref_data qpos
    # Set ref qpos on a temporary data to compute site positions is expensive,
    # so we approximate: if ref foot joint angles are near default (extended),
    # foot is likely on ground. Simpler: use ref qpos height.
    ref_qpos = self.ref_data[ref_index][:self.mjx_model.nq]
    # For walking, foot height is encoded in the reference root z + leg kinematics.
    # Approximate: compare actual contact against expected gait phase.
    # Simpler approach: reward when both feet don't contact simultaneously
    # (penalize double-support outside of expected transitions)
    both_down = jp.all(contact)
    neither_down = jp.logical_not(jp.any(contact))
    # Reward alternating gait (one foot up, one down) — penalize both or neither
    alternating = jp.logical_not(jp.logical_or(both_down, neither_down))
    return alternating.astype(jp.float32)

  # Idea 2: Override imitation_pos with per-body-group weights (HOVER/BDX split upper/lower)
  def _reward_imitation_pos(
      self, data: mjx.Data, ref_index: jax.Array,
  ) -> jax.Array:
    """Weighted joint position tracking — upper body tight (style), lower body loose (physics)."""
    upper_scale = self._config.reward_config.get('imitation_upper_scale', 1.0)
    lower_scale = self._config.reward_config.get('imitation_lower_scale', 1.0)
    # If no split configured, use parent (faster path)
    if upper_scale == 1.0 and lower_scale == 1.0:
      return super()._reward_imitation_pos(data, ref_index)

    diff = data.qpos[7:] - self.ref_data[ref_index][7:self.mjx_model.nq]
    weighted_sq = jp.square(diff) * self._imitation_body_weights
    error = jp.sum(weighted_sq)
    return jp.exp(-0.25 * error)

  # Feet related rewards.

  def _reward_feet_air_time(
      self,
      air_time: jax.Array,
      first_contact: jax.Array,
      threshold_min: float = 0.2,
      threshold_max: float = 0.5,
  ) -> jax.Array:
    air_time = (air_time - threshold_min) * first_contact
    air_time = jp.clip(air_time, max=threshold_max - threshold_min)
    reward = jp.sum(air_time)
    return reward

  def _reward_feet_phase(
      self,
      data: mjx.Data,
      phase: jax.Array,
      foot_height: jax.Array,
      command: jax.Array,
  ) -> jax.Array:
    # Reward for tracking the desired foot height.
    foot_pos = data.site_xpos[self._feet_site_id]
    foot_z = foot_pos[..., -1]
    rz = gait.get_rz(phase, swing_height=foot_height)
    error = jp.sum(jp.square(foot_z - rz))
    reward = jp.exp(-error / 0.01)
    body_linvel = self.get_global_linvel(data)[:2]
    body_angvel = self.get_global_angvel(data)[2]
    linvel_mask = jp.logical_or(
        jp.linalg.norm(body_linvel) > 0.1,
        jp.abs(body_angvel) > 0.1,
    )
    # Ensure no movement at 0 command.
    mask = jp.logical_or(linvel_mask, jp.linalg.norm(command) > 0.01)
    reward *= mask
    return reward

  # Other rewards.

  def _cost_stand_still(
      self, commands: jax.Array, qpos: jax.Array
  ) -> jax.Array:
    cmd_norm = jp.linalg.norm(commands)
    cost = jp.sum(jp.abs(qpos[7:] - self._default_pose[7:]))
    cost *= cmd_norm < 0.01
    return cost
  
  def _cost_pose(self, qpos: jax.Array, commands: jax.Array = None) -> jax.Array:
    # When called from Imitation._get_reward (no commands), use parent implementation
    # (parent uses _hx_idxs which handle ball joint qpos correctly)
    if commands is None:
      return super()._cost_pose(qpos)
    # Joystick-specific: command-aware weights
    weights = jp.where(
        jp.linalg.norm(commands) < 0.01,
        jp.ones_like(self._weights),
        self._weights,
    )
    # Reduce hip roll weight when lateral command is high.
    lateral_cmd = jp.abs(commands[1])
    hip_roll_weight = jp.where(lateral_cmd > 0.3, 0.01, 1.0)
    weights = weights.at[21].set(hip_roll_weight)
    weights = weights.at[27].set(hip_roll_weight)
    # qpos is full data.qpos, _init_q is full init qpos, [7:] strips root
    return jp.sum(jp.square(qpos[7:] - self._init_q[7:]) * weights)

  def sample_command(self, rng: jax.Array, global_step: jax.Array = None) -> jax.Array:
    rng1, rng2, rng3, rng4 = jax.random.split(rng, 4)

    if self._curriculum and global_step is not None:
      return self._sample_curriculum_command(rng1, rng2, rng3, rng4, global_step)

    lin_vel_x = jax.random.uniform(
        rng1, minval=self._config.lin_vel_x[0], maxval=self._config.lin_vel_x[1]
    )
    lin_vel_y = jax.random.uniform(
        rng2, minval=self._config.lin_vel_y[0], maxval=self._config.lin_vel_y[1]
    )
    ang_vel_yaw = jax.random.uniform(
        rng3,
        minval=self._config.ang_vel_yaw[0],
        maxval=self._config.ang_vel_yaw[1],
    )

    # With 10% chance, set everything to zero.
    return jp.where(
        jax.random.bernoulli(rng4, p=0.1),
        jp.zeros(3),
        jp.hstack([lin_vel_x, lin_vel_y, ang_vel_yaw]),
    )

  def _sample_curriculum_command(
      self, rng1, rng2, rng3, rng4, global_step: jax.Array
  ) -> jax.Array:
    """Progressive command difficulty — 5 stages over training.

    All linear velocity ranges are expressed as multiples of ref_walk_speed so
    the curriculum adapts to each motion's natural pace. A slow motion (0.1 m/s)
    gets proportionally smaller commands than a fast one (0.3 m/s). This prevents
    phase-speed coupling from clipping at 2x for the entire early training.

    Stage 0 (0-10%):   Near-reference speed, minimal lateral/yaw
    Stage 1 (10-25%):  Half to full ref speed, slight yaw
    Stage 2 (25-50%):  Add stop (20% zero), moderate yaw
    Stage 3 (50-75%):  Add strafe + mild backward, aggressive yaw
    Stage 4 (75-100%): Full range: -1x to 1.5x ref speed
    """
    # Compute training progress as fraction [0, 1]
    total_steps = self._config.get('curriculum_total_steps', 100_000_000)
    progress = jp.clip(global_step / total_steps, 0.0, 1.0)

    stage = jp.where(progress < 0.10, 0,
            jp.where(progress < 0.25, 1,
            jp.where(progress < 0.50, 2,
            jp.where(progress < 0.75, 3, 4))))

    # ref_walk_speed scaling factor for linear velocities
    s = self._ref_walk_speed if self._phase_speed_coupling else 1.0

    # [x_lo, x_hi, y_lo, y_hi, yaw_lo, yaw_hi, zero_prob]
    # Linear ranges are multiples of ref_walk_speed; yaw stays absolute (rad/s)
    ranges = jp.where(stage == 0,
        jp.array([0.8*s, 1.2*s, -0.1*s, 0.1*s, -0.15, 0.15, 0.0]),
    jp.where(stage == 1,
        jp.array([0.4*s, 1.2*s, -0.2*s, 0.2*s, -0.3, 0.3, 0.0]),
    jp.where(stage == 2,
        jp.array([0.0, 1.3*s, -0.3*s, 0.3*s, -0.5, 0.5, 0.2]),
    jp.where(stage == 3,
        jp.array([-0.3*s, 1.4*s, -0.5*s, 0.5*s, -0.8, 0.8, 0.15]),
        jp.array([-1.0*s, 1.5*s, -0.8*s, 0.8*s, -1.0, 1.0, 0.1]),
    ))))

    lin_vel_x = jax.random.uniform(rng1, minval=ranges[0], maxval=ranges[1])
    lin_vel_y = jax.random.uniform(rng2, minval=ranges[2], maxval=ranges[3])
    ang_vel_yaw = jax.random.uniform(rng3, minval=ranges[4], maxval=ranges[5])

    return jp.where(
        jax.random.bernoulli(rng4, p=ranges[6]),
        jp.zeros(3),
        jp.hstack([lin_vel_x, lin_vel_y, ang_vel_yaw]),
    )
