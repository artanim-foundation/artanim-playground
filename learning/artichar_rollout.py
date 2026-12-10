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
"""End-of-training MJX rollout shared by the Artichar PPO and AMP trainers.

Writes ``reference_metrics.json`` next to the checkpoints, so the MJX stage of
the MJX / CPU / Unity comparison never needs a retrain.
"""

import json
from pathlib import Path
import time
from typing import Any, Dict

import jax
import jax.numpy as jp
from mujoco import mjx
import numpy as np


def run_reference_rollout(
    env,
    make_inference_fn,
    params,
    cfg,
    ckpt_path,
    num_envs: int = 1,
    duration_seconds: float = 10.0,
    seed: int = 42,
    ref_motion_csv: str | None = None,
    mjcf_file: str | None = None,
) -> Dict[str, Any]:
  """Deterministic single-env MJX rollout (apples-to-apples with CPU/Unity).

  Starts from ``ref_data[0]`` with root x,y zeroed (matches
  ``validation/eval_policy.py`` and Unity deployment). Saves the full qpos
  trajectory and aggregate reward metrics to ``reference_metrics.json``.

  ``num_envs`` defaults to 1: this is a final-validation rollout, not
  training-time eval. Random reset / multi-env was the old behaviour and
  caused MJX trajectories to drift from t=0 (env 0 sampled a random ref
  index), making MJX vs CPU/Unity not directly comparable.

  Args:
    env: Single-env MJX environment.
    make_inference_fn: Policy factory from ppo_amp_train.train() (AMP) or
      ppo.train() (DeepMimic).
    params: Trained policy parameters.
    cfg: Hydra DictConfig with motion.ref_data, motion.mjcf_file, etc.
      May be ``None`` when the caller supplies ``ref_motion_csv`` /
      ``mjcf_file`` directly (e.g. absl-flag-driven train_artichar_ppo).
    ckpt_path: Directory to save reference_metrics.json.
    num_envs: Number of parallel environments (default 1 for deterministic
      apples-to-apples eval).
    duration_seconds: Rollout duration in seconds.
    seed: RNG seed for the (still vmapped) inference call.
    ref_motion_csv: Override for ``cfg.motion.ref_data``.
    mjcf_file: Override for ``cfg.motion.mjcf_file``.

  Returns:
    Dict with aggregate metrics and representative qpos (same as JSON schema).
  """
  ctrl_dt = env.dt
  num_steps = int(duration_seconds / ctrl_dt)
  nq = env.mj_model.nq
  nv = env.mj_model.nv

  inference_fn = make_inference_fn(params, deterministic=True)

  vmapped_reset = jax.jit(jax.vmap(env.reset))
  vmapped_step = jax.jit(jax.vmap(env.step))
  vmapped_inference = jax.jit(jax.vmap(inference_fn))

  rng = jax.random.PRNGKey(seed)
  rng_keys = jax.random.split(rng, num_envs)
  state = vmapped_reset(rng_keys)

  # Override reset state to deterministic t=0 init from ref_data[0], with root
  # x,y zeroed — exactly matches validation/eval_policy.py CPU rollout and
  # Unity deployment. env.reset() samples a random ref_index, so we patch
  # qpos/qvel/info post-reset and call mjx.forward to recompute derived fields.
  ref_qpos0 = jp.asarray(env.ref_data[0, :nq], dtype=state.data.qpos.dtype)
  ref_qpos0 = ref_qpos0.at[0].set(0.0).at[1].set(0.0)
  ref_qvel0 = jp.asarray(env.ref_data[0, nq:nq + nv], dtype=state.data.qvel.dtype)
  qpos_b = jp.broadcast_to(ref_qpos0, (num_envs, nq))
  qvel_b = jp.broadcast_to(ref_qvel0, (num_envs, nv))
  data_reset = state.data.replace(qpos=qpos_b, qvel=qvel_b)
  data_reset = jax.jit(jax.vmap(lambda d: mjx.forward(env.mjx_model, d)))(data_reset)
  new_info = dict(state.info)
  if 'ref_index' in new_info:
    new_info['ref_index'] = jp.zeros_like(new_info['ref_index'])
  if 'initial_ref_index' in new_info:
    new_info['initial_ref_index'] = jp.zeros_like(new_info['initial_ref_index'])
  if 'total_steps' in new_info:
    new_info['total_steps'] = jp.zeros_like(new_info['total_steps'])
  if 'ref_loop' in new_info:
    new_info['ref_loop'] = jp.zeros_like(new_info['ref_loop'])
  if 'phase' in new_info:
    new_info['phase'] = jp.zeros_like(new_info['phase'])
  state = state.replace(data=data_reset, info=new_info)

  all_qpos_env0 = []
  all_heights = []
  all_dones = []
  reward_accums = {}
  start_xy = np.array(state.data.qpos[:, :2])

  rng, rollout_rng = jax.random.split(rng)

  print(f"\nRunning reference rollout: {num_envs} env(s) x {num_steps} steps ({duration_seconds}s, deterministic t=0 init)...")
  t0 = time.time()

  for step_i in range(num_steps):
    act_rng = jax.random.fold_in(rollout_rng, step_i)
    act_rngs = jax.random.split(act_rng, num_envs)
    action, _ = vmapped_inference(state.obs, act_rngs)

    state = vmapped_step(state, action)

    qpos_all = np.array(state.data.qpos)
    all_qpos_env0.append(qpos_all[0].tolist())
    all_heights.append(qpos_all[:, 2])
    all_dones.append(np.array(state.done))

    for k, v in state.metrics.items():
      if k.startswith('reward/'):
        short_key = k[len('reward/'):]
        if short_key not in reward_accums:
          reward_accums[short_key] = []
        reward_accums[short_key].append(np.array(v))

  elapsed = time.time() - t0
  end_xy = np.array(state.data.qpos[:, :2])
  print(f"  Completed in {elapsed:.1f}s ({num_steps * num_envs / elapsed:.0f} steps/s)")

  # Stack collected data
  heights = np.stack(all_heights)   # (num_steps, num_envs)
  dones = np.stack(all_dones)       # (num_steps, num_envs)

  # Survival: env survived if height > 0.3 at ALL steps
  survived = np.all(heights > 0.3, axis=0)  # (num_envs,)
  survival_rate = float(np.mean(survived))

  # Per-env average height
  avg_height_per_env = np.mean(heights, axis=0)  # (num_envs,)

  # Distance traveled per env
  distances = np.linalg.norm(end_xy - start_xy, axis=1)  # (num_envs,)

  # Aggregate reward metrics: per-env mean across steps, then overall mean/std
  aggregate = {}
  for key, step_values in reward_accums.items():
    stacked = np.stack(step_values)  # (num_steps, num_envs)
    per_env_mean = np.mean(stacked, axis=0)  # (num_envs,)
    aggregate[key] = {
        'mean': float(np.mean(per_env_mean)),
        'std': float(np.std(per_env_mean)),
    }

  aggregate['survival_rate'] = float(survival_rate)
  aggregate['avg_height'] = {
      'mean': float(np.mean(avg_height_per_env)),
      'std': float(np.std(avg_height_per_env)),
  }
  aggregate['distance'] = {
      'mean': float(np.mean(distances)),
      'std': float(np.std(distances)),
  }

  # Extract motion file paths: explicit args win, otherwise pull from Hydra cfg.
  if ref_motion_csv is None:
    ref_motion_csv = str(getattr(cfg.motion, 'ref_data', '')) if cfg is not None else ''
  if mjcf_file is None:
    mjcf_file = str(getattr(cfg.motion, 'mjcf_file', '')) if cfg is not None else ''

  result = {
      'source': 'mjx_gpu',
      'num_envs': num_envs,
      'duration_seconds': duration_seconds,
      'ctrl_dt': ctrl_dt,
      'num_steps': num_steps,
      'ref_motion_csv': ref_motion_csv,
      'mjcf_file': mjcf_file,
      'aggregate': aggregate,
      'representative_qpos': {
          'env_index': 0,
          'nq': nq,
          'num_frames': len(all_qpos_env0),
          'qpos': all_qpos_env0,
      },
  }

  # Save to checkpoint directory
  out_path = Path(ckpt_path) / 'reference_metrics.json'
  with open(out_path, 'w') as f:
    json.dump(result, f, indent=2)

  print(f"\n{'─' * 40}")
  print("Reference Rollout Metrics")
  print(f"{'─' * 40}")
  print(f"  survival_rate: {survival_rate:.3f}")
  print(f"  avg_height: {aggregate['avg_height']['mean']:.3f} +/- {aggregate['avg_height']['std']:.3f}")
  print(f"  distance: {aggregate['distance']['mean']:.3f} +/- {aggregate['distance']['std']:.3f}")
  for k, v in aggregate.items():
    if isinstance(v, dict) and k not in ('avg_height', 'distance'):
      print(f"  {k}: {v['mean']:.4f} +/- {v['std']:.4f}")
  print(f"  Saved to: {out_path}")
  print(f"{'─' * 40}")

  return result
