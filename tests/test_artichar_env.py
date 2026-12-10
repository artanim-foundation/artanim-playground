"""Artichar envs load from upstream's registry and step on CPU."""
import pathlib

import jax
import jax.numpy as jp
import pytest

from mujoco_playground import registry
from mujoco_playground._src.locomotion import artichar  # noqa: F401  registers the envs

DEMO = pathlib.Path(__file__).parents[1] / "tests/fixtures/neutral_mm"
XML = DEMO / "20251001_WalkCycleNeutral_MM_mink_P6_fix_stiffness.xml"
CSV = DEMO / "20251001_WalkCycleNeutral_MM_mink.csv"


def _load(env_name):
  cfg = registry.get_default_config(env_name)
  cfg.mjcf_file, cfg.ref_data = str(XML), str(CSV)
  if jax.default_backend() == "cpu":
    cfg.impl = "jax"  # MuJoCo Warp needs a GPU
  return registry.load(env_name, config=cfg)


def _step(env_name, n=5, env=None):
  env = env or _load(env_name)
  state = jax.jit(env.reset)(jax.random.PRNGKey(0))
  step = jax.jit(env.step)
  for _ in range(n):
    state = step(state, jp.zeros(env.action_size))
  return env, state


@pytest.mark.parametrize("env_name, obs_dim", [
    ("ArticharDeepMimicImitationFlatTerrain", 191),
    ("ArticharAMPImitationFlatTerrain", 191),
    # Joystick envs append the (vx, vy, yaw rate) command.
    ("ArticharDeepMimicJoystickFlatTerrain", 194),
    ("ArticharADDJoystickFlatTerrain", 194),
])
def test_env_steps(env_name, obs_dim):
  env, state = _step(env_name)
  obs = state.obs["state"] if isinstance(state.obs, dict) else state.obs
  assert obs.shape[-1] == obs_dim
  assert bool(jp.isfinite(state.reward))


def test_amp_obs_present():
  env, state = _step("ArticharAMPImitationFlatTerrain")
  amp_obs = state.info["amp_obs"]
  assert amp_obs.shape == (env.amp_transition_dim,)
  assert bool(jp.any(amp_obs != 0))


def test_add_displacement_is_ref_minus_agent():
  env = _load("ArticharAMPImitationFlatTerrain")
  # Distinct rows: row i is all i, so a wrong frame index shows up in the displacement.
  ref = jp.arange(len(env.ref_data), dtype=jp.float32)[:, None] * jp.ones(env.amp_obs_dim)
  env.set_ref_amp_obs(ref)
  prev = jax.jit(env.reset)(jax.random.PRNGKey(0))
  state = jax.jit(env.step)(prev, jp.zeros(env.action_size))
  i_prev, i_curr = int(prev.info["ref_index"]), int(state.info["ref_index"])
  assert i_prev != i_curr
  d = env.amp_obs_dim
  add_obs, amp_obs = state.info["add_obs"], state.info["amp_obs"]
  assert add_obs.shape == (env.amp_transition_dim,)
  assert jp.allclose(add_obs[:d], ref[i_prev] - amp_obs[:d], atol=1e-5)
  assert jp.allclose(add_obs[d:], ref[i_curr] - amp_obs[d:], atol=1e-5)


@pytest.mark.parametrize("env_name", [
    "ArticharAMPJoystickFlatTerrain",
    "ArticharGoToTargetFlatTerrain",
    "ArticharAMPGoToTargetFlatTerrain",
])
def test_env_builds(env_name):
  env = _load(env_name)
  assert env.action_size > 0
