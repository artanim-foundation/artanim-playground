"""Every Hydra release config of the AMP trainer composes and names a known env."""
import pathlib

from hydra import compose, initialize_config_dir
import pytest

from mujoco_playground import locomotion
from mujoco_playground._src.locomotion import artichar  # noqa: F401  registers the envs

CONF = pathlib.Path(__file__).parents[1] / "learning" / "conf"
RELEASE = [
    "config", "release_amp_mm", "release_amp_ll_smooth",
    "release_add_mm", "release_add_ll",
    "release_add_joystick_mm", "release_add_joystick_ll",
]
MOTIONS = sorted(p.stem for p in (CONF / "motion").glob("*.yaml"))


def _compose(name, overrides=()):
  with initialize_config_dir(config_dir=str(CONF), version_base=None):
    return compose(config_name=name, overrides=list(overrides))


@pytest.mark.parametrize("name", RELEASE)
def test_release_config_composes(name):
  cfg = _compose(name)
  assert cfg.env.name in locomotion._envs
  assert cfg.ppo.num_envs > 0
  assert cfg.env.ctrl_dt > 0
  # fbx2mj_mink.py writes data/{MM,LL}/<stem>_mink.{xml,csv}.
  assert cfg.motion.mjcf_file.startswith("data/")
  assert cfg.motion.ref_data.startswith("data/")


@pytest.mark.parametrize("name", RELEASE)
def test_trainer_builds_env_config(name):
  from learning import train_artichar_amp  # pylint: disable=import-outside-toplevel
  env_cfg = train_artichar_amp.build_env_config(_compose(name))
  assert env_cfg.naconmax > 0
  assert env_cfg.mjcf_file.startswith("data/")


@pytest.mark.parametrize("motion", MOTIONS)
def test_motion_paths(motion):
  cfg = _compose("config", [f"motion={motion}"])
  skeleton = "LL" if "_ll_" in motion else "MM"
  assert cfg.motion.mjcf_file.startswith(f"data/{skeleton}/")
  assert cfg.motion.mjcf_file.endswith("_mink.xml")
  assert cfg.motion.ref_data.startswith(f"data/{skeleton}/")


@pytest.mark.parametrize("name", [
    "release_add_mm", "release_add_ll",
    "release_add_joystick_mm", "release_add_joystick_ll",
])
def test_add_configs_use_hybrid_reward(name):
  cfg = _compose(name)
  assert cfg.amp.use_add
  assert cfg.amp.task_reward_weight > 0
