"""Artichar humanoid environments (DeepMimic, AMP, ADD, Joystick).

Importing this package registers the environments in mujoco_playground's locomotion registry.
"""
import functools

from ml_collections import config_dict
from mujoco_playground._src import locomotion
from mujoco_playground._src.locomotion.artichar import amp_imitation
from mujoco_playground._src.locomotion.artichar import amp_joystick
from mujoco_playground._src.locomotion.artichar import amp_wrapper
from mujoco_playground._src.locomotion.artichar import go_to_target
from mujoco_playground._src.locomotion.artichar import imitation
from mujoco_playground._src.locomotion.artichar import joystick
from mujoco_playground._src.locomotion.artichar import randomize

Imitation = imitation.Imitation
AMPImitation = amp_imitation.AMPImitation
AMPWrapper = amp_wrapper.AMPWrapper
Joystick = joystick.Joystick
GoToTarget = go_to_target.GoToTarget
AMPJoystick = amp_joystick.AMPJoystick


def _register(name, env_class, default_config):
  locomotion.register_environment(
      name, functools.partial(env_class, task="flat_terrain"), default_config
  )
  # register_environment() has no randomizer argument.
  locomotion._randomizer[name] = randomize.domain_randomize  # pylint: disable=protected-access


def _amp_wrapped(env_class):
  """Factory: `env_class` wrapped with AMPWrapper for AMP observations."""
  def make(config, task="flat_terrain", config_overrides=None):
    num_styles = config.get("style", config_dict.create()).get("num_styles", 0)
    return AMPWrapper(
        env_class(config=config, task=task, config_overrides=config_overrides),
        num_styles=num_styles,
    )
  return make


def _with_amp_obs(default_config):
  """Default config of `default_config` plus the AMP observation settings."""
  def make():
    config = default_config()
    config.amp = amp_imitation.default_config().amp
    return config
  return make


_register("ArticharDeepMimicImitationFlatTerrain", Imitation, imitation.default_config)
_register("ArticharAMPImitationFlatTerrain", AMPImitation, amp_imitation.default_config)
_register("ArticharDeepMimicJoystickFlatTerrain", Joystick, joystick.default_config)
_register("ArticharGoToTargetFlatTerrain", GoToTarget, go_to_target.default_config)
_register("ArticharAMPJoystickFlatTerrain", _amp_wrapped(Joystick), _with_amp_obs(joystick.default_config))
_register("ArticharAMPGoToTargetFlatTerrain", _amp_wrapped(GoToTarget), _with_amp_obs(go_to_target.default_config))
_register("ArticharADDJoystickFlatTerrain", AMPJoystick, amp_joystick.default_config)
