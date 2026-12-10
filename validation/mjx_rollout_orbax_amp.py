#!/usr/bin/env python3
"""Native orbax → MJX reference rollout for AMP/ADD runs.

Loads a saved orbax checkpoint directly, reconstructs the PPO policy network
from the brax-side config, builds the AMP env from the Hydra config, and
writes `reference_metrics.json` with `source: mjx_gpu`.

AMP/ADD trainers save params as `(normalizer, policy, value)` via the same
`brax.training.agents.ppo.checkpoint` helpers the PPO trainer uses, so the
network reconstruction is identical. The only differences vs `mjx_rollout_orbax`:
  - Hydra config (`.hydra/config.yaml`) uses nested env/motion/reward/amp/push
    sections → reuse `train_artichar_amp.build_env_config` to flatten.
  - Env name comes from `cfg.env.name`, not a top-level `env_name`.

Usage:
    uv run validation/mjx_rollout_orbax_amp.py logs/<exp>
    uv run validation/mjx_rollout_orbax_amp.py --all-add      # 16 ADD-MM+LL
    uv run validation/mjx_rollout_orbax_amp.py --all-amp      # AMP-MM+LL w/ orbax
"""
from __future__ import annotations
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

import functools  # noqa: E402
import jax  # noqa: E402
import numpy as np  # noqa: E402
from omegaconf import DictConfig, OmegaConf  # noqa: E402
from learning.train_artichar_amp import (  # noqa: E402
    build_env_config,
    run_reference_rollout,
)
from brax.training.acme import running_statistics  # noqa: E402
from brax.training import types as bx_types  # noqa: E402
from brax.training.agents.ppo import checkpoint as ppo_ckpt  # noqa: E402
from brax.training.agents.ppo import networks as ppo_networks  # noqa: E402
from mujoco_playground import registry  # noqa: E402
from orbax import checkpoint as ocp  # noqa: E402


def _disable_training_randomization(env_cfg) -> None:
    """Strip training-time stochasticity from env config so the MJX rollout matches
    eval_policy.py (CPU MuJoCo C) and the Unity headless test exactly.

    Sources zeroed:
      - noise_config.level     -> 0.0  (obs noise on qpos/qvel/cvel)
      - action_noise_std       -> 0.0  (Gaussian action noise)
      - push_config.enable     -> False (random body pushes)

    Without this, the MJX rollout would inject ~10% obs noise (training default),
    dragging MJX AFI ~0.04 below CPU/Unity even though the dynamics are the same.
    """
    if 'noise_config' in env_cfg and 'level' in env_cfg.noise_config:
        env_cfg.noise_config.level = 0.0
    if 'action_noise_std' in env_cfg:
        env_cfg.action_noise_std = 0.0
    if 'push_config' in env_cfg and 'enable' in env_cfg.push_config:
        env_cfg.push_config.enable = False


def _pick_latest_step(ckpt_root: Path) -> Path:
    steps = sorted(
        p for p in ckpt_root.iterdir()
        if p.is_dir() and p.name.isdigit()
    )
    if not steps:
        raise FileNotFoundError(f'no numeric step dirs in {ckpt_root}')
    return steps[-1]


def rollout_one(
    log_dir: Path,
    step_dir: Path | None = None,
    num_envs: int = 1,
    duration_seconds: float = 10.0,
) -> Path:
    hydra_cfg_path = log_dir / '.hydra' / 'config.yaml'
    if not hydra_cfg_path.exists():
        raise FileNotFoundError(f'no .hydra/config.yaml at {hydra_cfg_path}')
    cfg = OmegaConf.load(hydra_cfg_path)
    assert isinstance(cfg, DictConfig), f'expected dict config, got {type(cfg)}'

    env_name = cfg.env.name
    env_cfg = build_env_config(cfg)
    _disable_training_randomization(env_cfg)
    print('  randomization disabled: noise_config.level=0, action_noise_std=0, '
          'push_config.enable=False')
    mjcf_file = str(cfg.motion.mjcf_file)
    ref = cfg.motion.ref_data
    ref_motion_csv = str(ref[0]) if OmegaConf.is_list(ref) else str(ref)

    ckpt_root = log_dir / 'checkpoints'
    if step_dir is None:
        step_dir = _pick_latest_step(ckpt_root)
    print(f'[rollout] {log_dir.name}')
    print(f'  env_name : {env_name}')
    print(f'  ckpt step: {step_dir.name}')
    print(f'  mjcf     : {mjcf_file}')
    print(f'  ref      : {ref_motion_csv}')

    from etils import epath
    step_epath = epath.Path(str(step_dir))

    # Build the env first — we need obs_size / action_size for the manual
    # network reconstruction fallback.
    env = registry.load(env_name, config=env_cfg)

    step_config = step_epath / 'ppo_network_config.json'
    if step_config.exists():
        # Newer brax: per-step config embedded in orbax dir.
        net_cfg = ppo_ckpt.load_config(step_epath)
        params = ppo_ckpt.load(step_epath)
        network = ppo_ckpt._get_ppo_network(
            net_cfg, ppo_networks.make_ppo_networks
        )
    else:
        # Older saves (e.g. April-2026 ADD runs) stored raw orbax only.
        # Rebuild the network from the Hydra config and load params directly.
        print('  config   : ppo_network_config.json missing — rebuilding '
              'network from Hydra cfg')

        # Detect the "no-manifest" failure mode up-front. The 2026-04-10 ADD
        # runs were saved with an incomplete orbax writer and the OCDBT store
        # has no enumerable keys — the data blobs under ocdbt.process_0/d/
        # are orphaned without a manifest.ocdbt or _CHECKPOINT_METADATA and
        # cannot be restored by any standard orbax API. Fail fast with a
        # clear diagnostic rather than letting deep orbax raise cryptically.
        manifest = step_epath / 'manifest.ocdbt'
        ckpt_meta = step_epath / '_CHECKPOINT_METADATA'
        if not manifest.exists() and not ckpt_meta.exists():
            raise RuntimeError(
                f'orbax store at {step_epath} has no manifest.ocdbt or '
                '_CHECKPOINT_METADATA — the OCDBT pytree structure is '
                'unrecoverable. These checkpoints must be retrained to '
                'produce authentic mjx_gpu reference_metrics.'
            )

        net_section = cfg.get('network', cfg.ppo)
        policy_sizes = tuple(net_section.policy_hidden_layer_sizes)
        value_sizes = tuple(net_section.value_hidden_layer_sizes)
        normalize = bool(getattr(net_section, 'normalize_observations',
                                 getattr(cfg.ppo, 'normalize_observations',
                                         True)))
        preprocess_fn = (
            running_statistics.normalize if normalize
            else bx_types.identity_observation_preprocessor
        )  # type: ignore[assignment]
        obs_size = env.observation_size
        action_size = env.action_size
        network_factory = functools.partial(
            ppo_networks.make_ppo_networks,
            policy_hidden_layer_sizes=policy_sizes,
            value_hidden_layer_sizes=value_sizes,
        )
        network = network_factory(
            observation_size=obs_size,
            action_size=action_size,
            preprocess_observations_fn=preprocess_fn,  # type: ignore[arg-type]
        )
        # Raw orbax load (works without brax metadata).
        metadata = ocp.PyTreeCheckpointer().metadata(
            step_epath
        ).item_metadata
        restore_args = jax.tree.map(
            lambda _: ocp.RestoreArgs(restore_type=np.ndarray), metadata
        )
        target = ocp.PyTreeCheckpointer().restore(
            step_epath,
            ocp.args.PyTreeRestore(restore_args=restore_args),
            item=None,
        )
        # Brax reconstructs the running-stats state wrapper.
        state_dict = target[0]
        if isinstance(state_dict.get('count'), dict) and 'hi' in state_dict['count']:
            state_dict['count'] = bx_types.UInt64(**state_dict['count'])
        target[0] = running_statistics.RunningStatisticsState(**state_dict)
        params = target
    make_inference_fn = ppo_networks.make_inference_fn(network)
    run_reference_rollout(
        env=env,
        make_inference_fn=make_inference_fn,
        params=params,
        cfg=None,
        ckpt_path=ckpt_root,
        num_envs=num_envs,
        duration_seconds=duration_seconds,
        ref_motion_csv=ref_motion_csv,
        mjcf_file=mjcf_file,
    )
    out = ckpt_root / 'reference_metrics.json'
    print(f'  wrote    : {out}')
    return out


def _load_best_runs(categories: list[str]) -> list[Path]:
    sys.path.insert(0, str(PROJECT_ROOT / 'validation'))
    from experiments_config import EXPERIMENTS
    out = []
    for cat in categories:
        for run in EXPERIMENTS.get(cat, []):
            out.append(PROJECT_ROOT / 'logs' / run)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('log_dir', nargs='?', default=None)
    ap.add_argument('--step', default=None)
    ap.add_argument('--num-envs', type=int, default=1,
                    help='Default 1: deterministic single-env rollout from ref_data[0] (apples-to-apples with CPU/Unity)')
    ap.add_argument('--duration', type=float, default=10.0)
    ap.add_argument('--all-add', action='store_true',
                    help='Process all 16 canonical ADD-MM + ADD-LL runs')
    ap.add_argument('--all-amp', action='store_true',
                    help='Process all 16 canonical AMP-MM + AMP-LL runs (orbax only)')
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()

    if args.all_add:
        targets = _load_best_runs(['ADD-MM', 'ADD-LL'])
    elif args.all_amp:
        targets = _load_best_runs(['AMP-MM', 'AMP-LL'])
    elif args.log_dir:
        targets = [Path(args.log_dir).resolve()]
    else:
        ap.error('provide log_dir, --all-add, or --all-amp')

    # Filter to runs that actually have orbax (skip bridge-only runs cleanly)
    filtered = []
    for t in targets:
        ckpt_root = t / 'checkpoints'
        if not ckpt_root.is_dir():
            print(f'[skip] {t.name}: no checkpoints dir')
            continue
        has_orbax = any(p.is_dir() and p.name.isdigit()
                        for p in ckpt_root.iterdir())
        if not has_orbax:
            print(f'[skip] {t.name}: no orbax step dir')
            continue
        filtered.append(t)

    for log_dir in filtered:
        out = log_dir / 'checkpoints' / 'reference_metrics.json'
        if out.exists() and not args.force:
            # Re-run only if existing file is from the onnx bridge.
            try:
                import json
                src = json.loads(out.read_text()).get('source', 'unknown')
                if src == 'mjx_gpu':
                    print(f'[skip] {log_dir.name}: already authentic mjx_gpu')
                    continue
                print(f'[re-run] {log_dir.name}: overwriting bridge source')
            except Exception:
                pass
        step_dir = (log_dir / 'checkpoints' / args.step) if args.step else None
        try:
            rollout_one(
                log_dir,
                step_dir=step_dir,
                num_envs=args.num_envs,
                duration_seconds=args.duration,
            )
        except Exception as e:
            print(f'[FAIL] {log_dir.name}: {type(e).__name__}: {e}')
            import traceback; traceback.print_exc()


if __name__ == '__main__':
    main()
