#!/usr/bin/env python3
"""Native orbax → MJX reference rollout for vanilla PPO (DeepMimic) runs.

Loads a saved orbax checkpoint directly, reconstructs the PPO network and
inference fn via brax's own factory (no ONNX in the path), spins up the
original MJX env from `config.yaml`, and writes `reference_metrics.json`
into the `checkpoints/` dir — same schema the training script produces.

Target: P6 DM-MM runs, the only category with intact orbax. AMP / ADD
rollouts need a different entry point (they also save normalizer for the
discriminator) and are handled by retraining.

Usage:
    uv run validation/mjx_rollout_orbax.py logs/<exp>
    uv run validation/mjx_rollout_orbax.py logs/<exp> --step 000100270080
    uv run validation/mjx_rollout_orbax.py --all-p6-dm-mm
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

import yaml
# Import train_artichar_amp.run_reference_rollout first — pulls in utils.py which
# sets jax_num_cpu_devices, which must happen before any JAX op is triggered
# (registry.load triggers warp/JAX).
from learning.train_artichar_amp import run_reference_rollout  # noqa: E402
from brax.training.agents.ppo import checkpoint as ppo_ckpt  # noqa: E402
from brax.training.agents.ppo import networks as ppo_networks  # noqa: E402
from ml_collections import config_dict  # noqa: E402
from mujoco_playground import registry  # noqa: E402


def _to_config_dict(d):
    """Recursively convert plain dict/list → ml_collections.ConfigDict."""
    if isinstance(d, dict):
        r = config_dict.ConfigDict()
        for k, v in d.items():
            r[k] = _to_config_dict(v)
        return r
    if isinstance(d, list):
        return [_to_config_dict(x) for x in d]
    return d


def _disable_training_randomization(env_cfg):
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
    num_envs: int = 1024,
    duration_seconds: float = 10.0,
) -> Path:
    cfg_path = log_dir / 'config.yaml'
    if not cfg_path.exists():
        raise FileNotFoundError(f'no config.yaml at {cfg_path}')
    with open(cfg_path) as f:
        run_cfg = yaml.safe_load(f)

    env_name = run_cfg['env_name']
    raw_env = run_cfg['env_config']
    env_cfg = _to_config_dict(raw_env)
    assert isinstance(env_cfg, config_dict.ConfigDict)
    _disable_training_randomization(env_cfg)
    print('  randomization disabled: noise_config.level=0, action_noise_std=0, '
          'push_config.enable=False')
    mjcf_file = str(raw_env.get('mjcf_file', ''))
    ref_raw = raw_env.get('ref_data', '')
    ref_motion_csv = ref_raw if isinstance(ref_raw, str) else (
        ref_raw[0] if ref_raw else ''
    )

    ckpt_root = log_dir / 'checkpoints'
    if step_dir is None:
        step_dir = _pick_latest_step(ckpt_root)
    print(f'[rollout] {log_dir.name}')
    print(f'  env_name : {env_name}')
    print(f'  ckpt step: {step_dir.name}')
    print(f'  mjcf     : {mjcf_file}')
    print(f'  ref      : {ref_motion_csv}')

    # Load orbax params + network config via brax helpers (handles serialized
    # activation/initializer functions and the tuple pytree structure).
    from etils import epath
    step_epath = epath.Path(str(step_dir))
    net_cfg = ppo_ckpt.load_config(step_epath)
    params = ppo_ckpt.load(step_epath)
    network = ppo_ckpt._get_ppo_network(net_cfg, ppo_networks.make_ppo_networks)
    make_inference_fn = ppo_networks.make_inference_fn(network)

    # Build env (same registry path as training).
    env = registry.load(env_name, config=env_cfg)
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


P6_DM_MM_RUNS = [
    'ArticharDeepMimicImitationFlatTerrain-20260420-224229-P6-DM-Neutral-100M',
    'ArticharDeepMimicImitationFlatTerrain-20260421-100624-P6-DM-Angry-100M-v2',
    'ArticharDeepMimicImitationFlatTerrain-20260421-001511-P6-DM-Drag-100M',
    'ArticharDeepMimicImitationFlatTerrain-20260421-010645-P6-DM-Fashion-100M',
    'ArticharDeepMimicImitationFlatTerrain-20260421-015826-P6-DM-Happy-100M',
    'ArticharDeepMimicImitationFlatTerrain-20260421-023926-P6-DM-Relaxed-100M',
    'ArticharDeepMimicImitationFlatTerrain-20260421-031549-P6-DM-Sad-100M',
    'ArticharDeepMimicImitationFlatTerrain-20260421-035221-P6-DM-Wounded-100M',
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('log_dir', nargs='?', default=None,
                    help='Path to logs/<exp> dir')
    ap.add_argument('--step', default=None,
                    help='Step dir name (default: latest)')
    ap.add_argument('--num-envs', type=int, default=1,
                    help='Default 1: deterministic single-env rollout from ref_data[0] (apples-to-apples with CPU/Unity)')
    ap.add_argument('--duration', type=float, default=10.0)
    ap.add_argument('--all-p6-dm-mm', action='store_true',
                    help='Process all 8 P6 DM-MM canonical runs')
    ap.add_argument('--force', action='store_true',
                    help='Overwrite existing reference_metrics.json')
    args = ap.parse_args()

    if args.all_p6_dm_mm:
        targets = [PROJECT_ROOT / 'logs' / r for r in P6_DM_MM_RUNS]
    elif args.log_dir:
        targets = [Path(args.log_dir).resolve()]
    else:
        ap.error('provide log_dir or --all-p6-dm-mm')

    for log_dir in targets:
        out = log_dir / 'checkpoints' / 'reference_metrics.json'
        if out.exists() and not args.force:
            print(f'[skip] {log_dir.name} (reference_metrics.json exists; use --force)')
            continue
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
