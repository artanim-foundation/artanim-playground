#!/usr/bin/env python3
"""Compute paper-matched EE-distance + joint-angle metrics for Unity ADD from CSV rollouts.

Why this exists:
  The main pipeline (validation/compute_web_vs_unity.py) reads Unity qpos JSON
  exports from unity_physics_controller/Exports/. ADD experiments have no
  qpos JSON there — only world-space `_UNITY.csv` rollouts under
  validation/deepmimic/results/<exp>/. This script reads those CSVs directly
  and computes the same two metrics as compute_web_vs_unity.py:

    * EE distance (mm): mean |d_res - d_ref| over hands+feet and frames,
      where d = ||EE_pos - Hips_pos|| (fig2a's root-relative reach).
    * Joint orientation (deg): mean geodesic angle between result and
      reference world body quaternions, over the 22 named joints (fig1's
      ang_diff).

  Both metrics are coordinate-frame invariant (Euclidean norm of relative
  position; relative-rotation angle between two quaternions in the same
  frame), so they match qpos-pipeline values without going through mj_forward.

Output: validation/web_results/unity_add_metrics.json keyed by
        f"add_{skel.lower()}_{motion.lower()}".

Usage:
    uv run validation/compute_unity_add_from_csv.py
    uv run validation/compute_unity_add_from_csv.py --methods DM,ADD  # sanity check DM
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

from validation.experiments_config import EXPERIMENTS, MOTIONS  # noqa: E402

RESULTS_DIR = PROJECT_ROOT / 'validation' / 'deepmimic' / 'results'

JOINT_NAMES = [
    'Hips', 'LeftUpperLeg', 'LeftLowerLeg', 'LeftFoot', 'LeftToes',
    'RightUpperLeg', 'RightLowerLeg', 'RightFoot', 'RightToes',
    'Spine', 'Chest', 'UpperChest',
    'LeftShoulder', 'LeftUpperArm', 'LeftLowerArm', 'LeftHand',
    'Neck', 'Head',
    'RightShoulder', 'RightUpperArm', 'RightLowerArm', 'RightHand',
]
EE_NAMES = ['LeftHand', 'RightHand', 'LeftFoot', 'RightFoot']
MAX_DURATION = 3.0  # seconds — matches the paper fig2a window


def _truncate(df: pd.DataFrame, max_duration: float) -> pd.DataFrame:
    """Trim to first max_duration seconds, mirroring load_qpos_json."""
    t0 = float(df['time'].iloc[0])
    return df[df['time'] <= t0 + max_duration + 1e-9].reset_index(drop=True)


def _xpos(df: pd.DataFrame, joint: str) -> np.ndarray:
    return df[[f'_pos_{joint}_x', f'_pos_{joint}_y', f'_pos_{joint}_z']].values


def _xquat_wxyz(df: pd.DataFrame, joint: str) -> np.ndarray:
    """Unity stores quaternions as (x,y,z,w). Reorder to (w,x,y,z) for the
    geodesic-angle formula and normalize for safety."""
    qx = df[f'_rot_{joint}_x'].values
    qy = df[f'_rot_{joint}_y'].values
    qz = df[f'_rot_{joint}_z'].values
    qw = df[f'_rot_{joint}_w'].values
    q = np.column_stack([qw, qx, qy, qz])
    n = np.linalg.norm(q, axis=1, keepdims=True).clip(1e-12)
    return q / n


def compute_pair_frames(res: pd.DataFrame, ref: pd.DataFrame,
                        max_duration: float = MAX_DURATION) -> dict:
    """EE-distance (mm) + joint-angle (deg) for two already-loaded frames.

    Expects Artichar-style columns (`_pos_<joint>_x`, `_rot_<joint>_w`). The
    modular-agents PHY/REF exports use `PHY_`/`REF_` prefixes instead, so the
    caller renames those to `_` before passing the frames here (keeps a single
    metric implementation shared by playground and modular baselines).
    """
    res = _truncate(res, max_duration)
    ref = _truncate(ref, max_duration)
    n = min(len(res), len(ref))
    res = res.iloc[:n].reset_index(drop=True)
    ref = ref.iloc[:n].reset_index(drop=True)

    # EE distance: per-EE scalar |EE - Hips|, then |d_res - d_ref| averaged
    # over the four hand/foot EEs and over frames. *1000 → millimetres.
    hips_res = _xpos(res, 'Hips')
    hips_ref = _xpos(ref, 'Hips')
    ee_stack = []
    for ee in EE_NAMES:
        d_res = np.linalg.norm(_xpos(res, ee) - hips_res, axis=1)
        d_ref = np.linalg.norm(_xpos(ref, ee) - hips_ref, axis=1)
        ee_stack.append(np.abs(d_res - d_ref))
    per_frame_ee_mm = np.mean(np.stack(ee_stack, axis=1), axis=1) * 1000.0

    # Joint orientation: per-joint geodesic angle 2·arccos|<q_res, q_ref>|,
    # averaged over the 22 named bodies and over frames. → degrees.
    ang_stack = []
    for joint in JOINT_NAMES:
        q_res = _xquat_wxyz(res, joint)
        q_ref = _xquat_wxyz(ref, joint)
        dots = np.abs(np.sum(q_res * q_ref, axis=1))
        ang_stack.append(2.0 * np.arccos(np.clip(dots, 0.0, 1.0)))
    per_frame_jang_deg = np.degrees(np.mean(np.stack(ang_stack, axis=1), axis=1))

    return {
        'num_frames': n,
        'duration_seconds': float(res['time'].iloc[-1] - res['time'].iloc[0])
                            if n > 1 else 0.0,
        'ee_dist_err_mm': float(np.mean(per_frame_ee_mm)),
        'ee_dist_err_std_mm': float(np.std(per_frame_ee_mm)),
        'joint_angle_err_deg': float(np.mean(per_frame_jang_deg)),
        'joint_angle_err_std_deg': float(np.std(per_frame_jang_deg)),
    }


def compute_pair(unity_csv: Path, ref_csv: Path,
                 max_duration: float = MAX_DURATION) -> dict:
    """EE-distance (mm) + joint-angle (deg) for one (UNITY, REF) CSV pair."""
    return compute_pair_frames(pd.read_csv(unity_csv), pd.read_csv(ref_csv),
                               max_duration)


def find_csv_pair(exp_id: str) -> tuple[Path | None, Path | None]:
    """Locate (UNITY, REF) CSV pair under validation/deepmimic/results/<exp>/.

    Some experiments have multiple naming variants (mink, mink_smooth) — pick
    the newest CSV by mtime. If both UNITY and REF are present we return them,
    otherwise (None, None) so the caller can skip the cell.
    """
    exp_dir = RESULTS_DIR / exp_id
    if not exp_dir.exists():
        return None, None
    unity = sorted(exp_dir.glob('*_UNITY.csv'), key=lambda p: p.stat().st_mtime)
    ref = sorted(exp_dir.glob('*_REF.csv'), key=lambda p: p.stat().st_mtime)
    return (unity[-1] if unity else None), (ref[-1] if ref else None)


def main():
    parser = argparse.ArgumentParser(description=(__doc__ or '').splitlines()[0])
    parser.add_argument('--methods', default='ADD',
                        help='Comma-separated subset of DM,AMP,ADD (default ADD). '
                             'Use DM to sanity-check against the existing table.')
    parser.add_argument('--skels', default='MM,LL',
                        help='Comma-separated subset of MM,LL.')
    parser.add_argument('--motions', default=','.join(MOTIONS),
                        help=f'Comma-separated subset of {",".join(MOTIONS)}.')
    parser.add_argument('--max-duration', type=float, default=MAX_DURATION,
                        help=f'Trim trajectories to N seconds (default {MAX_DURATION}).')
    parser.add_argument('--out', type=Path,
                        default=PROJECT_ROOT / 'validation' / 'web_results'
                                / 'unity_add_metrics.json')
    args = parser.parse_args()

    methods = [m.strip() for m in args.methods.split(',') if m.strip()]
    skels = [s.strip() for s in args.skels.split(',') if s.strip()]
    motions = [m.strip() for m in args.motions.split(',') if m.strip()]

    results: dict = {}
    for method in methods:
        for skel in skels:
            cat = f"{method}-{skel}"
            exps = dict(zip(MOTIONS, EXPERIMENTS.get(cat, [None] * len(MOTIONS))))
            for motion in motions:
                key = f"{method.lower()}_{skel.lower()}_{motion.lower()}"
                exp_id = exps.get(motion)
                if not exp_id:
                    print(f"  {key:24s}  SKIP (no exp in config)")
                    continue
                unity_csv, ref_csv = find_csv_pair(exp_id)
                if not unity_csv or not ref_csv:
                    print(f"  {key:24s}  SKIP (CSV missing in {exp_id})")
                    continue
                try:
                    m = compute_pair(unity_csv, ref_csv, args.max_duration)
                except Exception as e:
                    print(f"  {key:24s}  FAIL ({type(e).__name__}: {e})")
                    continue
                results[key] = {
                    'experiment_id': exp_id,
                    'method': method, 'skel': skel, 'motion': motion,
                    'unity_csv': str(unity_csv.relative_to(PROJECT_ROOT)),
                    'ref_csv': str(ref_csv.relative_to(PROJECT_ROOT)),
                    **m,
                }
                print(f"  {key:24s}  EE {m['ee_dist_err_mm']:6.2f}mm   "
                      f"ANG {m['joint_angle_err_deg']:6.2f}°   "
                      f"({m['num_frames']} frames, {m['duration_seconds']:.2f}s)")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'generated_at': time.strftime('%Y-%m-%dT%H:%M:%S'),
        'max_duration_seconds': args.max_duration,
        'methods': methods,
        'skels': skels,
        'motions': motions,
        'results': results,
    }
    with open(args.out, 'w') as f:
        json.dump(payload, f, indent=2)
    print(f"\nWrote {args.out}")


if __name__ == '__main__':
    main()
