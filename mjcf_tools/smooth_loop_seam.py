#!/usr/bin/env python3
"""Smooth loop boundary discontinuities in reference motion CSVs.

The AMP discriminator sees state transitions (s, s') at the loop boundary.
If the last frame and first frame have a large velocity/position jump, the
discriminator learns to accept unnatural jerks as "expert" behavior.

This tool blends the last N and first N frames with cosine interpolation
to create a smooth loop, then saves a new CSV with _smooth suffix.

Usage:
  uv run mjcf_tools/smooth_loop_seam.py <motion.csv>
  uv run mjcf_tools/smooth_loop_seam.py <motion.csv> --blend-frames 8
  uv run mjcf_tools/smooth_loop_seam.py --all-mm   # Smooth all 8 MM motions
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def compute_loop_metrics(df: pd.DataFrame, nq: int = None) -> dict:
    """Compute loop boundary quality metrics.

    Returns dict with position/velocity jump ratios (loop jump / mean per-frame change).
    """
    pos_cols = [c for c in df.columns if c.startswith('pos_')]
    # Exclude root xy (forward motion) from loop metrics
    joint_cols = [c for c in pos_cols if c not in ('pos_freejoint_x', 'pos_freejoint_y')]
    joint_only = [c for c in pos_cols if not c.startswith('pos_freejoint')]

    qpos = df[joint_cols].values

    # Per-frame position deltas
    diffs = np.diff(qpos, axis=0)
    mean_frame_diff = np.mean(np.abs(diffs))

    # Loop boundary jump (last frame -> first frame)
    loop_diff = np.abs(qpos[0] - qpos[-1])
    loop_jump = np.mean(loop_diff)
    pos_ratio = loop_jump / max(mean_frame_diff, 1e-10)

    # Velocity: acceleration discontinuity at loop boundary
    if len(diffs) > 1:
        accels = np.diff(diffs, axis=0)
        mean_accel = np.mean(np.abs(accels))
        loop_accel = np.abs(diffs[0] - diffs[-1])
        vel_ratio = np.mean(loop_accel) / max(mean_accel, 1e-10)
    else:
        vel_ratio = 0.0

    # Find worst joint (excluding root)
    joint_data = df[joint_only].values
    joint_loop_jumps = np.abs(joint_data[0] - joint_data[-1])
    joint_mean_diffs = np.mean(np.abs(np.diff(joint_data, axis=0)), axis=0)
    joint_ratios = joint_loop_jumps / np.maximum(joint_mean_diffs, 1e-10)
    worst_joint_idx = int(np.argmax(joint_ratios))

    return {
        'pos_ratio': pos_ratio,
        'vel_ratio': vel_ratio,
        'worst_joint_idx': worst_joint_idx,
        'worst_joint_name': joint_only[worst_joint_idx] if joint_only else '?',
        'worst_joint_ratio': float(joint_ratios[worst_joint_idx]),
        'mean_frame_diff': mean_frame_diff,
        'loop_jump': loop_jump,
    }


def normalize_quat(q):
    """Normalize quaternion to unit length."""
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    return q / np.maximum(norm, 1e-10)


def slerp(q0, q1, t):
    """Spherical linear interpolation between quaternions.

    Args:
        q0, q1: Quaternions, shape (..., 4).
        t: Interpolation parameter in [0, 1].
    """
    q0 = normalize_quat(q0)
    q1 = normalize_quat(q1)

    # Ensure shortest path
    dot = np.sum(q0 * q1, axis=-1, keepdims=True)
    q1 = np.where(dot < 0, -q1, q1)
    dot = np.abs(dot)

    # For nearly parallel quaternions, use linear interpolation
    linear_mask = dot > 0.9995
    theta = np.arccos(np.clip(dot, -1, 1))
    sin_theta = np.sin(theta)

    s0 = np.sin((1 - t) * theta) / np.maximum(sin_theta, 1e-10)
    s1 = np.sin(t * theta) / np.maximum(sin_theta, 1e-10)

    result = s0 * q0 + s1 * q1
    # Fall back to linear for parallel quaternions
    linear_result = (1 - t) * q0 + t * q1
    result = np.where(linear_mask, linear_result, result)

    return normalize_quat(result)


def smooth_loop(df: pd.DataFrame, blend_frames: int = 5) -> pd.DataFrame:
    """Smooth the loop boundary by blending end frames toward start frames.

    Uses cosine interpolation to blend the last `blend_frames` frames so they
    transition smoothly into the first frame. Root xy is NOT blended (forward motion).

    Args:
        df: Motion DataFrame with pos_*/vel_* columns.
        blend_frames: Number of frames to blend at each end.

    Returns:
        New DataFrame with smoothed loop boundary.
    """
    result = df.copy()
    T = len(result)

    if blend_frames * 2 >= T:
        print(f"  Warning: blend_frames={blend_frames} too large for {T} frames, using {T//4}")
        blend_frames = T // 4

    # Identify column groups
    pos_cols = [c for c in df.columns if c.startswith('pos_')]
    vel_cols = [c for c in df.columns if c.startswith('vel_')]
    quat_cols = [c for c in pos_cols if c.startswith('pos_freejoint_r')]  # rw, rx, ry, rz
    # Blend all pos columns except root x, y (forward motion)
    blend_pos_cols = [c for c in pos_cols
                      if c not in ('pos_freejoint_x', 'pos_freejoint_y')
                      and c not in quat_cols]
    # Joint velocity columns (non-root)
    joint_vel_cols = [c for c in vel_cols if not c.startswith('vel_freejoint')]
    # Corresponding joint pos columns for velocity recomputation
    joint_pos_cols = [c for c in pos_cols if not c.startswith('pos_freejoint')]

    # Cosine blend weights: 0 at original -> 1 at target (smooth ramp)
    weights = np.array([
        0.5 * (1 - np.cos(np.pi * (i + 1) / (blend_frames + 1)))
        for i in range(blend_frames)
    ])

    first_row = df.iloc[0]
    for i in range(blend_frames):
        frame_idx = T - blend_frames + i
        w = weights[i]

        # Linear blend for joint angles and root z
        for col in blend_pos_cols:
            orig = result.iloc[frame_idx][col]
            target = first_row[col]
            result.iloc[frame_idx, result.columns.get_loc(col)] = (1 - w) * orig + w * target

        # SLERP for root quaternion
        if quat_cols:
            q_orig = result.iloc[frame_idx][quat_cols].values.astype(float)
            q_target = first_row[quat_cols].values.astype(float)
            q_blended = slerp(q_orig, q_target, w)
            for j, col in enumerate(quat_cols):
                result.iloc[frame_idx, result.columns.get_loc(col)] = q_blended[j]

    # Recompute joint velocities in the blended region using finite differences
    dt = 1.0 / 125.0  # Source framerate
    for i in range(max(0, T - blend_frames - 1), T):
        next_idx = (i + 1) % T
        for pos_col, vel_col in zip(joint_pos_cols, joint_vel_cols):
            p_next = result.iloc[next_idx][pos_col]
            p_curr = result.iloc[i][pos_col]
            result.iloc[i, result.columns.get_loc(vel_col)] = (p_next - p_curr) / dt

    return result


def process_motion(csv_path: Path, blend_frames: int = 5, nq: int = None, nv: int = None):
    """Smooth a single motion CSV and save with _smooth suffix."""
    print(f"\nProcessing: {csv_path.name}")

    df = pd.read_csv(csv_path)

    # Auto-detect nq/nv from column names (pos_* and vel_* prefixes from fbx2mj_mink)
    if nq is None or nv is None:
        pos_cols = [c for c in df.columns if c.startswith('pos_')]
        vel_cols = [c for c in df.columns if c.startswith('vel_')]
        if pos_cols and vel_cols:
            nq = len(pos_cols)
            nv = len(vel_cols)
        else:
            raise ValueError(f"Cannot auto-detect nq/nv from columns: {list(df.columns[:10])}")

    # Identify the data columns (pos + vel), skipping metadata (frame, time, phase)
    pos_cols = [c for c in df.columns if c.startswith('pos_')]
    vel_cols = [c for c in df.columns if c.startswith('vel_')]
    meta_cols = [c for c in df.columns if not c.startswith('pos_') and not c.startswith('vel_')]

    print(f"  Frames: {len(df)}, nq={nq}, nv={nv}, meta={meta_cols}, blend_frames={blend_frames}")

    # Before metrics
    before = compute_loop_metrics(df, nq)
    print(f"  BEFORE: pos_ratio={before['pos_ratio']:.2f}×  vel_ratio={before['vel_ratio']:.2f}×  "
          f"worst={before['worst_joint_name']} ({before['worst_joint_ratio']:.1f}×)")

    # Smooth
    smoothed = smooth_loop(df, blend_frames)

    # After metrics
    after = compute_loop_metrics(smoothed, nq)
    print(f"  AFTER:  pos_ratio={after['pos_ratio']:.2f}×  vel_ratio={after['vel_ratio']:.2f}×  "
          f"worst={after['worst_joint_name']} ({after['worst_joint_ratio']:.1f}×)")

    # Save
    out_path = csv_path.with_name(csv_path.stem + '_smooth.csv')
    smoothed.to_csv(out_path, index=False)
    print(f"  Saved: {out_path.name}")

    return before, after


def main():
    parser = argparse.ArgumentParser(description='Smooth loop boundary in reference motion CSV')
    parser.add_argument('csv_path', nargs='?', help='Path to motion CSV file')
    parser.add_argument('--blend-frames', type=int, default=5,
                        help='Number of frames to blend at loop boundary (default: 5)')
    parser.add_argument('--all-mm', action='store_true',
                        help='Process all 8 MM walk cycle motions')
    parser.add_argument('--all-ll', action='store_true',
                        help='Process all 8 LL walk cycle motions')
    args = parser.parse_args()

    if args.all_mm:
        mm_dir = Path('data/MM')
        csvs = sorted(mm_dir.glob('2025*_WalkCycle*_MM_mink.csv'))
        # Skip duplicates (20251023 variants)
        csvs = [c for c in csvs if '20251023' not in c.name]
        print(f"Processing {len(csvs)} MM motions with blend_frames={args.blend_frames}")
        for csv_path in csvs:
            process_motion(csv_path, args.blend_frames)
    elif args.all_ll:
        ll_dir = Path('data/LL')
        csvs = sorted(ll_dir.glob('2025*_WalkCycle*_LL_mink.csv'))
        print(f"Processing {len(csvs)} LL motions with blend_frames={args.blend_frames}")
        for csv_path in csvs:
            process_motion(csv_path, args.blend_frames)
    elif args.csv_path:
        process_motion(Path(args.csv_path), args.blend_frames)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
