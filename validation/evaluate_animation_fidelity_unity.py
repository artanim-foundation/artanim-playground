#!/usr/bin/env python3
"""Evaluate animation fidelity from Unity CSV exports.

Computes motion synthesis metrics (NPSS, rotation/position distance, smoothness),
cross-correlation similarity, and per-joint angular analysis with plots.

CSV format: world-space bone positions + quaternions per frame.
Columns: _pos_{Joint}_x/y/z, _rot_{Joint}_x/y/z/w
Metadata columns (auto-dropped): counter_, time, phase
Prefixes (auto-stripped): REF_, PHY_

Usage:
  uv run validation/evaluate_animation_fidelity_unity.py \\
    --ref_file <reference.csv> --result_file <controller.csv>

  uv run validation/evaluate_animation_fidelity_unity.py \\
    --ref_file <ref.csv> --result_file <res.csv> --output_dir results/
"""

from __future__ import annotations

import argparse
import os
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Quaternion helpers — pure numpy, (w, x, y, z) convention
# Replaces mujoco.mjx._src.math and brax.math dependencies
# ---------------------------------------------------------------------------

def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product of two quaternions (w,x,y,z)."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ])


def _quat_inv(q: np.ndarray) -> np.ndarray:
    """Quaternion conjugate (inverse for unit quaternions), (w,x,y,z)."""
    return np.array([q[0], -q[1], -q[2], -q[3]])


def _quat_to_axis_angle(q: np.ndarray) -> tuple[np.ndarray, float]:
    """Convert quaternion (w,x,y,z) to (axis, angle)."""
    w = float(np.clip(q[0], -1.0, 1.0))
    angle = 2.0 * np.arccos(abs(w))
    s = np.sqrt(max(0.0, 1.0 - w * w))
    if s < 1e-8:
        axis = np.array([1.0, 0.0, 0.0])
    else:
        axis = np.asarray(q[1:4], dtype=np.float64) / s
    return axis, float(angle)


def _quat_to_euler_xyz(q: np.ndarray) -> np.ndarray:
    """Convert quaternion (w,x,y,z) to intrinsic Euler XYZ angles."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    sinp = np.clip(2.0 * (w * y - z * x), -1.0, 1.0)
    pitch = np.arcsin(sinp)
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return np.array([roll, pitch, yaw])


# ---------------------------------------------------------------------------
# Joint names (MM mink skeleton, 22 joints)
# ---------------------------------------------------------------------------

JOINT_NAMES = [
    '_Hips', '_LeftUpperLeg', '_LeftLowerLeg', '_LeftFoot', '_LeftToes',
    '_RightUpperLeg', '_RightLowerLeg', '_RightFoot', '_RightToes',
    '_Spine', '_Chest', '_UpperChest',
    '_LeftShoulder', '_LeftUpperArm', '_LeftLowerArm', '_LeftHand',
    '_Neck', '_Head',
    '_RightShoulder', '_RightUpperArm', '_RightLowerArm', '_RightHand',
]


# Kinematic tree edges (parent_idx -> child_idx) over JOINT_NAMES.
# 21 edges for the 22-joint humanoid: 4 spine, 4 left leg, 4 right leg,
# 4 left arm, 4 right arm, plus 1 neck-head. The leg/arm chains include
# the Hips→Upperleg and UpperChest→Shoulder roots.
KIN_TREE_EDGES = (
    # spine chain
    (0, 9),    # Hips → Spine
    (9, 10),   # Spine → Chest
    (10, 11),  # Chest → UpperChest
    (11, 16),  # UpperChest → Neck
    (16, 17),  # Neck → Head
    # left leg
    (0, 1),    # Hips → LeftUpperLeg
    (1, 2),    # LeftUpperLeg → LeftLowerLeg
    (2, 3),    # LeftLowerLeg → LeftFoot
    (3, 4),    # LeftFoot → LeftToes
    # right leg
    (0, 5),    # Hips → RightUpperLeg
    (5, 6),    # RightUpperLeg → RightLowerLeg
    (6, 7),    # RightLowerLeg → RightFoot
    (7, 8),    # RightFoot → RightToes
    # left arm
    (11, 12),  # UpperChest → LeftShoulder
    (12, 13),  # LeftShoulder → LeftUpperArm
    (13, 14),  # LeftUpperArm → LeftLowerArm
    (14, 15),  # LeftLowerArm → LeftHand
    # right arm
    (11, 18),  # UpperChest → RightShoulder
    (18, 19),  # RightShoulder → RightUpperArm
    (19, 20),  # RightUpperArm → RightLowerArm
    (20, 21),  # RightLowerArm → RightHand
)
assert len(KIN_TREE_EDGES) == 21


def get_joint_names() -> list[str]:
    return JOINT_NAMES.copy()


# ---------------------------------------------------------------------------
# CSV loading
# ---------------------------------------------------------------------------

def _strip_prefix(df: pd.DataFrame) -> pd.DataFrame:
    """Strip REF_ or PHY_ prefix and normalize to leading-underscore format.

    Artichar CSVs use `_pos_Hips_x` (leading underscore).
    Modular Agents Unity exports use `PHY_pos_Hips_x` which becomes
    `pos_Hips_x` after prefix strip. We prepend `_` so both formats produce
    the `_pos_Hips_x` convention expected by downstream functions.
    """
    first_col = df.columns[0]
    for prefix in ('REF_', 'PHY_'):
        if first_col.startswith(prefix):
            df.columns = [
                c[len(prefix):] if c.startswith(prefix) else c
                for c in df.columns
            ]
            break
    # Normalize: ensure data columns start with '_' (e.g. pos_Hips_x → _pos_Hips_x)
    if not df.columns[0].startswith('_'):
        df.columns = ['_' + c for c in df.columns]
    return df


def _drop_metadata(df: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Drop metadata columns, return (cleaned_df, timestep)."""
    timestep = float(df['time'].values[1] - df['time'].values[0])
    assert timestep > 0, f'timestep {timestep} not positive'
    to_drop = [c for c in ['counter_', 'time', 'phase'] if c in df.columns]
    return df.drop(columns=to_drop), timestep


def load_datafile(ref_file: str) -> dict:
    """Load a single Unity CSV. Returns dict with df, timestep, joint_names, nb_joints."""
    assert os.path.exists(ref_file), f'{ref_file} does not exist'
    print(f'Loading {ref_file}...')
    df = pd.read_csv(ref_file)
    df, timestep = _drop_metadata(df)
    df = _strip_prefix(df)
    return {
        'df': df,
        'timestep': timestep,
        'joint_names': get_joint_names(),
        'nb_joints': len(df.columns) // 7,
    }


def load_data(ref_file: str, result_file: str) -> dict:
    """Load reference + result CSV pair with automatic time alignment.

    When result (PHY) is longer than ref and ref starts at a later absolute time,
    the result is sliced to the matching time window before comparison.
    """
    assert os.path.exists(ref_file), f'{ref_file} does not exist'
    assert os.path.exists(result_file), f'{result_file} does not exist'

    ref_raw = pd.read_csv(ref_file)
    result_raw = pd.read_csv(result_file)

    # Detect time offset: if ref starts later than result, align by slicing result
    ref_t0 = ref_raw['time'].iloc[0]
    res_t0 = result_raw['time'].iloc[0]
    res_dt = result_raw['time'].iloc[1] - result_raw['time'].iloc[0]
    if ref_t0 > res_t0 + res_dt:
        offset = int(round((ref_t0 - res_t0) / res_dt))
        n_ref = len(ref_raw)
        if offset + n_ref <= len(result_raw):
            print(f"Aligning result to ref: skipping first {offset} result frames "
                  f"(ref starts at t={ref_t0:.3f}, result at t={res_t0:.3f})")
            result_raw = result_raw.iloc[offset:offset + n_ref].reset_index(drop=True)
    elif res_t0 > ref_t0 + res_dt:
        offset = int(round((res_t0 - ref_t0) / res_dt))
        n_res = len(result_raw)
        if offset + n_res <= len(ref_raw):
            print(f"Aligning ref to result: skipping first {offset} ref frames "
                  f"(result starts at t={res_t0:.3f}, ref at t={ref_t0:.3f})")
            ref_raw = ref_raw.iloc[offset:offset + n_res].reset_index(drop=True)

    ref_df, timestep = _drop_metadata(ref_raw)
    result_df, _ = _drop_metadata(result_raw)

    if len(ref_df) != len(result_df):
        n = min(len(ref_df), len(result_df))
        print(f"WARNING: ref {len(ref_df)} != result {len(result_df)} frames. "
              f"Clipping to {n}.")
        ref_df = ref_df[:n]
        result_df = result_df[:n]

    ref_df = _strip_prefix(ref_df)
    result_df = _strip_prefix(result_df)

    return {
        'ref_qpos_df': ref_df,
        'ref_col_names': ref_df.columns,
        'result_qpos_df': result_df,
        'result_col_names': result_df.columns,
        'timestep': timestep,
        'joint_names': get_joint_names(),
        'nb_joints': len(ref_df.columns) // 7,
    }


# ---------------------------------------------------------------------------
# Euler angle conversion
# ---------------------------------------------------------------------------

def joint_euler_df(df: pd.DataFrame, joint_name: str) -> pd.DataFrame:
    """Convert joint quaternions to Euler XYZ for one joint.

    Expects 7 columns per joint: _pos_{joint}_x/y/z, _rot_{joint}_x/y/z/w.
    Unity (x,y,z,w) reordered to (w,x,y,z) for conversion.
    """
    joint_cols = [c for c in df.columns if joint_name in c]
    assert len(joint_cols) == 7, f'{joint_name}: {len(joint_cols)} cols, need 7'

    rot_cols = [c for c in joint_cols if c.startswith(f'_rot{joint_name}')]
    assert len(rot_cols) == 4

    qx = [c for c in rot_cols if c.endswith('_x')][0]
    qy = [c for c in rot_cols if c.endswith('_y')][0]
    qz = [c for c in rot_cols if c.endswith('_z')][0]
    qw = [c for c in rot_cols if c.endswith('_w')][0]

    quats = np.column_stack([
        df[qw].values, df[qx].values, df[qy].values, df[qz].values,
    ])
    euler = np.array([_quat_to_euler_xyz(q) for q in quats])

    return pd.DataFrame({
        f'{joint_name}_x': euler[:, 0],
        f'{joint_name}_y': euler[:, 1],
        f'{joint_name}_z': euler[:, 2],
    })


def getEulerallJoints(df: pd.DataFrame) -> pd.DataFrame:
    """Convert all joints to Euler angles. Returns DataFrame with 3 cols per joint."""
    return pd.concat([joint_euler_df(df, name) for name in JOINT_NAMES], axis=1)


# ---------------------------------------------------------------------------
# Angular analysis
# ---------------------------------------------------------------------------

def diff_in_time(values: np.ndarray, timestep: float) -> np.ndarray:
    """Finite difference, preserving array length (first element = 0)."""
    result = np.zeros_like(values)
    result[1:] = (values[1:] - values[:-1]) / timestep
    return result


def joint_angle_vel(
    df: pd.DataFrame, timestep: float, joint_name: str,
) -> np.ndarray:
    """Angular velocity (scalar) via relative quaternion between consecutive frames.
    Returns array of length N (first element = 0).
    """
    joint_cols = [c for c in df.columns if joint_name in c]
    assert len(joint_cols) == 7

    rot_cols = [c for c in joint_cols if c.startswith(f'_rot{joint_name}')]
    assert len(rot_cols) == 4

    qx = [c for c in rot_cols if c.endswith('_x')][0]
    qy = [c for c in rot_cols if c.endswith('_y')][0]
    qz = [c for c in rot_cols if c.endswith('_z')][0]
    qw = [c for c in rot_cols if c.endswith('_w')][0]

    q_all = df[[qw, qx, qy, qz]].values
    n = len(q_all)
    angle = np.zeros(n)

    for i in range(n - 1):
        q_rel = _quat_mul(_quat_inv(q_all[i + 1]), q_all[i])
        _, angle[i + 1] = _quat_to_axis_angle(q_rel)

    return angle / timestep


def joint_angle_dif(
    df1: pd.DataFrame, df2: pd.DataFrame, joint_name: str,
) -> np.ndarray:
    """Angular difference between two datasets for a joint. Returns (N, 1)."""
    joint_cols = [c for c in df1.columns if joint_name in c]
    assert len(joint_cols) == 7

    rot_cols = [c for c in joint_cols if c.startswith(f'_rot{joint_name}')]
    assert len(rot_cols) == 4

    qx = [c for c in rot_cols if c.endswith('_x')][0]
    qy = [c for c in rot_cols if c.endswith('_y')][0]
    qz = [c for c in rot_cols if c.endswith('_z')][0]
    qw = [c for c in rot_cols if c.endswith('_w')][0]

    q1 = df1[[qw, qx, qy, qz]].values
    q2 = df2[[qw, qx, qy, qz]].values
    n = len(q1)
    angle = np.zeros((n, 1))

    for i in range(n):
        q_rel = _quat_mul(_quat_inv(q2[i]), q1[i])
        _, angle[i, 0] = _quat_to_axis_angle(q_rel)

    return angle


def measure_angular_differences(
    df1: pd.DataFrame, df2: pd.DataFrame, timestep: float, joint_name: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-joint comparison: pose difference, velocity difference, acceleration difference."""
    pose_dif = joint_angle_dif(df1, df2, joint_name)
    vel1 = joint_angle_vel(df1, timestep, joint_name)
    vel2 = joint_angle_vel(df2, timestep, joint_name)
    vel_dif = vel2 - vel1
    jitter = diff_in_time(vel2, timestep) - diff_in_time(vel1, timestep)
    return pose_dif, vel_dif, jitter


# ---------------------------------------------------------------------------
# End-effector distances
# ---------------------------------------------------------------------------

def gpos_rel2root(df: pd.DataFrame) -> pd.DataFrame:
    """End-effector + head positions relative to root (Hips)."""
    root_cols = ['_pos_Hips_x', '_pos_Hips_y', '_pos_Hips_z']
    ee_names = ['Head', 'RightHand', 'LeftHand', 'LeftFoot', 'RightFoot']
    result = pd.DataFrame()
    root = df[root_cols].values
    for name in ee_names:
        cols = [f'_pos_{name}_x', f'_pos_{name}_y', f'_pos_{name}_z']
        rel = df[cols].values - root
        for i, s in enumerate(['_x', '_y', '_z']):
            result[f'_pos_{name}{s}'] = rel[:, i]
    return result


def distance2root(df: pd.DataFrame, column_names=None) -> np.ndarray:
    """Sum of end-effector (hands + feet) distances to root."""
    cols = df.columns if column_names is None else column_names
    root_cols = [c for c in cols if 'pos_Hips' in c]
    total = np.zeros(len(df))
    for label in ['pos_RightHand', 'pos_LeftHand', 'pos_RightFoot', 'pos_LeftFoot']:
        ee_cols = [c for c in cols if label in c]
        rel = df[root_cols].values - df[ee_cols].values
        total += np.linalg.norm(rel, axis=1)
    return total


# EE labels in fixed order for AFI (4 end-effectors)
_AFI_EE_LABELS = ['LeftHand', 'RightHand', 'LeftFoot', 'RightFoot']
_ROOT_COLS = ['_pos_Hips_x', '_pos_Hips_y', '_pos_Hips_z']


def ee_distances_per_ee(df: pd.DataFrame) -> np.ndarray:
    """Per-EE scalar distance to root. Returns (N, 4) for [LH, RH, LF, RF].

    Signal per frame per EE = ||ee_pos - root_pos||. Subtracting the root
    removes world-space translation drift so AFI_ee compares per-limb
    extension patterns (ref vs result) rather than root tracking.
    """
    root = df[_ROOT_COLS].values  # (N, 3)
    parts = []
    for label in _AFI_EE_LABELS:
        cols = [f'_pos_{label}_x', f'_pos_{label}_y', f'_pos_{label}_z']
        rel = df[cols].values - root
        parts.append(np.linalg.norm(rel, axis=1, keepdims=True))  # (N, 1)
    return np.concatenate(parts, axis=1)  # (N, 4)


def root_linear_speed(df: pd.DataFrame, timestep: float) -> np.ndarray:
    """Speed of the root (Hips) per frame, |d Hips_pos / dt|. Shape (N,).

    Non-negative scalar — phase-offset cycles still score high under cosine.
    """
    pos = df[_ROOT_COLS].values  # (N, 3)
    vel = np.zeros_like(pos)
    vel[1:] = (pos[1:] - pos[:-1]) / timestep
    return np.linalg.norm(vel, axis=1)


def root_linear_accel(df: pd.DataFrame, timestep: float) -> np.ndarray:
    """Magnitude of root linear acceleration per frame. Shape (N,)."""
    speed = root_linear_speed(df, timestep)
    return np.abs(diff_in_time(speed, timestep))


def ee_linear_velocity_rel_root(
    df: pd.DataFrame, timestep: float,
) -> np.ndarray:
    """Per-EE linear-velocity speed relative to root. Shape (N, 4).

    For each EE, signal_t = ||d/dt (ee_pos - root_pos)||. Removing root
    translation isolates limb-local motion — same intent as
    `ee_distances_per_ee` but on the velocity rather than position. All
    components are non-negative magnitudes so cosine ∈ [0, 1].
    """
    root = df[_ROOT_COLS].values  # (N, 3)
    out = np.zeros((len(df), len(_AFI_EE_LABELS)))
    for i, label in enumerate(_AFI_EE_LABELS):
        cols = [f'_pos_{label}_x', f'_pos_{label}_y', f'_pos_{label}_z']
        rel = df[cols].values - root  # (N, 3)
        d = np.zeros_like(rel)
        d[1:] = (rel[1:] - rel[:-1]) / timestep
        out[:, i] = np.linalg.norm(d, axis=1)
    return out


def distance_difference2root(
    dfref: pd.DataFrame, dfres: pd.DataFrame, column_names=None,
) -> np.ndarray:
    """Difference in root-relative EE distances between ref and result."""
    cols = dfref.columns if column_names is None else column_names
    root_cols = [c for c in cols if 'pos_Hips' in c]
    total = np.zeros(len(dfref))
    for label in ['pos_RightHand', 'pos_LeftHand', 'pos_RightFoot', 'pos_LeftFoot']:
        ee_cols = [c for c in cols if label in c]
        rel_ref = dfref[root_cols].values - dfref[ee_cols].values
        rel_res = dfres[root_cols].values - dfres[ee_cols].values
        total += np.linalg.norm(rel_ref - rel_res, axis=1)
    return total


# ---------------------------------------------------------------------------
# Rotation / velocity helpers for similarity metrics
# ---------------------------------------------------------------------------

def rotations_all_joints_except_root(df: pd.DataFrame) -> pd.DataFrame:
    rot_cols = [c for c in df.columns if c.startswith('_rot') and 'Hips' not in c]
    return df[rot_cols]


def velocities_all_joints(df: pd.DataFrame, timestep: float) -> np.ndarray:
    result = np.zeros((len(df), len(JOINT_NAMES)))
    for i, name in enumerate(JOINT_NAMES):
        result[:, i] = joint_angle_vel(df, timestep, name)
    return result


def angular_accel_all_joints(df: pd.DataFrame, timestep: float) -> np.ndarray:
    result = np.zeros((len(df), len(JOINT_NAMES)))
    for i, name in enumerate(JOINT_NAMES):
        result[:, i] = diff_in_time(joint_angle_vel(df, timestep, name), timestep)
    return result


# ---------------------------------------------------------------------------
# Cross-correlation similarity
# ---------------------------------------------------------------------------

def compute_similarity_metrics(
    ref_dfs: list[pd.DataFrame], timestep: float,
) -> np.ndarray:
    """Pearson correlation of flattened trajectory signals.

    First DataFrame = reference. Returns (N, 5) array with columns:
    [pos2root, localRots, celerity, angleAccel, mean].
    Row 0 (ref vs itself) = 1.0.
    """
    ref_pos = gpos_rel2root(ref_dfs[0])
    ref_rots = rotations_all_joints_except_root(ref_dfs[0])
    ref_vel = velocities_all_joints(ref_dfs[0], timestep)
    ref_accel = angular_accel_all_joints(ref_dfs[0], timestep)

    result = np.ones((len(ref_dfs), 5))
    for idx, df in enumerate(ref_dfs[1:], start=1):
        m1 = np.corrcoef(
            ref_pos.values.flatten(), gpos_rel2root(df).values.flatten(),
        )[0, 1]
        m2 = np.corrcoef(
            ref_rots.values.flatten(),
            rotations_all_joints_except_root(df).values.flatten(),
        )[0, 1]
        m3 = np.corrcoef(
            ref_vel.flatten(), velocities_all_joints(df, timestep).flatten(),
        )[0, 1]
        m4 = np.corrcoef(
            ref_accel.flatten(),
            angular_accel_all_joints(df, timestep).flatten(),
        )[0, 1]
        result[idx] = [m1, m2, m3, m4, np.mean([m1, m2, m3, m4])]
    return result


def similarity_metrics(
    ref_dfs: list[pd.DataFrame], timestep: float,
) -> pd.DataFrame:
    """Cross-correlation similarity table (LEGACY — kept for comparison)."""
    arr = compute_similarity_metrics(ref_dfs, timestep)
    return pd.DataFrame(
        arr, columns=['pos2root', 'localRots', 'celerity', 'angleAccel', 'all'],
    )


# ---------------------------------------------------------------------------
# Animation Fidelity Index (AFI) — cosine similarity on the raw non-negative
# angular-speed magnitudes and on the mean-centered per-EE distance.
#
# Signal per frame = concat([|angular_velocity|(22), ee_dist(4)])
# For our 22-body humanoid: 22 + 4 = 26 dimensions per frame.
# vel is a non-negative magnitude and is NOT centered: raw cosine similarity
# on non-negative signals is bounded in [0, 1] by design, so phase-offset
# versions of the same cycle still score high — "opposite phase is still
# correlated motion, just wrong timing". This matches the reference-text
# design intent.
# ee is per-EE scalar ||ee_pos - root_pos|| (4D), mean-centered because the
# raw limb-length DC (skeleton size) dominates and saturates cosine sim to
# ~0.99, losing discrimination.
# Acceleration was dropped from the composite after N=59-experiment
# correlation analysis: acc magnitudes (~10-100 rad/s^2) dominated the 48D
# dot product, driving corr(AFI, AFI_acc) = 1.00. AFI_acc is still computed
# and reported as a side sub-component for reference but no longer part of
# the composite signal.
# cos(a, b) = Σ(a·b) / √(Σa² · Σb²), range [0, 1] for non-negative signals,
# [-1, 1] for centered EE.
# ---------------------------------------------------------------------------

def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity (NCC) of two flattened signals. Range [-1, 1]."""
    a_flat = a.flatten().astype(np.float64)
    b_flat = b.flatten().astype(np.float64)
    dot = np.sum(a_flat * b_flat)
    norm = np.sqrt(np.sum(a_flat ** 2) * np.sum(b_flat ** 2))
    if norm < 1e-12:
        return 1.0  # both zero → identical
    return float(np.clip(dot / norm, -1.0, 1.0))


# ---------------------------------------------------------------------------
# AFI lifeliness components — high-pass-filtered velocity envelope and
# kinematic-tree edge lag-error. Both target the "lifeliness" axes (jitter /
# spring micro-motion and proximal→distal follow-through) that the simple
# magnitude cosines miss. Documented in validation/README.md.
# ---------------------------------------------------------------------------

def _hpf_envelope(x: np.ndarray, timestep: float, cutoff_hz: float = 3.0,
                  order: int = 4) -> np.ndarray:
    """High-pass envelope of a non-negative signal.

    Pipeline: x is taken as-is (already a magnitude in our use), then
    zero-phase Butterworth HPF strips the dominant gait fundamental
    (typ. 0.8-1.5 Hz for walking). The residual is bipolar; we return
    its absolute value so the output stays non-negative and cosine on
    the (T, K) stack is bounded in [0, 1].

    Edge handling: scipy.signal.filtfilt's default 'odd' padding requires
    `padlen < len(x)`. Our shortest evaluation windows are ~300 frames so
    the default padlen = 3*max(len(a), len(b)) is fine, but we cap it
    defensively to len(x) // 4 for robustness on shorter clips.

    Args:
        x:        (T,) or (T, K) — non-negative magnitude per frame.
        timestep: seconds per frame (e.g. 0.032 for 31 Hz).
        cutoff_hz: high-pass cutoff in Hz (default 3.0).
        order:    Butterworth order (default 4).
    Returns:
        Same shape as `x`, |HPF(x)| ≥ 0.
    """
    from scipy.signal import butter, filtfilt
    fs = 1.0 / timestep
    nyq = 0.5 * fs
    fc = min(cutoff_hz / nyq, 0.95)
    b, a = butter(order, fc, btype='high', analog=False)
    if x.ndim == 1:
        padlen = min(3 * max(len(a), len(b)), max(1, len(x) // 4))
        return np.abs(filtfilt(b, a, x, padlen=padlen))
    out = np.empty_like(x, dtype=np.float64)
    padlen = min(3 * max(len(a), len(b)), max(1, x.shape[0] // 4))
    for k in range(x.shape[1]):
        out[:, k] = np.abs(filtfilt(b, a, x[:, k], padlen=padlen))
    return out


def _best_lag_xcorr(a: np.ndarray, b: np.ndarray, max_lag: int) -> int:
    """Signed lag (in frames) where xcorr(a, b) peaks, searched in [-max_lag, +max_lag].

    Sign convention: positive lag means `b` follows `a` by `lag` frames
    (a leads). Returns 0 if either signal is degenerate (zero variance).
    """
    a = a - np.mean(a)
    b = b - np.mean(b)
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0
    n = len(a)
    best_lag, best_val = 0, -np.inf
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            aa, bb = a[: n - lag], b[lag:]
        else:
            aa, bb = a[-lag:], b[: n + lag]
        if len(aa) < 8:
            continue
        s = float(np.dot(aa, bb))
        if s > best_val:
            best_val, best_lag = s, lag
    return best_lag


def chain_lag_error(
    ref_celerity: np.ndarray, res_celerity: np.ndarray, timestep: float,
    max_lag_sec: float = 0.25,
) -> float:
    """Skeleton-edge lag-error exponential — afi_chain_lag.

    For each parent→child edge in KIN_TREE_EDGES, find the integer-frame
    lag that maximises cross-correlation between the parent's and child's
    angular-speed magnitudes. This produces a per-edge SIGNED lag vector
    (length = len(KIN_TREE_EDGES) = 21) for both ref and result. The
    score is the lag-error exponential (same shape ML uses for overlap):

        score = exp(-2 · mean|τ_ref - τ_res| / τ_max)

    Properties:
      * Range [0, 1]; 1.0 ⇔ identical lag pattern frame-for-frame.
      * Direction-aware: a reversed propagation (sign flip on every edge)
        yields τ_diff ≈ 2|τ_ref|, score → near 0.
      * Robust to noise on near-zero lags (small differences → high score).
      * Decoupled from per-channel magnitude: only timing matters.

    Args:
        ref_celerity: (T, 22) per-joint |ω| of the reference.
        res_celerity: (T, 22) per-joint |ω| of the result.
        timestep:     seconds per frame.
        max_lag_sec:  symmetric search half-width in seconds (default 0.25 s,
                      matching motionlife.py).
    Returns:
        Scalar in [0, 1].
    """
    max_lag = max(1, int(round(max_lag_sec / timestep)))
    n_edges = len(KIN_TREE_EDGES)
    tau_ref = np.zeros(n_edges, dtype=np.float64)
    tau_res = np.zeros(n_edges, dtype=np.float64)
    for k, (p, c) in enumerate(KIN_TREE_EDGES):
        tau_ref[k] = _best_lag_xcorr(ref_celerity[:, p], ref_celerity[:, c],
                                     max_lag)
        tau_res[k] = _best_lag_xcorr(res_celerity[:, p], res_celerity[:, c],
                                     max_lag)
    err = float(np.mean(np.abs(tau_ref - tau_res))) / max(1, max_lag)
    return float(np.exp(-2.0 * err))


def build_afi_signal(df: pd.DataFrame, timestep: float) -> np.ndarray:
    """Build the 26D AFI signal: [celerity(22), ee_dist(4)]. Shape (N, 26).

    Components:
    - celerity = |angular_velocity| per body segment (22D, non-negative)
    - ee_dist = per-EE scalar ||ee_pos - root_pos|| (4D, non-negative)

    Both components are non-negative magnitudes, so cosine similarity on the
    full 26D signal is bounded in [0, 1] by construction. Phase-offset
    versions of the same cycle still score high — "opposite phase is still
    correlated motion, just wrong timing" — matching the reference-text design.
    """
    vel = np.abs(velocities_all_joints(df, timestep))        # (N, 22) — celerity
    ee = ee_distances_per_ee(df)                               # (N, 4) — per-EE scalar
    # ee = ee - ee.mean(axis=0, keepdims=True)                 # disabled: keep raw non-negative ee so AFI ∈ [0, 1]
    return np.concatenate([vel, ee], axis=1)                   # (N, 26)


def compute_afi(
    ref_df: pd.DataFrame, result_df: pd.DataFrame, timestep: float,
) -> dict[str, float]:
    """Animation Fidelity Index — 7-component composite (AFI7, 2026-04-28b).

    The signal is the *speed* (non-negative magnitude) on seven independent
    motion channels, scored with cosine similarity (NCC) or — for chain
    lag / overlap — a lag-error exponential. All components are bounded
    in [0, 1], so the geometric mean is also in [0, 1].

    The first three components (root, joints, EE) capture cadence and
    swing amplitude. The remaining four target the "lifeliness" axes —
    high-frequency micro-motion (jitter / spring / damping), the third
    derivative band (jerk), proximal→distal follow-through on the
    kinematic tree, and cross-body overlap timing — that magnitude
    cosines cannot see.

      afi              geomean of the 7 components below — overall AFI ∈ [0, 1]
      afi_vel_root     cos sim of root linear speed |Hips_vel|       (N,)
      afi_vel_joints   cos sim of joints celerity |ω|, 22D            (N, 22)
      afi_ee_vel       cos sim of per-EE relative linear speed
                       |d/dt(ee_pos - root_pos)|, 4D                   (N, 4)
      afi_microvel     cos sim of |HPF₃Hz(|ω|)| envelope — lifeliness
                       on the high-freq band of the joint celerity     (N, 22)
      afi_chain_lag    exp(-2·mean|τ_ref - τ_res|/τ_max) over 21 parent→
                       child edges of the kinematic tree —
                       proximal→distal follow-through
      afi_jitter       cos sim of |HPF₃Hz(|ω̇̇|)| envelope on per-joint
                       angular jerk — same family as microvel but on the
                       third derivative (analog of MotionLife anti_jitter,
                       3 Hz cutoff matching microvel rather than ML's 10 Hz)
      afi_overlap      exp(-2·mean|L_ref - L_res|/τ_max) over the 7×7
                       BODY_PARTS_REL pairwise lag matrix — cross-body
                       overlap/follow-through timing (port of MotionLife
                       overlap_followthrough)

    Legacy fields (kept for back-compat / cross-checks; *not* part of `afi`):
      afi_old             overall NCC of the legacy 26D [|ω|(22), ee_dist(4)]
      afi_old_vel_joints  legacy joints-celerity NCC (alias of afi_vel_joints)
      afi_old_ee          NCC of per-EE root-relative distance (4D, raw)
      afi_old_ee_centered NCC of per-EE root-relative distance (4D, mean-centered)
      afi_old_acc_root    NCC of root linear acceleration magnitude (1D)
      afi_old_acc_joints  NCC of per-joint angular-accel magnitude (22D)
      afi_old_with_acc    NCC of legacy 48D [|ω|(22), |ω̇|(22), ee_dist(4)]
      afi_v3              the previous 3-mean AFI (root + joints + ee_vel),
                          retained for tracking the AFI3 → AFI5 transition.
    """
    n_joints = len(JOINT_NAMES)  # 22

    # --- AFI5 components ---------------------------------------------------
    ref_root_speed = root_linear_speed(ref_df, timestep)        # (N,)
    res_root_speed = root_linear_speed(result_df, timestep)
    afi_vel_root = abs(_cosine_similarity(ref_root_speed, res_root_speed))

    ref_joint_celer = np.abs(velocities_all_joints(ref_df, timestep))  # (N, 22)
    res_joint_celer = np.abs(velocities_all_joints(result_df, timestep))
    afi_vel_joints = _cosine_similarity(ref_joint_celer, res_joint_celer)

    ref_ee_vel = ee_linear_velocity_rel_root(ref_df, timestep)  # (N, 4)
    res_ee_vel = ee_linear_velocity_rel_root(result_df, timestep)
    afi_ee_vel = _cosine_similarity(ref_ee_vel, res_ee_vel)

    # afi_microvel: HPF envelope of joint celerity, 3 Hz cutoff. Strips the
    # gait fundamental (~0.8-1.5 Hz) and keeps the spring/tremor band; the
    # cosine on non-negative envelopes stays in [0, 1].
    ref_microvel = _hpf_envelope(ref_joint_celer, timestep, cutoff_hz=3.0)
    res_microvel = _hpf_envelope(res_joint_celer, timestep, cutoff_hz=3.0)
    afi_microvel = _cosine_similarity(ref_microvel, res_microvel)

    # afi_chain_lag: proximal→distal follow-through on the kinematic tree.
    afi_chain_lag = chain_lag_error(
        ref_joint_celer, res_joint_celer, timestep, max_lag_sec=0.25)

    # afi_jitter: HPF envelope of joint angular jerk magnitude (third time
    # derivative of joint angle), 3 Hz cutoff. Operates one derivative
    # higher than afi_microvel — picks up shake / chatter / control noise
    # that lives in the jerk band but is masked by velocity cancellations.
    # We approximate angular jerk by finite-differencing |ω̇| once more;
    # the cosine on non-negative envelopes stays in [0, 1].
    ref_joint_acc = np.abs(angular_accel_all_joints(ref_df, timestep))   # (N, 22)
    res_joint_acc = np.abs(angular_accel_all_joints(result_df, timestep))
    ref_jerk_mag = np.abs(np.diff(ref_joint_acc, axis=0,
                                  prepend=ref_joint_acc[:1])) / timestep
    res_jerk_mag = np.abs(np.diff(res_joint_acc, axis=0,
                                  prepend=res_joint_acc[:1])) / timestep
    ref_jitter = _hpf_envelope(ref_jerk_mag, timestep, cutoff_hz=3.0)
    res_jitter = _hpf_envelope(res_jerk_mag, timestep, cutoff_hz=3.0)
    afi_jitter = _cosine_similarity(ref_jitter, res_jitter)

    # afi_overlap: cross-body overlap/follow-through — port of MotionLife
    # `overlap_followthrough`. 7 BODY_PARTS_REL parts (pelvis/chest/head/
    # lhand/rhand/lfoot/rfoot); pairwise lag matrix (7×7) of inter-part
    # cross-correlation lags; lag-error exponential against the reference
    # matrix. exp(-2 · mean|L_ref - L_res| / τ_max) ∈ [0, 1].
    from validation.motionlife import (
        landmarks_from_bundle as _ml_landmarks,
        _overlap_score as _ml_overlap_score,
    )
    _r_bundle = _pos_quat_bundle(ref_df)
    _s_bundle = _pos_quat_bundle(result_df)
    _X_ref = _ml_landmarks(_r_bundle)
    _X_res = _ml_landmarks(_s_bundle)
    _fps = 1.0 / timestep
    _max_lag_frames = max(1, int(round(0.25 * _fps)))
    afi_overlap = float(_ml_overlap_score(
        _X_ref, _X_res, _fps, _max_lag_frames))

    afi_v3 = float(np.mean([afi_vel_root, afi_vel_joints, afi_ee_vel]))
    afi_arith = float(np.mean([
        afi_vel_root, afi_vel_joints, afi_ee_vel,
        afi_microvel, afi_chain_lag,
        afi_jitter, afi_overlap,
    ]))
    # Pre-2026-04-28b 5-mean geomean (microvel + chain_lag only, no jitter/
    # overlap) — kept as `afi5` for migration tracking.
    _eps = 1e-3
    _comps5 = np.clip(np.array([
        afi_vel_root, afi_vel_joints, afi_ee_vel,
        afi_microvel, afi_chain_lag,
    ], dtype=float), _eps, 1.0)
    afi5 = float(np.exp(np.mean(np.log(_comps5))))
    # Geometric mean — penalises any one component dropping. Each component
    # ∈ [0, 1] so the product ∈ [0, 1] and the 1/7 root preserves that range.
    # Clip to a small floor so a single ~0 component cannot zero AFI entirely
    # (numerically: log(0) → -inf would propagate).
    _comps7 = np.clip(np.array([
        afi_vel_root, afi_vel_joints, afi_ee_vel,
        afi_microvel, afi_chain_lag,
        afi_jitter, afi_overlap,
    ], dtype=float), _eps, 1.0)
    afi = float(np.exp(np.mean(np.log(_comps7))))

    # --- legacy AFI (26D / 48D, ee-distance based) -------------------------
    ref_signal = build_afi_signal(ref_df, timestep)             # (N, 26)
    res_signal = build_afi_signal(result_df, timestep)
    afi_old = _cosine_similarity(ref_signal, res_signal)

    afi_old_ee = _cosine_similarity(
        ref_signal[:, n_joints:], res_signal[:, n_joints:])
    ref_ee_c = (ref_signal[:, n_joints:]
                - np.mean(ref_signal[:, n_joints:], axis=0, keepdims=True))
    res_ee_c = (res_signal[:, n_joints:]
                - np.mean(res_signal[:, n_joints:], axis=0, keepdims=True))
    afi_old_ee_centered = _cosine_similarity(ref_ee_c, res_ee_c)

    ref_acc = np.abs(angular_accel_all_joints(ref_df, timestep))  # (N, 22)
    res_acc = np.abs(angular_accel_all_joints(result_df, timestep))
    afi_old_acc_joints = _cosine_similarity(ref_acc, res_acc)
    afi_old_acc_root = abs(_cosine_similarity(
        root_linear_accel(ref_df, timestep),
        root_linear_accel(result_df, timestep)))

    # 48D composite [|ω|(22), |ω̇|(22), ee_dist(4)] — legacy with acc blended.
    ref_full = np.concatenate(
        [ref_signal[:, :n_joints], ref_acc, ref_signal[:, n_joints:]], axis=1)
    res_full = np.concatenate(
        [res_signal[:, :n_joints], res_acc, res_signal[:, n_joints:]], axis=1)
    afi_old_with_acc = _cosine_similarity(ref_full, res_full)

    return {
        'afi': afi,
        'afi_arith': afi_arith,  # arithmetic-mean AFI7 (companion to geomean)
        'afi5': afi5,  # 5-mean geomean (pre-2026-04-28b, no jitter/overlap)
        'afi_vel_root': afi_vel_root,
        'afi_vel_joints': afi_vel_joints,
        'afi_ee_vel': afi_ee_vel,
        'afi_microvel': afi_microvel,
        'afi_chain_lag': afi_chain_lag,
        'afi_jitter': afi_jitter,
        'afi_overlap': afi_overlap,
        'afi_v3': afi_v3,  # the previous 3-mean AFI, kept for migration tracking
        # legacy metrics (afi_old_*):
        'afi_old': afi_old,
        'afi_old_vel_joints': afi_vel_joints,
        'afi_old_ee': afi_old_ee,
        'afi_old_ee_centered': afi_old_ee_centered,
        'afi_old_acc_root': afi_old_acc_root,
        'afi_old_acc_joints': afi_old_acc_joints,
        'afi_old_with_acc': afi_old_with_acc,
        # Back-compat aliases for older callers that used the pre-rename
        # short names. Map sub-components to their direct successors:
        #   afi_vel       → afi_vel_joints     (new joint celerity)
        #   afi_acc       → afi_old_acc_joints (no `acc` term in new AFI)
        #   afi_ee        → afi_old_ee         (legacy ee-distance NCC)
        #   afi_with_acc  → afi_old_with_acc   (legacy 48D composite)
        'afi_vel': afi_vel_joints,
        'afi_acc': afi_old_acc_joints,
        'afi_ee': afi_old_ee,
        'afi_with_acc': afi_old_with_acc,
    }


# ---------------------------------------------------------------------------
# MotionLife — phase-tolerant fidelity score (validation/motionlife.py)
# ---------------------------------------------------------------------------

def _pos_quat_bundle(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Build {pos_world, quat} from a Unity-format dataframe (`_pos_*`/`_rot_*`).

    Joint order follows JOINT_NAMES (22 bones). Quaternions packed as (w,x,y,z).
    Missing rotation columns leave the joint at identity (quat=[1,0,0,0]).
    """
    n = len(df)
    j_count = len(JOINT_NAMES)
    pos = np.zeros((n, j_count, 3), dtype=np.float32)
    quat = np.zeros((n, j_count, 4), dtype=np.float32)
    quat[..., 0] = 1.0  # identity default
    for j, name in enumerate(JOINT_NAMES):
        for k, c in enumerate('xyz'):
            col = f'_pos{name}_{c}'
            if col in df.columns:
                pos[:, j, k] = df[col].values
        wxyz = {'w': 0, 'x': 1, 'y': 2, 'z': 3}
        any_rot = False
        for c in 'xyzw':
            col = f'_rot{name}_{c}'
            if col in df.columns:
                quat[:, j, wxyz[c]] = df[col].values
                any_rot = True
        if any_rot:
            qn = np.linalg.norm(quat[:, j, :], axis=-1, keepdims=True).clip(1e-12)
            quat[:, j, :] = quat[:, j, :] / qn
    return {'pos_world': pos, 'quat': quat}


def compute_motionlife(
    ref_df: pd.DataFrame, result_df: pd.DataFrame, timestep: float,
    *, max_lag_seconds: float = 0.25,
) -> dict[str, float]:
    """MotionLifeScore v2 — phase-tolerant fidelity over 8 sub-scores.

    Returns the overall weighted score, each sub-score, and a kernel-cosine
    variant. Best phase lag (in seconds) is also returned for diagnostics.

    Sub-scores: pattern, rhythm, contact, foot_slip, end_effector_position,
    end_effector_orientation, overlap_followthrough, anti_jitter ∈ [0, 1].
    Overall = expressive-weighted mean (see motionlife.WEIGHTS_EXPRESSIVE).
    """
    from validation.motionlife import (
        motionlife_v2_score, motionlife_kernel_score, WEIGHTS_EXPRESSIVE,
    )
    r_bundle = _pos_quat_bundle(ref_df)
    s_bundle = _pos_quat_bundle(result_df)
    v2 = motionlife_v2_score(
        r_bundle, s_bundle, dt=timestep,
        weights=WEIGHTS_EXPRESSIVE, max_lag_seconds=max_lag_seconds,
    )
    kern = motionlife_kernel_score(
        r_bundle, s_bundle, dt=timestep, max_lag_seconds=max_lag_seconds,
    )
    return {
        'motionlife': float(v2['score']),
        'motionlife_kernel': float(kern['score']),
        'motionlife_lag_seconds': float(v2['best_lag_seconds']),
        'ml_pattern': float(v2['pattern']),
        'ml_rhythm': float(v2['rhythm']),
        'ml_contact': float(v2['contact']),
        'ml_foot_slip': float(v2['foot_slip']),
        'ml_ee_position': float(v2['end_effector_position']),
        'ml_ee_orientation': float(v2['end_effector_orientation']),
        'ml_overlap_followthrough': float(v2['overlap_followthrough']),
        'ml_anti_jitter': float(v2['anti_jitter']),
    }


# ---------------------------------------------------------------------------
# NPSS
# ---------------------------------------------------------------------------

def compute_npss(
    result_euler: np.ndarray, ref_euler: np.ndarray,
) -> float:
    """Normalized Power Spectrum Similarity (lower = better, 0 = identical).

    FFT power spectrum -> normalize per-dimension -> CDF -> Earth Mover's Distance.
    Source: "A Neural Temporal Model for Human Motion Prediction" (2019).
    """
    gt_coeffs = np.fft.fft(ref_euler, axis=0)
    pred_coeffs = np.fft.fft(result_euler, axis=0)

    gt_power = np.square(np.absolute(gt_coeffs))
    pred_power = np.square(np.absolute(pred_coeffs))

    gt_total = np.sum(gt_power, axis=0)
    gt_norm = np.where(gt_total == 0, 0.0, gt_power / gt_total)
    pred_total = np.sum(pred_power, axis=0)
    pred_norm = np.where(pred_total == 0, 0.0, pred_power / pred_total)

    cdf_gt = np.cumsum(gt_norm, axis=0)
    cdf_pred = np.cumsum(pred_norm, axis=0)

    emd = np.linalg.norm(cdf_pred - cdf_gt, ord=1, axis=0)
    return float(np.sum(emd * gt_total) / (np.sum(gt_total) + 1e-8))


def get_npss(
    ref_data: pd.DataFrame, result_data: pd.DataFrame, npss_history_size: int,
) -> np.ndarray:
    """Per-frame NPSS using a rolling history window."""
    ref_euler = getEulerallJoints(ref_data).values
    result_euler = getEulerallJoints(result_data).values

    n_dims = ref_euler.shape[1]
    ref_hist = np.zeros((npss_history_size, n_dims))
    res_hist = np.zeros((npss_history_size, n_dims))

    scores = []
    for ref_row, res_row in zip(ref_euler, result_euler):
        ref_hist = np.roll(ref_hist, -1, axis=0)
        ref_hist[-1] = ref_row
        res_hist = np.roll(res_hist, -1, axis=0)
        res_hist[-1] = res_row
        scores.append(compute_npss(res_hist, ref_hist))
    return np.array(scores)


# ---------------------------------------------------------------------------
# Smoothness metrics
# ---------------------------------------------------------------------------

def l2_distance(ref: np.ndarray, res: np.ndarray) -> float:
    """Mean squared error between two arrays."""
    return float(np.mean(np.square(ref - res)))


def l2_distance_per_frame(ref: np.ndarray, res: np.ndarray) -> np.ndarray:
    """Per-frame mean squared error, shape (T,)."""
    return np.mean(np.square(ref - res), axis=1)


def smooth_motion_error(
    result_euler: np.ndarray, timestep: float,
    scale_position: float = 0.01,
    scale_velocity: float = 0.001,
    scale_jitter: float = 0.0001,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """L1 smoothness penalties on Euler angle trajectories.

    Returns (position_error, velocity_error, jitter_error):
    - position_error: L1 of pose changes between frames, shape (T-1,)
    - velocity_error: L1 of velocity changes, shape (T-2,)
    - jitter_error: L1 of acceleration changes, shape (T-3,)
    """
    pos_diff = np.diff(result_euler, axis=0)
    velocity = pos_diff / timestep
    vel_diff = np.diff(velocity, axis=0)
    accel = vel_diff / timestep
    accel_diff = np.diff(accel, axis=0)

    position_error = scale_position * np.sum(np.abs(pos_diff), axis=-1)
    velocity_error = scale_velocity * np.sum(np.abs(vel_diff), axis=-1)
    jitter_error = scale_jitter * np.sum(np.abs(accel_diff), axis=-1)
    return position_error, velocity_error, jitter_error


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _clip_ylim_3sigma(ax, y: np.ndarray):
    """Set Y-axis limits using robust 3σ (median + MAD) to ignore extreme outliers.

    Uses median absolute deviation (MAD) scaled to σ-equivalent so that a
    single huge spike doesn't inflate the range.
    """
    med = float(np.median(y))
    mad = float(np.median(np.abs(y - med)))
    sigma = 1.4826 * mad  # MAD-to-σ for normal distributions
    if sigma < 1e-12:
        return
    lo = med - 4 * sigma
    hi = med + 4 * sigma
    if float(np.min(y)) >= 0:
        lo = 0.0
    pad = 0.05 * (hi - lo)
    ax.set_ylim(lo - pad, hi + pad)

def plot_vertical_displacements(
    ref_df: pd.DataFrame, result_df: pd.DataFrame, timestep: float,
    output_path: Path, ref_label: str = 'Reference', result_label: str = 'Result',
):
    """4-panel plot of Y-position (vertical) for Head, Hips, LeftHand, RightHand."""
    bodies = ['Head', 'Hips', 'LeftHand', 'RightHand']
    fig, axes = plt.subplots(len(bodies), 1, figsize=(12, 3 * len(bodies)), sharex=True)
    fig.suptitle('Vertical Displacements')
    t = np.arange(len(ref_df)) * timestep

    for ax, body in zip(axes, bodies):
        col = f'_pos_{body}_y'
        ax.plot(t, ref_df[col].values, '--', label=Path(ref_label).stem, alpha=0.8)
        ax.plot(t, result_df[col].values, '-', label=Path(result_label).stem, alpha=0.8)
        ax.set_ylabel(f'{body} Y (m)')
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel('Time (s)')
    fig.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f'  Saved: {output_path}')


def plot_ee_distance_diff(
    ref_df: pd.DataFrame, result_df: pd.DataFrame, timestep: float,
    output_path: Path, ref_label: str = '', result_label: str = '',
):
    """End-effector distance-to-root difference between ref and result."""
    ees = ['RightHand', 'LeftHand', 'RightFoot', 'LeftFoot']
    fig, axes = plt.subplots(len(ees), 1, figsize=(12, 2.5 * len(ees)), sharex=True)
    fig.suptitle('End-Effector Distance Difference (root-relative)')
    t = np.arange(len(ref_df)) * timestep

    root_cols = ['_pos_Hips_x', '_pos_Hips_y', '_pos_Hips_z']
    root_ref = ref_df[root_cols].values
    root_res = result_df[root_cols].values

    for ax, ee in zip(axes, ees):
        ee_cols = [f'_pos_{ee}_x', f'_pos_{ee}_y', f'_pos_{ee}_z']
        rel_ref = root_ref - ref_df[ee_cols].values
        rel_res = root_res - result_df[ee_cols].values
        diff = np.linalg.norm(rel_ref - rel_res, axis=1)
        ax.plot(t, diff, 'r-', alpha=0.8)
        ax.set_ylabel(f'{ee} (m)')
        ax.grid(True, alpha=0.3)
        ax.axhline(
            y=np.mean(diff), color='gray', linestyle=':',
            alpha=0.5, label=f'mean={np.mean(diff):.4f}',
        )
        ax.legend(fontsize=8)
        _clip_ylim_3sigma(ax, diff)

    axes[-1].set_xlabel('Time (s)')
    fig.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f'  Saved: {output_path}')


def plot_angular_analysis(
    ref_df: pd.DataFrame, result_df: pd.DataFrame, timestep: float,
    joint_names: list[str], output_path: Path,
    ref_label: str = '', result_label: str = '',
):
    """3-row x N-col grid: pose angle, velocity, acceleration per joint."""
    n_joints = len(joint_names)
    fig, axes = plt.subplots(3, n_joints, figsize=(6 * n_joints, 8), sharex=True)
    if n_joints == 1:
        axes = axes[:, np.newaxis]
    fig.suptitle('Per-Joint Angular Analysis (ref vs result)')
    t = np.arange(len(ref_df)) * timestep
    row_labels = [
        'Pose angle (rad)', 'Angular vel diff (rad/s)',
        'Angular accel diff (rad/s\u00b2)',
    ]

    for j, name in enumerate(joint_names):
        pose_dif, vel_dif, accel_dif = measure_angular_differences(
            ref_df, result_df, timestep, name,
        )
        axes[0, j].plot(t, pose_dif, 'b-', alpha=0.7)
        axes[0, j].set_title(name.strip('_'))
        axes[1, j].plot(t, vel_dif, 'g-', alpha=0.7)
        axes[2, j].plot(t, accel_dif, 'r-', alpha=0.7)
        _clip_ylim_3sigma(axes[0, j], pose_dif.ravel())
        _clip_ylim_3sigma(axes[1, j], vel_dif.ravel())
        _clip_ylim_3sigma(axes[2, j], accel_dif.ravel())

    for row in range(3):
        axes[row, 0].set_ylabel(row_labels[row])
    for j in range(n_joints):
        axes[2, j].set_xlabel('Time (s)')
        for row in range(3):
            axes[row, j].grid(True, alpha=0.3)

    fig.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f'  Saved: {output_path}')


def plot_metrics_summary(
    ref_euler: np.ndarray, result_euler: np.ndarray,
    ref_relpos: np.ndarray, result_relpos: np.ndarray,
    timestep: float, output_path: Path,
    ref_label: str = '', result_label: str = '',
):
    """Multi-panel summary: rotation distance, position distance, smoothness."""
    T = len(ref_euler)
    t = np.arange(T) * timestep

    rot_dist = np.mean(np.square(ref_euler - result_euler), axis=1)
    pos_dist = np.mean(np.square(ref_relpos - result_relpos), axis=1)
    pos_err, vel_err, jitter_err = smooth_motion_error(result_euler, timestep)

    panels = [
        ('Rotation Distance (MSE)', t, rot_dist),
        ('Position Distance (MSE)', t, pos_dist),
        ('Position Change (L1)', t[:len(pos_err)], pos_err),
        ('Velocity Change (L1)', t[:len(vel_err)], vel_err),
        ('Jitter (L1)', t[:len(jitter_err)], jitter_err),
    ]

    fig, axes = plt.subplots(len(panels), 1, figsize=(12, 3 * len(panels)), sharex=True)
    fig.suptitle(
        f'Metrics Summary\nref: {Path(ref_label).stem}  '
        f'result: {Path(result_label).stem}',
    )

    for ax, (title, x, y) in zip(axes, panels):
        ax.plot(x, y, alpha=0.7)
        ax.set_ylabel(title)
        ax.grid(True, alpha=0.3)
        ax.axhline(
            y=float(np.mean(y)), color='gray', linestyle=':',
            alpha=0.5, label=f'mean={np.mean(y):.6f}',
        )
        ax.legend(fontsize=8)
        _clip_ylim_3sigma(ax, y)

    axes[-1].set_xlabel('Time (s)')
    fig.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f'  Saved: {output_path}')


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------

def evaluate(ref_file: str, result_file: str, output_dir: str = 'img',
             plots: bool = True) -> dict:
    """Full fidelity analysis: load CSVs, compute metrics, generate plots, print summary."""
    os.makedirs(output_dir, exist_ok=True)

    data = load_data(ref_file, result_file)
    ref_df = data['ref_qpos_df']
    result_df = data['result_qpos_df']
    timestep = data['timestep']
    n_frames = len(ref_df)

    print('Computing Euler angles...')
    ref_euler = getEulerallJoints(ref_df).values
    result_euler = getEulerallJoints(result_df).values

    ref_relpos = gpos_rel2root(ref_df).values
    result_relpos = gpos_rel2root(result_df).values

    summary = {}

    # Motion synthesis metrics (per-frame then mean + std)
    rot_per_frame = l2_distance_per_frame(ref_euler, result_euler)
    summary['rotation_distance'] = float(np.mean(rot_per_frame))
    summary['rotation_distance_std'] = float(np.std(rot_per_frame))

    pos_per_frame = l2_distance_per_frame(ref_relpos, result_relpos)
    summary['position_distance'] = float(np.mean(pos_per_frame))
    summary['position_distance_std'] = float(np.std(pos_per_frame))

    summary['npss'] = compute_npss(result_euler, ref_euler)

    # Smoothness (on result only)
    pos_err, vel_err, jitter_err = smooth_motion_error(result_euler, timestep)
    summary['smooth_position'] = float(np.mean(pos_err))
    summary['smooth_velocity'] = float(np.mean(vel_err))
    summary['smooth_jitter'] = float(np.mean(jitter_err))
    summary['smooth_jitter_std'] = float(np.std(jitter_err))

    # Animation Fidelity Index (AFI) — 7-component composite (AFI7):
    # root linear speed + joint celerity + per-EE relative linear speed +
    # HPF velocity envelope (microvel) + skeleton-edge lag-error (chain_lag) +
    # HPF jerk envelope (jitter) + cross-body lag-matrix (overlap).
    # Legacy 26D / 48D, previous 3-mean (afi_v3) and 5-mean (afi5) kept for back-compat.
    print('Computing Animation Fidelity Index (AFI)...')
    afi_result = compute_afi(ref_df, result_df, timestep)
    for key in (
        'afi', 'afi_arith', 'afi5',
        'afi_vel_root', 'afi_vel_joints', 'afi_ee_vel',
        'afi_microvel', 'afi_chain_lag',
        'afi_jitter', 'afi_overlap', 'afi_v3',
        'afi_old', 'afi_old_vel_joints',
        'afi_old_ee', 'afi_old_ee_centered',
        'afi_old_acc_root', 'afi_old_acc_joints', 'afi_old_with_acc',
        # Back-compat aliases for older callers (see compute_afi docstring).
        'afi_vel', 'afi_acc', 'afi_ee', 'afi_with_acc',
    ):
        summary[key] = afi_result[key]

    # MotionLifeScore v2 — phase-tolerant 8-component fidelity
    print('Computing MotionLifeScore...')
    ml_result = compute_motionlife(ref_df, result_df, timestep)
    summary.update(ml_result)

    # Legacy Pearson similarity (kept for comparison — will be removed in future)
    sim = similarity_metrics([ref_df, result_df], timestep)
    for col in sim.columns:
        summary[f'similarity_{col}'] = float(sim[col].iloc[1])

    # EE distance difference
    ee_diff = distance_difference2root(ref_df, result_df)
    summary['ee_distance_diff_mean'] = float(np.mean(ee_diff))
    summary['ee_distance_diff_std'] = float(np.std(ee_diff))

    # Plots
    if plots:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        base = Path(output_dir)

        print('Generating plots...')
        plot_vertical_displacements(
            ref_df, result_df, timestep,
            base / f'{timestamp}_vertical_disp.png', ref_file, result_file,
        )
        plot_ee_distance_diff(
            ref_df, result_df, timestep,
            base / f'{timestamp}_ee_distance.png', ref_file, result_file,
        )
        plot_angular_analysis(
            ref_df, result_df, timestep, ['_Spine', '_Head'],
            base / f'{timestamp}_angular.png', ref_file, result_file,
        )
        plot_metrics_summary(
            ref_euler, result_euler, ref_relpos, result_relpos, timestep,
            base / f'{timestamp}_metrics.png', ref_file, result_file,
        )

    # Print report
    print(f"\n{'=' * 60}")
    print(f"  Animation Fidelity Report")
    print(f"  Reference: {Path(ref_file).name}")
    print(f"  Result:    {Path(result_file).name}")
    print(f"  Frames: {n_frames}  Duration: {n_frames * timestep:.2f}s  "
          f"dt: {timestep}")
    print(f"{'=' * 60}")
    print(f"\n  Motion Synthesis:")
    print(f"    Rotation distance (MSE):  {summary['rotation_distance']:.6f}  "
          f"(std: {summary['rotation_distance_std']:.6f})")
    print(f"    Position distance (MSE):  {summary['position_distance']:.6f}  "
          f"(std: {summary['position_distance_std']:.6f})")
    print(f"    NPSS:                     {summary['npss']:.6f}")
    print(f"\n  Smoothness (lower = smoother):")
    print(f"    Position change:          {summary['smooth_position']:.6f}")
    print(f"    Velocity change:          {summary['smooth_velocity']:.6f}")
    print(f"    Jitter:                   {summary['smooth_jitter']:.6f}  "
          f"(std: {summary['smooth_jitter_std']:.6f})")
    print(f"\n  Animation Fidelity Index (AFI7, geomean of 7):")
    print(f"    AFI (overall, geomean of 7):  {summary['afi']:.4f}")
    print(f"    AFI root linear speed:        {summary['afi_vel_root']:.4f}")
    print(f"    AFI joints celerity (22D):    {summary['afi_vel_joints']:.4f}")
    print(f"    AFI EE rel. linear speed (4): {summary['afi_ee_vel']:.4f}")
    print(f"    AFI microvel (HPF 3 Hz, |ω|): {summary['afi_microvel']:.4f}")
    print(f"    AFI chain lag-error (21 ed):  {summary['afi_chain_lag']:.4f}")
    print(f"    AFI jitter (HPF 3 Hz, jerk):  {summary['afi_jitter']:.4f}")
    print(f"    AFI overlap (7×7 lag matrix): {summary['afi_overlap']:.4f}")
    print(f"    AFI5 (prev 5-mean geomean):   {summary['afi5']:.4f}")
    print(f"    AFI v3 (prev 3-mean):         {summary['afi_v3']:.4f}")
    print(f"    legacy AFI 26D:               {summary['afi_old']:.4f}")
    print(f"    legacy AFI 48D (+ acc):       {summary['afi_old_with_acc']:.4f}")
    print(f"    legacy AFI EE distance:       {summary['afi_old_ee']:.4f}")
    print(f"\n  Legacy Cross-Correlation (Pearson r):")
    for col in ['pos2root', 'localRots', 'celerity', 'angleAccel', 'all']:
        print(f"    {col:20s}  {summary[f'similarity_{col}']:.4f}")
    print(f"\n  EE Distance Diff (mean):    {summary['ee_distance_diff_mean']:.6f}  "
          f"(std: {summary['ee_distance_diff_std']:.6f})")
    if plots:
        print(f"\n  Plots: {output_dir}/")
    print(f"{'=' * 60}")

    return summary


def paper_metrics(summary: dict) -> dict:
    """Extract paper metrics from a full evaluate() summary dict.

    Maps internal keys to the short names used in compare_ref.py summary tables
    and fidelity_metrics.json output. AFI replaces old Similarity as primary metric.
    Legacy Similarity kept for backward compatibility.
    """
    result = {
        'RotDist': summary['rotation_distance'],
        'PosDist': summary['position_distance'],
        'NPSS': summary['npss'],
        'Jitter': summary['smooth_jitter'],
        'AFI': summary['afi'],
        'AFI_vel_root': summary['afi_vel_root'],
        'AFI_vel_joints': summary['afi_vel_joints'],
        'AFI_ee_vel': summary['afi_ee_vel'],
        'AFI_microvel': summary['afi_microvel'],
        'AFI_chain_lag': summary['afi_chain_lag'],
        'AFI_jitter': summary['afi_jitter'],
        'AFI_overlap': summary['afi_overlap'],
        'AFI5': summary['afi5'],
        'AFI_v3': summary['afi_v3'],

        # Legacy metrics:
        'AFI_old': summary['afi_old'],
        'AFI_old_vel_joints': summary['afi_old_vel_joints'],
        'AFI_old_ee': summary['afi_old_ee'],
        'AFI_old_ee_centered': summary['afi_old_ee_centered'],
        'AFI_old_acc_root': summary['afi_old_acc_root'],
        'AFI_old_acc_joints': summary['afi_old_acc_joints'],
        'AFI_old_with_acc': summary['afi_old_with_acc'],
        'EE_diff': summary['ee_distance_diff_mean'],
        # Back-compat aliases (older callers / older saved JSONs):
        'AFI_vel': summary['afi_vel_joints'],
        'AFI_acc': summary['afi_old_acc_joints'],
        'AFI_ee': summary['afi_old_ee'],
        'AFI_with_acc': summary['afi_old_with_acc'],
    }
    # Legacy Pearson similarity (for comparison docs)
    if 'similarity_all' in summary:
        result['Similarity'] = summary['similarity_all']
    return result


def main():
    parser = argparse.ArgumentParser(
        description='Evaluate animation fidelity from Unity CSV exports',
    )
    parser.add_argument('--ref_file', required=True, help='Reference animation CSV')
    parser.add_argument('--result_file', required=True,
                        help='Result animation CSV to evaluate')
    parser.add_argument('--output_dir', default='img',
                        help='Directory for output plots (default: img)')
    parser.add_argument('--json', action='store_true',
                        help='Save fidelity_metrics.json with paper metric names')
    parser.add_argument('--no-plots', action='store_true',
                        help='Skip plot generation (metrics only)')
    args = parser.parse_args()

    assert args.ref_file.endswith('.csv'), f'{args.ref_file} is not a CSV'
    assert args.result_file.endswith('.csv'), f'{args.result_file} is not a CSV'

    summary = evaluate(args.ref_file, args.result_file, args.output_dir,
                       plots=not args.no_plots)

    if args.json:
        import json
        out_path = Path(args.output_dir) / 'fidelity_metrics.json'
        os.makedirs(args.output_dir, exist_ok=True)
        payload = {
            'ref': Path(args.ref_file).name,
            'result': Path(args.result_file).name,
            'paper_metrics': paper_metrics(summary),
            'full': summary,
        }
        with open(out_path, 'w') as f:
            json.dump(payload, f, indent=2)
        print(f'\nJSON: {out_path}')


if __name__ == '__main__':
    main()
