#!/usr/bin/env python3
"""Render sagittal comparison videos from world-space CSV trajectories.

Outputs:
  - Stacked LL videos with 5 rows:
      DReCon, ModAgents DM, DM, AMP, ADD
  - Stacked MM videos with 3 rows:
      DM, AMP, ADD
  - Single-row LL videos for DReCon and ModAgents DM

Each row overlays policy and reference sticks, adds a row legend,
and the full frame includes a frame/timecode overlay.
"""

from __future__ import annotations

from pathlib import Path
import re

import cv2
import mediapy as media
import numpy as np
import pandas as pd

from validation.experiments_config import EXPERIMENTS, MOTIONS

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
RESULTS_DIR = PROJECT_ROOT / 'validation' / 'deepmimic' / 'results'
OUTPUT_DIR = PROJECT_ROOT / 'validation' / 'videos'

WIDTH = 1920
STACKED_ROW_HEIGHT = 384  # 640 * 3/5 to fit +2 rows in LL stack
SINGLE_ROW_HEIGHT = 640
FPS = 30
DURATION = 4.0

COLOR_BG = (0, 0, 0)
COLOR_POLICY = (60, 170, 255)      # orange in BGR
COLOR_REF = (255, 140, 60)         # blue-ish in BGR
COLOR_TEXT = (245, 245, 245)
COLOR_ACCENT = (80, 85, 95)
COLOR_FLOOR = (245, 245, 245)
TRACE_JOINTS = [
    'Hips', 'Head',
    'LeftHand', 'RightHand', 'LeftFoot', 'RightFoot',
]
LEFT_JOINTS = {'LeftHand', 'LeftFoot'}
RIGHT_JOINTS = {'RightHand', 'RightFoot'}

DISPLAY_NAMES = {
    'DM': 'playground DeepMimic',
    'AMP': 'playground AMP',
    'ADD': 'playground ADD',
    'DReCon': 'modular-agents DReCon',
    'ModAgents DM': 'modular-agents DeepMimic',
}

LIMBS = [
    ('Hips', 'Spine'), ('Spine', 'Chest'), ('Chest', 'UpperChest'),
    ('UpperChest', 'Neck'), ('Neck', 'Head'),
    ('UpperChest', 'RightShoulder'), ('RightShoulder', 'RightUpperArm'),
    ('RightUpperArm', 'RightLowerArm'), ('RightLowerArm', 'RightHand'),
    ('UpperChest', 'LeftShoulder'), ('LeftShoulder', 'LeftUpperArm'),
    ('LeftUpperArm', 'LeftLowerArm'), ('LeftLowerArm', 'LeftHand'),
    ('Hips', 'RightUpperLeg'), ('RightUpperLeg', 'RightLowerLeg'),
    ('RightLowerLeg', 'RightFoot'), ('RightFoot', 'RightToes'),
    ('Hips', 'LeftUpperLeg'), ('LeftUpperLeg', 'LeftLowerLeg'),
    ('LeftLowerLeg', 'LeftFoot'), ('LeftFoot', 'LeftToes'),
]

# Left side fades toward background to give a depth cue: front/right side of
# the body is closer to camera, left side is further away. Applied uniformly
# across families (amplify, inject, chainlag, overlap).
LEFT_LIMB_FADE = 0.55  # 0 = invisible, 1 = full opacity
LEFT_JOINT_FADE = 0.55


def _strip_prefix(df: pd.DataFrame) -> pd.DataFrame:
    cols = []
    for c in df.columns:
        if c.startswith('PHY_'):
            cols.append(c[len('PHY_'):])
        elif c.startswith('REF_'):
            cols.append(c[len('REF_'):])
        else:
            cols.append(c)
    df = df.copy()
    df.columns = cols
    return df


def _load_csv_pair(exp_dir: Path) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    refs = sorted(exp_dir.glob('*_REF.csv'))
    cpus = sorted(exp_dir.glob('*_CPU.csv'))
    if not refs or not cpus:
        return None, None
    ref = _strip_prefix(pd.read_csv(refs[0]))
    phy = _strip_prefix(pd.read_csv(cpus[0]))
    return phy, ref


def _motion_from_filename(name: str) -> str | None:
    m = re.search(r'WalkCycle(\w+?)_', name)
    return m.group(1) if m else None


def _find_mod_pair(base_dir: Path, motion: str, token: str) -> tuple[Path | None, Path | None]:
    phy_candidates = sorted(base_dir.glob(f'*WalkCycle{motion}*{token}*_PHY.csv'))
    ref_candidates = sorted(base_dir.glob(f'*WalkCycle{motion}*{token}*_REF.csv'))
    if not phy_candidates or not ref_candidates:
        # Handle naming glitches (DRe_Con, LLPuppet, etc.) by broad fallback.
        phy_candidates = sorted(base_dir.glob(f'*WalkCycle{motion}*_PHY.csv'))
        ref_candidates = sorted(base_dir.glob(f'*WalkCycle{motion}*_REF.csv'))
    if not phy_candidates or not ref_candidates:
        return None, None
    return phy_candidates[0], ref_candidates[0]


def _load_modular_pair(motion: str, modality: str, skel: str = 'LL') -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    # Filenames follow *_<SKEL>_<TOKEN>_{PHY,REF}.csv; we filter the skeleton
    # here so MM doesn't silently fall back to an LL file.
    def _filter_skel(phy_p, ref_p):
        if phy_p is None or ref_p is None:
            return None, None
        if f'_{skel}_' not in phy_p.name or f'_{skel}_' not in ref_p.name:
            return None, None
        return phy_p, ref_p

    if modality == 'DReCon':
        base = RESULTS_DIR / 'modular_agents_DReCon'
        phy_p, ref_p = _filter_skel(*_find_mod_pair(base, motion, f'{skel}_DRe'))
    elif modality == 'ModAgents DM':
        base = RESULTS_DIR / 'modular_agents_DM'
        phy_p, ref_p = _filter_skel(*_find_mod_pair(base, motion, f'{skel}_DM'))
        if phy_p is None or ref_p is None:
            base = RESULTS_DIR / 'modularAgents_Puppet'
            # Puppet MM files use _PUPPET_ (uppercase), LL uses _Puppet_.
            token = f'{skel}_PUPPET' if skel == 'MM' else f'{skel}_Puppet'
            phy_p, ref_p = _filter_skel(*_find_mod_pair(base, motion, token))
    else:
        return None, None

    if phy_p is None or ref_p is None:
        return None, None
    phy = _strip_prefix(pd.read_csv(phy_p))
    ref = _strip_prefix(pd.read_csv(ref_p))
    return phy, ref


def _fwd_axis(df: pd.DataFrame) -> tuple[str, float]:
    def _has_col(base: str) -> str | None:
        for cand in (base, f'_{base}'):
            if cand in df.columns:
                return cand
        return None

    for axis in ('z', 'x'):
        col = _has_col(f'pos_Hips_{axis}')
        if col is not None:
            d = float(df[col].iloc[-1] - df[col].iloc[0])
            if abs(d) > 0.2:
                return axis, 1.0 if d >= 0 else -1.0
    return 'z', 1.0


def _projection_axis(df: pd.DataFrame, view: str) -> tuple[str, float]:
    """Pick the horizontal world-space axis to project on.

    sagittal → walking-forward axis (motion sweeps left↔right across screen)
    coronal  → lateral axis (subject mostly faces the camera, sway only)
    """
    fwd, sign = _fwd_axis(df)
    if view == 'sagittal':
        return fwd, sign
    other = 'x' if fwd == 'z' else 'z'
    return other, 1.0


def _extract_pose_xy(df: pd.DataFrame, fi: int, view: str = 'sagittal') -> dict[str, tuple[float, float]]:
    def _col(name: str) -> str | None:
        for cand in (name, f'_{name}'):
            if cand in df.columns:
                return cand
        return None

    fi = int(np.clip(fi, 0, len(df) - 1))
    axis, sign = _projection_axis(df, view)
    hips_col = _col(f'pos_Hips_{axis}')
    if hips_col is None:
        return {}
    # Sagittal: subtract starting hips position so the figure walks across the
    # screen from a stable baseline. Coronal: keep the absolute lateral
    # position so sway around 0 stays visible (no monotonic drift to subtract).
    x0 = float(df[hips_col].iloc[0]) if view == 'sagittal' else 0.0
    pose = {}
    for a, b in LIMBS:
        for j in (a, b):
            if j in pose:
                continue
            cx = _col(f'pos_{j}_{axis}')
            cy = _col(f'pos_{j}_y')
            if cx is not None and cy is not None:
                x = sign * (float(df[cx].iloc[fi]) - x0)
                y = float(df[cy].iloc[fi])
                pose[j] = (x, y)
    return pose


def _trajectory_bounds(tracks: list[tuple[pd.DataFrame, pd.DataFrame]],
                       view: str = 'sagittal') -> tuple[float, float, float, float]:
    xs, ys = [], []
    for phy, ref in tracks:
        for df in (phy, ref):
            if df is None or len(df) == 0:
                continue
            for fi in np.linspace(0, len(df) - 1, min(180, len(df)), dtype=int):
                pose = _extract_pose_xy(df, int(fi), view=view)
                if not pose:
                    continue
                pts = np.array(list(pose.values()), dtype=np.float32)
                xs.extend(pts[:, 0].tolist())
                ys.extend(pts[:, 1].tolist())
    if not xs or not ys:
        return -1.0, 4.0, -0.02, 1.7
    xmin, xmax = float(np.min(xs)), float(np.max(xs))
    ymin, ymax = float(np.min(ys)), float(np.max(ys))
    if view == 'coronal':
        # Coronal view is cropped square per-row. Expand lateral bounds to
        # match the vertical world span so 1 m X and 1 m Y map to the same
        # pixel count and the figure keeps its original aspect ratio. The
        # subject stays centered on the Hips' lateral mid-line.
        yspan = max(0.1, ymax - ymin)
        xcenter = 0.5 * (xmin + xmax)
        # Account for asymmetric margins between _to_px' mx=40 and my=20;
        # the drawable aspect is (w - 2*40) / (h - 2*20). For 384×384 that's
        # 304/344 ≈ 0.884, so X-span needs to be 0.884 * y-span_with_head.
        ymax_eff = ymax + 0.04 * yspan
        ymin_eff = max(-0.02, ymin - 0.01 * yspan)
        yspan_eff = ymax_eff - ymin_eff
        target_world_aspect = 304.0 / 344.0
        xspan_needed = max(yspan_eff * target_world_aspect, xmax - xmin)
        xmin = xcenter - 0.5 * xspan_needed
        xmax = xcenter + 0.5 * xspan_needed
        return xmin, xmax, ymin_eff, ymax_eff
    xpad = 0.15 * max(0.1, xmax - xmin)
    yspan = max(0.1, ymax - ymin)
    floor_y = max(-0.02, ymin - 0.01 * yspan)
    top_y = ymax + 0.04 * yspan
    return xmin - xpad, xmax + xpad, floor_y, top_y


def _motion_duration(df: pd.DataFrame) -> float:
    """Duration of motion in seconds (from time column or frame count)."""
    if 'time' in df.columns and len(df) >= 2:
        return float(df['time'].iloc[-1] - df['time'].iloc[0])
    return len(df) / FPS


def _sample_index(df: pd.DataFrame, t: float) -> int:
    """Map wall-clock time to frame index, clamping at the end (no looping)."""
    if len(df) == 0:
        return 0
    if 'time' not in df.columns or len(df) < 2:
        n = len(df)
        fi = round(t * FPS)
        return int(np.clip(fi, 0, n - 1))
    times = df['time'].to_numpy(dtype=np.float64)
    t_abs = t + float(times[0])
    return int(np.clip(np.searchsorted(times, t_abs, side='left'), 0, len(times) - 1))


def _to_px(x: float, y: float, bounds: tuple[float, float, float, float], w: int, h: int) -> tuple[int, int]:
    xmin, xmax, ymin, ymax = bounds
    mx, my = 40, 20
    sx = (x - xmin) / max(1e-6, (xmax - xmin))
    sy = (y - ymin) / max(1e-6, (ymax - ymin))
    px = int(mx + sx * (w - 2 * mx))
    py = int(h - (my + sy * (h - 2 * my)))
    return px, py


def _blend_to_bg(color: tuple[int, int, int], alpha: float,
                 bg: tuple[int, int, int] = COLOR_BG) -> tuple[int, int, int]:
    """Blend ``color`` toward ``bg`` so it appears partially transparent.
    alpha=1 keeps full color, alpha=0 collapses to the background.
    Used for the depth-perception limb fade (left side recedes)."""
    a = max(0.0, min(1.0, float(alpha)))
    out = tuple(int(round(a * c + (1.0 - a) * b)) for c, b in zip(color, bg))
    return out  # type: ignore[return-value]


def _draw_pose(img: np.ndarray, pose: dict[str, tuple[float, float]], bounds, color, thickness: int) -> None:
    faded = _blend_to_bg(color, LEFT_LIMB_FADE)
    for a, b in LIMBS:
        if a not in pose or b not in pose:
            continue
        x1, y1 = _to_px(*pose[a], bounds, img.shape[1], img.shape[0])
        x2, y2 = _to_px(*pose[b], bounds, img.shape[1], img.shape[0])
        # Fade left-side bones to give a front-right / back-left depth cue.
        # A bone is "left" if either endpoint name starts with "Left".
        bone_color = faded if (a.startswith('Left') or b.startswith('Left')) else color
        cv2.line(img, (x1, y1), (x2, y2), bone_color, thickness, cv2.LINE_AA)


def _darker(color: tuple[int, int, int], factor: float = 0.7) -> tuple[int, int, int]:
    return tuple(max(0, min(255, int(c * factor))) for c in color)


def _brighter(color: tuple[int, int, int], factor: float = 1.35) -> tuple[int, int, int]:
    return tuple(max(0, min(255, int(c * factor))) for c in color)


def _draw_joints(img: np.ndarray, pose: dict[str, tuple[float, float]], bounds, color, radius: int = 3) -> None:
    jc = _darker(color, 0.65)
    jc_left = _blend_to_bg(jc, LEFT_JOINT_FADE)
    for name, p in pose.items():
        x, y = _to_px(*p, bounds, img.shape[1], img.shape[0])
        c = jc_left if name.startswith('Left') else jc
        cv2.circle(img, (x, y), radius, c, -1, cv2.LINE_AA)


def _joint_xy(df: pd.DataFrame, fi: int, joint: str, view: str = 'sagittal') -> tuple[float, float] | None:
    def _col(name: str) -> str | None:
        for cand in (name, f'_{name}'):
            if cand in df.columns:
                return cand
        return None

    fi = int(np.clip(fi, 0, len(df) - 1))
    axis, sign = _projection_axis(df, view)
    hips_col = _col(f'pos_Hips_{axis}')
    x_col = _col(f'pos_{joint}_{axis}')
    y_col = _col(f'pos_{joint}_y')
    if hips_col is None or x_col is None or y_col is None:
        return None
    x0 = float(df[hips_col].iloc[0]) if view == 'sagittal' else 0.0
    x = sign * (float(df[x_col].iloc[fi]) - x0)
    y = float(df[y_col].iloc[fi])
    return x, y


def _tint_joint(color: tuple[int, int, int], joint: str) -> tuple[int, int, int]:
    """Left side tints toward blue (BGR), right side tints toward red (BGR)."""
    b, g, r = color
    if joint in LEFT_JOINTS:
        return (int(min(255, b * 0.5 + 180)), int(g * 0.3), int(r * 0.3))
    if joint in RIGHT_JOINTS:
        return (int(b * 0.3), int(g * 0.3), int(min(255, r * 0.5 + 180)))
    return color


def _draw_fading_traces(img: np.ndarray, df: pd.DataFrame, i_curr: int, bounds, color,
                        trail_len: int, alpha_max: float, view: str = 'sagittal',
                        trail_joints: list[str] | None = None) -> None:
    if len(df) < 2:
        return
    joints = TRACE_JOINTS if trail_joints is None else trail_joints
    if not joints:
        return
    max_k = min(trail_len - 1, i_curr)
    if max_k <= 0:
        return
    # Two-phase fade: fast drop over first 0.6s, then slow persistent tail.
    fast_frames = int(0.6 * FPS)
    for joint in joints:
        jcol = _tint_joint(color, joint)
        for k in range(1, max_k + 1):
            i0 = max(0, i_curr - k - 1)
            i1 = max(0, i_curr - k)
            if i0 == i1:
                continue
            p0 = _joint_xy(df, i0, joint, view=view)
            p1 = _joint_xy(df, i1, joint, view=view)
            if p0 is None or p1 is None:
                continue
            if k <= fast_frames:
                # Fast phase: drop from 1.0 to 0.55 over 0.6s.
                t = k / max(1, fast_frames)
                fade = 1.0 - 0.45 * t
            else:
                # Slow phase: 0.55 down to 0.20 over remaining trail.
                t = (k - fast_frames) / max(1, trail_len - fast_frames)
                fade = 0.55 - 0.35 * t
            fade = max(0.0, fade)
            x0, y0 = _to_px(*p0, bounds, img.shape[1], img.shape[0])
            x1, y1 = _to_px(*p1, bounds, img.shape[1], img.shape[0])
            col = tuple(max(0, min(255, int(c * fade))) for c in jcol)
            cv2.line(img, (x0, y0), (x1, y1), col, 3, cv2.LINE_AA)


def _draw_shadow_box(img: np.ndarray, x1: int, y1: int, x2: int, y2: int, fill=(12, 12, 12), border=COLOR_ACCENT) -> None:
    cv2.rectangle(img, (x1 + 3, y1 + 3), (x2 + 3, y2 + 3), (28, 28, 28), -1)
    cv2.rectangle(img, (x1 + 6, y1 + 6), (x2 + 6, y2 + 6), (14, 14, 14), 1)
    cv2.rectangle(img, (x1, y1), (x2, y2), fill, -1)
    cv2.rectangle(img, (x1, y1), (x2, y2), border, 1)


def _draw_row_legend(img: np.ndarray, label: str, *,
                     name_map: dict[str, str] | None = None,
                     phy_color: tuple[int, int, int] = COLOR_POLICY,
                     ref_color: tuple[int, int, int] = COLOR_REF,
                     phy_label: str = 'policy',
                     ref_label: str = 'reference') -> None:
    names = name_map if name_map is not None else DISPLAY_NAMES
    display = names.get(label, label)
    (tw, _), _ = cv2.getTextSize(display, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
    box_w = max(460, tw + 36)
    x1, y1, x2, y2 = 12, 12, 12 + box_w, 74
    _draw_shadow_box(img, x1, y1, x2, y2)
    cv2.putText(img, display, (24, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.75, COLOR_TEXT, 2, cv2.LINE_AA)
    (phy_w, _), _ = cv2.getTextSize(phy_label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    cv2.putText(img, phy_label, (24, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.55, phy_color, 2, cv2.LINE_AA)
    cv2.putText(img, ref_label, (24 + phy_w + 18, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.55, ref_color, 2, cv2.LINE_AA)


def _draw_timecode(frame: np.ndarray, speed_label: str, fps: int, src_frame: int) -> None:
    t = src_frame / float(fps)
    txt = f'{speed_label} {fps}fps | frame={src_frame:04d} | t={t:05.2f}s'
    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    x1 = frame.shape[1] - tw - 36
    y1 = 12
    x2 = frame.shape[1] - 12
    y2 = 12 + th + 24
    _draw_shadow_box(frame, x1, y1, x2, y2)
    cv2.putText(frame, txt, (x1 + 12, y2 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_TEXT, 2, cv2.LINE_AA)


def _load_method_pair(method: str, skel: str, motion: str) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    if method in ('DReCon', 'ModAgents DM'):
        return _load_modular_pair(motion, method, skel)

    cat = f'{method}-{skel}'
    exps = EXPERIMENTS.get(cat, [])
    motion_idx = MOTIONS.index(motion)
    if motion_idx >= len(exps) or not exps[motion_idx]:
        return None, None
    exp_dir = RESULTS_DIR / exps[motion_idx]
    return _load_csv_pair(exp_dir)


def _render_rows_video(methods: list[str], skel: str, motion: str, row_h: int, out_name: str,
                       view: str = 'sagittal', width: int | None = None,
                       rows_override: list[tuple[str, pd.DataFrame, pd.DataFrame]] | None = None,
                       ref_color: tuple[int, int, int] = COLOR_REF,
                       phy_color: tuple[int, int, int] = COLOR_POLICY,
                       legend_ref_label: str = 'reference',
                       legend_phy_label: str = 'policy',
                       display_name_map: dict[str, str] | None = None,
                       draw_legend: bool = True,
                       trail_joints: list[str] | None = None) -> bool:
    """Render a stacked multi-row video.

    ``rows_override`` lets retargeting/coronal variants supply custom
    (label, phy_df, ref_df) tuples without going through ``_load_method_pair``.
    ``view`` is 'sagittal' or 'coronal'. ``width`` overrides the default 1920.
    """
    w = width if width is not None else WIDTH
    if rows_override is not None:
        rows = rows_override
    else:
        rows = []
        for method in methods:
            phy, ref = _load_method_pair(method, skel, motion)
            if phy is None or ref is None:
                print(f'  {method}: missing data for {skel}-{motion}, skipping row')
                continue
            rows.append((method, phy, ref))

    if not rows:
        print(f'  no rows for {out_name}')
        return False

    bounds = _trajectory_bounds([(phy, ref) for _, phy, ref in rows], view=view)
    # Video length = shortest ref motion (no looping).
    ref_duration = min(_motion_duration(ref) for _, _, ref in rows)
    nframes = int(ref_duration * FPS)
    trail_len = max(2, int(ref_duration * FPS * 2.5))  # shorter fade horizon

    # Playback schedule: loop 2× at 1.00x, then 0.50x once, then 0.25x once.
    # Each output frame is constructed from a source frame index (src_fi);
    # slower speeds hold each source frame for multiple output frames.
    phases = [('1.00x', 1.0, 2), ('0.50x', 0.5, 1), ('0.25x', 0.25, 1)]
    stacked_frames = []

    ref_trail_col = _darker(ref_color, 0.85)
    phy_trail_col = _brighter(phy_color, 1.45)

    for speed_label, speed, loops in phases:
        n_out = int(round(nframes * loops / speed))
        for out_fi in range(n_out):
            src_fi = int(out_fi * speed) % nframes
            t = src_fi / float(FPS)
            strips = []
            for row_idx, (method, phy, ref) in enumerate(rows):
                row = np.full((row_h, w, 3), COLOR_BG, dtype=np.uint8)
                i_phy = _sample_index(phy, t)
                i_ref = _sample_index(ref, t)
                pose_ref = _extract_pose_xy(ref, i_ref, view=view)
                pose_phy = _extract_pose_xy(phy, i_phy, view=view)
                floor_px = _to_px(bounds[0], bounds[2], bounds, w, row_h)[1]
                cv2.line(row, (0, floor_px), (w - 1, floor_px), COLOR_FLOOR, 1, cv2.LINE_AA)
                # Draw legend/timecode before sticks so they appear behind.
                if draw_legend:
                    _draw_row_legend(row, method, name_map=display_name_map,
                                     phy_color=phy_color, ref_color=ref_color,
                                     phy_label=legend_phy_label, ref_label=legend_ref_label)
                if row_idx == 0:
                    _draw_timecode(row, speed_label, FPS, src_fi)
                _draw_fading_traces(row, ref, i_ref, bounds, ref_trail_col,
                                    trail_len=trail_len, alpha_max=1.0, view=view,
                                    trail_joints=trail_joints)
                _draw_fading_traces(row, phy, i_phy, bounds, phy_trail_col,
                                    trail_len=trail_len, alpha_max=1.0, view=view,
                                    trail_joints=trail_joints)
                _draw_pose(row, pose_ref, bounds, ref_color, 2)
                _draw_pose(row, pose_phy, bounds, phy_color, 3)
                _draw_joints(row, pose_ref, bounds, ref_color, radius=3)
                _draw_joints(row, pose_phy, bounds, phy_color, radius=3)
                strips.append(row)
            frame = np.vstack(strips)
            stacked_frames.append(frame)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / out_name
    media.write_video(str(out_path), stacked_frames, fps=FPS, qp=20)
    print(f'  -> {out_path.name} ({w}x{row_h * len(rows)}, '
          f'{len(stacked_frames)} out-frames / {nframes} src, '
          f'view={view}, phases=2×1.00x + 0.50x + 0.25x)')
    return True


# ---------------------------------------------------------------------------
# Retargeting comparison renderer (Mecanim / mjWeld / Mink vs FBX ground truth).
# ---------------------------------------------------------------------------
FBX_CACHE_DIR = Path('/tmp/fbx_ref_csv')
COLOR_FBX = COLOR_POLICY       # orange — FBX reference (the "truth")
COLOR_RETARGET = COLOR_REF     # blue   — retargeted skeleton

RETARGET_DISPLAY_NAMES = {
    'Mecanim':  'Unity Mecanim retarget',
    'mjWeld':   'Unity Puppet / mjWeld retarget',
    'Mink':     'MuJoCo Mink IK retarget',
}


def _latest_fbx_cache(skel: str, motion: str) -> Path | None:
    """Return the most recent 31.25 Hz FBX-bone CSV for (skel, motion).

    Produced by ``validation/compute_retargeting_error.py`` via
    ``validation/extract_fbx_bones.py``. Schema matches modular_agents REF
    CSVs (``REF_pos_<Bone>_{x,y,z}``), so ``_strip_prefix`` + ``_extract_pose_xy``
    work unchanged.
    """
    if not FBX_CACHE_DIR.exists():
        return None
    cands = sorted(FBX_CACHE_DIR.glob(f'{skel}_{motion}_*_fps03125.csv'))
    return cands[-1] if cands else None


def _load_fbx_csv(skel: str, motion: str) -> pd.DataFrame | None:
    p = _latest_fbx_cache(skel, motion)
    if p is None:
        print(f'  [FBX] no cached CSV for {skel}_{motion} at 31.25 Hz — '
              f'run validation/compute_retargeting_error.py to populate {FBX_CACHE_DIR}')
        return None
    return _strip_prefix(pd.read_csv(p))


def _load_puppet_phy(skel: str, motion: str) -> pd.DataFrame | None:
    base = RESULTS_DIR / 'modularAgents_Puppet'
    token = f'{skel}_PUPPET' if skel == 'MM' else f'{skel}_Puppet'
    phy_p, _ = _find_mod_pair(base, motion, token)
    if phy_p is None or f'_{skel}_' not in phy_p.name:
        return None
    return _strip_prefix(pd.read_csv(phy_p))


def _load_mink_ref(skel: str, motion: str) -> pd.DataFrame | None:
    """Mink retarget = the ``_mink_REF.csv`` shipped with a DM-{SKEL} run."""
    cat = f'DM-{skel}'
    exps = EXPERIMENTS.get(cat, [])
    motion_idx = MOTIONS.index(motion) if motion in MOTIONS else -1
    if motion_idx < 0 or motion_idx >= len(exps):
        return None
    exp_dir = RESULTS_DIR / exps[motion_idx]
    cands = sorted(exp_dir.glob(f'*WalkCycle{motion}_*_mink_REF.csv'))
    if not cands:
        # Some AMP/ADD runs only keep ``*_mink_smooth_REF.csv`` — fall back.
        cands = sorted(exp_dir.glob(f'*WalkCycle{motion}_*_mink_smooth_REF.csv'))
    if not cands:
        return None
    return _strip_prefix(pd.read_csv(cands[0]))


def _render_retargeting_video(skel: str, motion: str, row_h: int, out_name: str,
                              view: str = 'sagittal',
                              width: int | None = None) -> bool:
    fbx = _load_fbx_csv(skel, motion)
    if fbx is None:
        print(f'  retargeting: no FBX ref for {skel}-{motion}, skipping')
        return False

    # `_load_modular_pair` returns (phy, ref). The Mecanim *kinematic retarget*
    # we want is the REF (second element); the PHY is the modular-agents
    # DeepMimic physics policy output, which is not a retarget at all.
    _, mecanim_ref = _load_modular_pair(motion, 'ModAgents DM', skel)
    mjweld_phy = _load_puppet_phy(skel, motion)
    mink_ref = _load_mink_ref(skel, motion)

    rows: list[tuple[str, pd.DataFrame, pd.DataFrame]] = []
    # Convention: tuples are (label, phy, ref). Here 'phy' = retargeted
    # skeleton (blue), 'ref' = FBX ground truth (orange).
    if mecanim_ref is not None:
        rows.append(('Mecanim', mecanim_ref, fbx))
    else:
        print(f'  Mecanim: missing modular_agents DM REF for {skel}-{motion}')
    if mjweld_phy is not None:
        rows.append(('mjWeld', mjweld_phy, fbx))
    else:
        print(f'  mjWeld: missing Puppet PHY for {skel}-{motion}')
    if mink_ref is not None:
        rows.append(('Mink', mink_ref, fbx))
    else:
        print(f'  Mink: missing mink_REF for {skel}-{motion}')

    if not rows:
        print(f'  no retargeting rows for {out_name}')
        return False

    return _render_rows_video(
        methods=[], skel=skel, motion=motion, row_h=row_h, out_name=out_name,
        view=view, width=width,
        rows_override=rows,
        ref_color=COLOR_FBX, phy_color=COLOR_RETARGET,
        legend_phy_label='retarget', legend_ref_label='FBX ref',
        display_name_map=RETARGET_DISPLAY_NAMES,
    )


# ---------------------------------------------------------------------------
# Coronal (front-view) narrow-column renderer.
# ---------------------------------------------------------------------------
# Width = STACKED_ROW_HEIGHT so each row of the stack is a 384×384 square
# (same height as test_sagittal_MM-Angry_5row.mp4 → 1920 px total stack height).
# ``_trajectory_bounds(view='coronal')`` expands the lateral X bounds to match
# the Y span so the figure keeps its original aspect ratio (no stretching —
# the scene is cropped to square instead).
CORONAL_WIDTH = STACKED_ROW_HEIGHT  # 384 — each coronal subplot is square


def main():
    ll_methods = ['DReCon', 'ModAgents DM', 'DM', 'AMP', 'ADD']
    mm_methods = ['DReCon', 'ModAgents DM', 'DM', 'AMP', 'ADD']

    print(f'Rendering sagittal videos to: {OUTPUT_DIR}')
    print(f'  duration={DURATION:.1f}s, fps={FPS}, width={WIDTH}')

    for motion in MOTIONS:
        print(f'\n=== LL {motion} ===')
        _render_rows_video(ll_methods, 'LL', motion, STACKED_ROW_HEIGHT, f'sagittal_LL-{motion}.mp4')
        _render_rows_video(['DReCon'], 'LL', motion, SINGLE_ROW_HEIGHT, f'sagittal_DReCon-LL-{motion}.mp4')
        _render_rows_video(['ModAgents DM'], 'LL', motion, SINGLE_ROW_HEIGHT, f'sagittal_ModAgentsDM-LL-{motion}.mp4')
        _render_rows_video(['DM'], 'LL', motion, SINGLE_ROW_HEIGHT, f'sagittal_DM-LL-{motion}.mp4')
        _render_retargeting_video('LL', motion, STACKED_ROW_HEIGHT, f'retarget_LL-{motion}.mp4')
        _render_rows_video(ll_methods, 'LL', motion, STACKED_ROW_HEIGHT,
                           f'coronal_LL-{motion}.mp4', view='coronal', width=CORONAL_WIDTH,
                           draw_legend=False)

    for motion in MOTIONS:
        print(f'\n=== MM {motion} ===')
        _render_rows_video(mm_methods, 'MM', motion, STACKED_ROW_HEIGHT, f'sagittal_MM-{motion}.mp4')
        _render_retargeting_video('MM', motion, STACKED_ROW_HEIGHT, f'retarget_MM-{motion}.mp4')
        _render_rows_video(mm_methods, 'MM', motion, STACKED_ROW_HEIGHT,
                           f'coronal_MM-{motion}.mp4', view='coronal', width=CORONAL_WIDTH,
                           draw_legend=False)


if __name__ == '__main__':
    main()
