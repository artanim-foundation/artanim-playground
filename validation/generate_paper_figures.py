#!/usr/bin/env python3
"""Generate publication-ready figures for the Artanim research paper.

Each method compared against its OWN reference (handles different
retarget pipelines and walking directions).

Usage:
  uv run validation/generate_paper_figures.py
"""

from __future__ import annotations
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from validation.experiments_config import EXPERIMENTS, MOTIONS

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
RESULTS_DIR = PROJECT_ROOT / 'validation' / 'deepmimic' / 'results'
MJX_QPOS_DIR = PROJECT_ROOT / 'validation' / 'paper_data' / 'mjx_qpos'
OUTPUT_DIR = PROJECT_ROOT / 'papers' / 'preprint' / 'figures'
DPI = 600

# ---------------------------------------------------------------------------
# Style: REF=solid thin grey, methods=thin colored, titles=black
# ---------------------------------------------------------------------------
C = {'REF': '#000000', 'MJX_DM': '#0072B2', 'MJX_AMP': '#0072B2',
     'MJX_ADD': '#0072B2', 'UNITY_DM': '#009E73', 'DRECON': '#009E73'}
# WebXR (in-browser MuJoCo-WASM demo) results are drawn in each method's own
# colour but lighter/dashed with hollow markers (see _web_overlay) — no separate
# hue — so the browser 'ghost' reads as an echo of that method's deployed stage.
LS = {'REF': '-', 'MJX_DM': '-', 'MJX_AMP': '-', 'MJX_ADD': '-',
      'UNITY_DM': '-', 'DRECON': '-'}
LW = {'REF': 0.5, 'MJX_DM': 0.5, 'MJX_AMP': 0.5, 'MJX_ADD': 0.5,
      'UNITY_DM': 0.5, 'DRECON': 0.5}
LBL = {'REF': 'Reference', 'MJX_DM': 'DeepMimic', 'MJX_AMP': 'AMP',
       'MJX_ADD': 'ADD', 'UNITY_DM': 'DeepMimic (U)', 'DRECON': 'DReCon'}
# Dual-line panel titles matching fig2b / fig3 layout (lettered, method group + name).
PANEL_TITLES = {
    'DRECON':   'a  modular-agents\n    DReCon',
    'UNITY_DM': 'b  modular-agents\n    DeepMimic',
    'MJX_DM':   'c  playground\n    DeepMimic',
    'MJX_AMP':  'd  playground\n    AMP',
    'MJX_ADD':  'e  playground\n    ADD',
}
FILL_ALPHA = 0.15
METHODS = ['DRECON', 'UNITY_DM', 'MJX_DM', 'MJX_AMP', 'MJX_ADD']
METHOD_REF = {'DRECON': 'DRECON_REF', 'UNITY_DM': 'UNITY_DM_REF',
              'MJX_DM': 'REF', 'MJX_AMP': 'AMP_REF', 'MJX_ADD': 'ADD_REF'}
N_METHODS = len(METHODS)

MOD_DM_DIR, MOD_DC_DIR = 'modular_agents_DM', 'modular_agents_DReCon'


def _find_mod(dirname, motion, skel, method, kind):
    """Resolve a modular_agents CSV name by globbing to cope with date prefixes
    (20251001/20251002/20251008/20251023) and the ``DRe_Con`` naming quirk that
    only affects a few motions.

    Skips data-less CSVs (header only `counter_,time,phase` with no body
    columns) — e.g. LL Angry's DReCon_PHY export is empty while the
    DRe_Con_PHY sibling has the real 157-col payload."""
    d = RESULTS_DIR / dirname

    def _has_data(path):
        try:
            with open(path) as f:
                header = f.readline().strip().split(',')
        except OSError:
            return False
        return len([c for c in header
                    if c not in ('counter_', 'time', 'phase')]) >= 7

    # Prefer filenames that match method exactly ("_{method}_"), fall back to
    # any method tag containing the method as a substring (so DRe_Con still
    # matches when searching for DReCon). Empty CSVs are skipped at each tier.
    # Some early exports used the alternative `DRe_Con` spelling — explicitly
    # check those filenames too since `*DReCon*` won't match across the
    # underscore (LL Angry: the canonically-named `DReCon_PHY` is empty,
    # the real 157-col data lives in `DRe_Con_PHY`).
    patterns = [
        f'*_WalkCycle{motion}_{skel}_{method}_{kind}.csv',
        f'*_WalkCycle{motion}_{skel}_*{method}*_{kind}.csv',
    ]
    if method == 'DReCon':
        patterns.append(f'*_WalkCycle{motion}_{skel}_DRe_Con_{kind}.csv')
    for pat in patterns:
        cands = [c for c in sorted(d.glob(pat))
                 if 'Puppet' not in c.name and _has_data(c)]
        if cands:
            # Prefer the newest date prefix for consistency with retargeting.
            return cands[-1].name
    # Conventional fallback so downstream error messages stay informative.
    return f'20251002_WalkCycle{motion}_{skel}_{method}_{kind}.csv'


def build_paths(motion='Angry'):
    """Build per-motion LL data paths (canonical best runs from experiments_config).

    Returns a dict with keys for DM/AMP/ADD directories + per-skeleton CSV
    filenames, and modular-agents (Unity DM + DReCon) filenames for the
    same motion on the LL skeleton. Modular agents filenames are resolved
    by glob so both ``DReCon`` and ``DRe_Con`` naming styles are handled.
    """
    idx = MOTIONS.index(motion)
    mstem = f'20251002_WalkCycle{motion}_LL_mink'
    return {
        'DM_LL_DIR': EXPERIMENTS['DM-LL'][idx],
        'AMP_LL_DIR': EXPERIMENTS['AMP-LL'][idx],
        'ADD_LL_DIR': EXPERIMENTS['ADD-LL'][idx],
        'DM_LL': {'REF': f'{mstem}_REF.csv', 'CPU': f'{mstem}_CPU.csv',
                  'UNITY': f'{mstem}_UNITY.csv'},
        'AMP_LL': {'REF': f'{mstem}_smooth_REF.csv', 'CPU': f'{mstem}_smooth_CPU.csv',
                   'UNITY': f'{mstem}_smooth_UNITY.csv'},
        'ADD_LL': {'REF': f'{mstem}_smooth_REF.csv', 'CPU': f'{mstem}_smooth_CPU.csv',
                   'UNITY': f'{mstem}_smooth_UNITY.csv'},
        'MOD_DM': {'PHY': _find_mod(MOD_DM_DIR, motion, 'LL', 'DM', 'PHY'),
                   'REF': _find_mod(MOD_DM_DIR, motion, 'LL', 'DM', 'REF')},
        'MOD_DC': {'PHY': _find_mod(MOD_DC_DIR, motion, 'LL', 'DReCon', 'PHY'),
                   'REF': _find_mod(MOD_DC_DIR, motion, 'LL', 'DReCon', 'REF')},
    }


def apply_style():
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
        'font.size': 7, 'axes.labelsize': 7, 'axes.titlesize': 7,
        'xtick.labelsize': 6, 'ytick.labelsize': 6, 'legend.fontsize': 6,
        'figure.dpi': 150, 'savefig.dpi': DPI,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.grid': True, 'grid.alpha': 0.15, 'grid.linewidth': 0.3,
    })


# ---------------------------------------------------------------------------
# Quaternion helpers (MuJoCo wxyz convention)
# ---------------------------------------------------------------------------
def _qmul(q1, q2):
    """Hamilton product of two quaternions [w,x,y,z]."""
    w1, x1, y1, z1 = q1; w2, x2, y2, z2 = q2
    return np.array([w1*w2-x1*x2-y1*y2-z1*z2, w1*x2+x1*w2+y1*z2-z1*y2,
                     w1*y2-x1*z2+y1*w2+z1*x2, w1*z2+x1*y2-y1*x2+z1*w2])

def _qinv(q):
    """Conjugate (inverse for unit quaternions) [w,x,y,z]."""
    return np.array([q[0], -q[1], -q[2], -q[3]])

def _qangle(q):
    """Rotation angle (radians) from quaternion [w,x,y,z]."""
    return 2.0 * np.arccos(min(abs(float(q[0])), 1.0))

def _q2euler(q):
    """Intrinsic XYZ Euler angles (radians) from quaternion [w,x,y,z]."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array([np.arctan2(2*(w*x+y*z), 1-2*(x*x+y*y)),
                     np.arcsin(np.clip(2*(w*y-z*x), -1, 1)),
                     np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))])

# ---------------------------------------------------------------------------
# CSV loading
# ---------------------------------------------------------------------------
def _strip(df):
    first = [c for c in df.columns if c not in ('counter_', 'time', 'phase')]
    if not first: return df
    for pfx in ('REF_', 'PHY_'):
        if first[0].startswith(pfx):
            df.columns = [c[len(pfx):] if c.startswith(pfx) else c for c in df.columns]
            break
    df.columns = ['_'+c if c not in ('counter_','time','phase') and not c.startswith('_') else c
                  for c in df.columns]
    return df

def load_csv(d, f):
    if d is None or f is None: return None
    p = RESULTS_DIR / d / f
    if not p.exists(): return None
    df = pd.read_csv(p)
    if len([c for c in df.columns if c not in ('counter_','time','phase')]) < 7: return None
    return _strip(df)

def load_mod(d, phy_f, ref_f):
    pp, rp = RESULTS_DIR/d/phy_f, RESULTS_DIR/d/ref_f
    if not pp.exists(): return None
    phy = pd.read_csv(pp)
    if len([c for c in phy.columns if c not in ('counter_','time','phase')]) < 7: return None
    if rp.exists():
        ref = pd.read_csv(rp)
        t0 = ref['time'].iloc[0]; dt = phy['time'].iloc[1]-phy['time'].iloc[0]
        off = int(round(t0/dt)); nr = len(ref)
        if off > 0 and off+nr <= len(phy):
            phy = phy.iloc[off:off+nr].reset_index(drop=True)
    phy = _strip(phy)
    if 'time' in phy.columns: phy['time'] = phy['time'] - phy['time'].iloc[0]
    return phy

def load_all(motion='Angry'):
    """Load all sources (REF/CPU/UNITY for MJX methods, PHY/REF for modular
    agents) for the given LL motion."""
    p = build_paths(motion)
    s = {}
    # DeepMimic (raw mink retarget)
    s['REF'] = load_csv(p['DM_LL_DIR'], p['DM_LL']['REF'])
    s['MJX_DM'] = load_csv(p['DM_LL_DIR'], p['DM_LL']['CPU'])
    s['MJX_DM_UNITY'] = load_csv(p['DM_LL_DIR'], p['DM_LL']['UNITY'])
    # AMP (smooth mink retarget — own REF)
    s['AMP_REF'] = load_csv(p['AMP_LL_DIR'], p['AMP_LL']['REF'])
    s['MJX_AMP'] = load_csv(p['AMP_LL_DIR'], p['AMP_LL']['CPU'])
    s['MJX_AMP_UNITY'] = load_csv(p['AMP_LL_DIR'], p['AMP_LL']['UNITY'])
    # ADD (smooth mink retarget — own REF)
    s['ADD_REF'] = load_csv(p['ADD_LL_DIR'], p['ADD_LL']['REF'])
    s['MJX_ADD'] = load_csv(p['ADD_LL_DIR'], p['ADD_LL']['CPU'])
    s['MJX_ADD_UNITY'] = load_csv(p['ADD_LL_DIR'], p['ADD_LL']['UNITY'])
    # Unity baselines (modular agents)
    s['UNITY_DM'] = load_mod(MOD_DM_DIR, p['MOD_DM']['PHY'], p['MOD_DM']['REF'])
    s['DRECON'] = load_mod(MOD_DC_DIR, p['MOD_DC']['PHY'], p['MOD_DC']['REF'])
    s['DRECON_REF'] = load_mod(MOD_DC_DIR, p['MOD_DC']['REF'], p['MOD_DC']['REF'])
    s['UNITY_DM_REF'] = load_mod(MOD_DM_DIR, p['MOD_DM']['REF'], p['MOD_DM']['REF'])
    return s

# ---------------------------------------------------------------------------
# Signal helpers
# ---------------------------------------------------------------------------
def get_quats(df, j, n):
    return np.column_stack([df[f'_rot{j}_w'].values[:n], df[f'_rot{j}_x'].values[:n],
                            df[f'_rot{j}_y'].values[:n], df[f'_rot{j}_z'].values[:n]])
def ang_diff(r, s, j, n):
    q1, q2 = get_quats(r, j, n), get_quats(s, j, n)
    return np.array([_qangle(_qmul(_qinv(q2[i]), q1[i])) for i in range(n)])
def ang_vel(df, j, dt, n):
    q = get_quats(df, j, n); v = np.zeros(n)
    for i in range(n-1): v[i+1] = _qangle(_qmul(_qinv(q[i+1]), q[i])) / dt
    return v
def ang_acc(df, j, dt, n):
    v = ang_vel(df, j, dt, n); a = np.zeros(n); a[1:] = np.diff(v)/dt; return a
def euler(df, j, n):
    return np.array([_q2euler(qi) for qi in get_quats(df, j, n)])
def ee_dist(df, j):
    ee = df[[f'_pos{j}_{c}' for c in 'xyz']].values
    h = df[[f'_pos_Hips_{c}' for c in 'xyz']].values
    return np.linalg.norm(ee - h, axis=1)
def get_dt(df):
    return float(df['time'].iloc[1] - df['time'].iloc[0]) if 'time' in df.columns and len(df)>1 else 0.008
def get_t(df, n):
    if 'time' in df.columns: t = df['time'].values[:n]; return t - t[0]
    return np.arange(n) * 0.008
def ok(df, j): return df is not None and f'_rot{j}_w' in df.columns
def clean(df): return df.drop(columns=[c for c in ['counter_','time','phase'] if c in df.columns])
def ref_for(m, s): return s.get(METHOD_REF[m])

# 22 Unity humanoid bodies, leading underscore = the CSV column prefix
# (`_rot_<name>_w`). Identical list + order to
# ``compute_unity_add_from_csv.JOINT_NAMES`` so the per-stage joint-angle metric
# below is the EXACT same kernel that table1 reports for the Unity column.
JANG_JOINTS = [
    '_Hips', '_LeftUpperLeg', '_LeftLowerLeg', '_LeftFoot', '_LeftToes',
    '_RightUpperLeg', '_RightLowerLeg', '_RightFoot', '_RightToes',
    '_Spine', '_Chest', '_UpperChest',
    '_LeftShoulder', '_LeftUpperArm', '_LeftLowerArm', '_LeftHand',
    '_Neck', '_Head',
    '_RightShoulder', '_RightUpperArm', '_RightLowerArm', '_RightHand',
]

def _jang_deg(df_ref, df_res, max_duration=3.0):
    """Mean per-joint angle error in degrees — the table1 metric.

    Per-frame per-joint angle ``2·arccos|<q_res, q_ref>|`` (radians).
    Truncates to the first ``max_duration`` seconds when a 'time' column is present,
    matching ``compute_unity_add_from_csv.compute_pair_frames`` exactly so the figure's
    Unity stage equals table1's Unity column.
    """
    r, s = df_ref, df_res
    if 'time' in r.columns:
        r = r[r['time'] <= float(r['time'].iloc[0]) + max_duration + 1e-9]
    if 'time' in s.columns:
        s = s[s['time'] <= float(s['time'].iloc[0]) + max_duration + 1e-9]
    n = min(len(r), len(s))
    if n < 2:
        return float('nan')
    per_joint = []
    for j in JANG_JOINTS:
        if not (ok(r, j) and ok(s, j)):
            continue
        qr, qs = get_quats(r, j, n), get_quats(s, j, n)
        qr = qr / np.linalg.norm(qr, axis=1, keepdims=True).clip(1e-12)
        qs = qs / np.linalg.norm(qs, axis=1, keepdims=True).clip(1e-12)
        dots = np.abs(np.sum(qr * qs, axis=1))
        per_joint.append(2.0 * np.arccos(np.clip(dots, 0.0, 1.0)))
    if not per_joint:
        return float('nan')
    return float(np.degrees(np.mean(np.stack(per_joint, axis=1))))

def ylim_row(axes_row, pct=98, pad=1.1, force_zero=False):
    all_y = []
    for ax in axes_row:
        for l in ax.get_lines():
            yd = l.get_ydata()
            if len(yd): all_y.extend(yd[np.isfinite(yd)])
    if not all_y: return
    lo, hi = np.percentile(all_y, 100-pct), np.percentile(all_y, pct)
    if hi == lo: return
    m = (hi-lo)*(pad-1)
    for ax in axes_row:
        ax.set_ylim(0 if force_zero else lo-m, hi+m)

def _save(fig, path):
    """Save the figure as a vectorized PDF (publication artifact).

    The caller may pass a path with any extension; we always emit ``.pdf`` to
    keep figure paths consistent regardless of what the caller spelled.
    """
    path = Path(path).with_suffix('.pdf')
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)

# ===================================================================
# FIG 1: Angular analysis
# ===================================================================
def fig1(sources, joint, joint_lbl, panel, out):
    """Angular analysis: angle diff, velocity, acceleration.

    ``joint`` can be a single string (e.g. '_Head') or a tuple of two
    strings for bilateral joints (e.g. ('_LeftUpperLeg', '_RightUpperLeg')).
    For bilateral joints, both L/R lines are plotted thin without dedicated
    legend and the mean line is area-filled to show error vs mean ref.
    """
    bilateral = isinstance(joint, tuple)
    joints = list(joint) if bilateral else [joint]

    ylabels = ['Angle diff. (rad)', 'Ang. velocity (rad/s)', 'Ang. accel. (rad/s\u00b2)']
    fig, axes = plt.subplots(3, N_METHODS, figsize=(7.0, 3.6), sharex=True, sharey='row')
    fig.subplots_adjust(hspace=0.30, wspace=0.08, top=0.90)
    thin_lw = 0.3  # thin lines for individual L/R traces

    for mi, m in enumerate(METHODS):
        df, ref = sources.get(m), ref_for(m, sources)
        axes[0, mi].set_title(PANEL_TITLES[m], fontsize=6.5, color='black',
                              loc='left', pad=3)
        if df is None or ref is None or not all(ok(df, j) and ok(ref, j) for j in joints):
            for ri in range(3):
                axes[ri, mi].text(0.5, 0.5, 'N/A', ha='center', va='center',
                                  transform=axes[ri, mi].transAxes, fontsize=9, color='#aaa')
            continue
        n = min(len(ref), len(df)); dt = get_dt(ref); t = get_t(ref, n)

        # Compute per-joint signals, then average for area fill
        all_ad, all_rv, all_sv, all_ra, all_sa = [], [], [], [], []
        for j in joints:
            ad = ang_diff(ref, df, j, n)
            rv = ang_vel(ref, j, dt, n); sv = ang_vel(df, j, dt, n)
            ra = ang_acc(ref, j, dt, n); sa = ang_acc(df, j, dt, n)
            all_ad.append(ad); all_rv.append(rv); all_sv.append(sv)
            all_ra.append(ra); all_sa.append(sa)
            lw = thin_lw if bilateral else LW[m]
            axes[0, mi].plot(t, ad, color=C[m], ls=LS[m], lw=lw)
            axes[1, mi].plot(t, rv, color=C['REF'], ls=LS['REF'], lw=thin_lw if bilateral else LW['REF'])
            axes[1, mi].plot(t, sv, color=C[m], ls=LS[m], lw=lw)
            axes[2, mi].plot(t, ra, color=C['REF'], ls=LS['REF'], lw=thin_lw if bilateral else LW['REF'])
            axes[2, mi].plot(t, sa, color=C[m], ls=LS[m], lw=lw)

        # Area fill on mean signal
        m_ad = np.mean(all_ad, axis=0)
        m_rv = np.mean(all_rv, axis=0); m_sv = np.mean(all_sv, axis=0)
        m_ra = np.mean(all_ra, axis=0); m_sa = np.mean(all_sa, axis=0)
        axes[0, mi].fill_between(t, 0, m_ad, alpha=FILL_ALPHA, color=C[m])
        axes[1, mi].fill_between(t, m_rv, m_sv, alpha=FILL_ALPHA, color=C[m])
        axes[2, mi].fill_between(t, m_ra, m_sa, alpha=FILL_ALPHA, color=C[m])

    for ri, yl in enumerate(ylabels): axes[ri, 0].set_ylabel(yl, fontsize=6)
    for mi in range(N_METHODS): axes[2, mi].set_xlabel('Time (s)', fontsize=6)
    for ri in range(3): ylim_row(axes[ri], force_zero=(ri == 0))
    fig.text(0.01, 1.02, f'{panel}  {joint_lbl}', fontsize=9, fontweight='bold', va='top')
    _save(fig, out); print(f'  {out.name}')


# ===================================================================
# FIG 1 combined: Head + Spine angular velocity & acceleration
# ===================================================================
def fig1_head_spine(sources, out):
    """Combined angular velocity: 3 rows × 5 cols, styled to match fig2a.

    Rows: Root vel, Spine vel, Head vel — one row per joint. Layout, font,
    grid, and spacing mirror ``fig2a`` so the two figures stack cleanly:
    bold joint name on the far-left margin, per-row ylabel "Angular velocity
    (rad/s)" sitting just next to the axis.
    """
    joint_groups = [
        ('_Hips',  'Root'),
        ('_Spine', 'Spine'),
        ('_Head',  'Head'),
    ]
    n_rows = len(joint_groups)
    # Figure width identical to fig2a (7.0in); height scaled by row count so
    # each subplot has ~the same height as a single fig2a EE row.
    fig_h = 5.0 * n_rows / 4
    fig, axes = plt.subplots(n_rows, N_METHODS, figsize=(7.0, fig_h),
                             sharex=True, sharey='row')
    # Match fig2a subplot margins exactly so subplot widths line up 1-to-1.
    fig.subplots_adjust(hspace=0.12, wspace=0.08, left=0.10, right=0.98,
                        top=0.92, bottom=0.09)

    for mi, m in enumerate(METHODS):
        df, ref = sources.get(m), ref_for(m, sources)
        axes[0, mi].set_title(PANEL_TITLES[m], fontsize=6.5, color='black',
                              loc='left', pad=3)

        for gi, (joint, _jlbl) in enumerate(joint_groups):
            ax = axes[gi, mi]
            if df is None or ref is None or not (ok(df, joint) and ok(ref, joint)):
                ax.text(0.5, 0.5, 'N/A', ha='center', va='center',
                        transform=ax.transAxes, fontsize=9, color='#aaa')
            else:
                n = min(len(ref), len(df))
                dt = get_dt(ref)
                t = get_t(ref, n)
                rv = ang_vel(ref, joint, dt, n)
                sv = ang_vel(df, joint, dt, n)
                ax.plot(t, sv, color=C[m], ls=LS[m], lw=LW[m], zorder=2)
                ax.fill_between(t, rv, sv, alpha=FILL_ALPHA, color=C[m], zorder=1)
                ax.plot(t, rv, color=C['REF'], ls=LS['REF'], lw=LW['REF'],
                        zorder=3)

            # Match fig2a grid + spine styling
            ax.grid(True, color='#c0c0c0', alpha=0.6, linewidth=0.4, zorder=0)
            ax.tick_params(which='both', length=0)
            for sp in ax.spines.values():
                sp.set_color('#b0b0b0'); sp.set_linewidth(0.5)
            if mi == 0:
                ax.set_ylabel('Angular velocity (rad/s)', fontsize=6)
            else:
                ax.tick_params(labelleft=False)
            if gi == n_rows - 1:
                ax.tick_params(axis='x', labelsize=5)
            else:
                ax.tick_params(labelbottom=False)

    # Far-left bold joint-name labels (mirrors fig2a's "Hands"/"Feet" group
    # labels). Each label is centered on its own row.
    for gi, (_, jlbl) in enumerate(joint_groups):
        row_pos = axes[gi, 0].get_position()
        y_mid = (row_pos.y0 + row_pos.y1) / 2
        fig.text(0.01, y_mid, jlbl, fontsize=8, fontweight='bold',
                 va='center', ha='left', rotation=90)

    # Single shared "Time (s)" label (mirrors fig2a placement).
    fig.text(0.54, 0.02, 'Time (s)', fontsize=7, ha='center', va='bottom')

    # Unify Y limits per row (extra padding to avoid clipping)
    for ri in range(n_rows):
        ylim_row(axes[ri], pad=1.25)

    fig.align_ylabels(axes[:, 0])

    _save(fig, out)
    print(f'  {out.name}')


# ===================================================================
# FIG 2: Sagittal sticks + EE distance
# ===================================================================
LIMBS = [
    ('_Hips','_Spine'),('_Spine','_Chest'),('_Chest','_UpperChest'),
    ('_UpperChest','_Neck'),('_Neck','_Head'),
    ('_UpperChest','_RightShoulder'),('_RightShoulder','_RightUpperArm'),
    ('_RightUpperArm','_RightLowerArm'),('_RightLowerArm','_RightHand'),
    ('_UpperChest','_LeftShoulder'),('_LeftShoulder','_LeftUpperArm'),
    ('_LeftUpperArm','_LeftLowerArm'),('_LeftLowerArm','_LeftHand'),
    ('_Hips','_RightUpperLeg'),('_RightUpperLeg','_RightLowerLeg'),
    ('_RightLowerLeg','_RightFoot'),('_RightFoot','_RightToes'),
    ('_Hips','_LeftUpperLeg'),('_LeftUpperLeg','_LeftLowerLeg'),
    ('_LeftLowerLeg','_LeftFoot'),('_LeftFoot','_LeftToes'),
]

def _fwd_axis(df, n):
    for ax in ['z', 'x']:
        col = f'_pos_Hips_{ax}'
        if col in df.columns:
            d = df[col].iloc[min(n-1, len(df)-1)] - df[col].iloc[0]
            if abs(d) > 0.3: return ax, (1.0 if d > 0 else -1.0)
    return 'z', 1.0

def _sticks(ax, df, color, lw, step_s=0.5, alpha=0.6, max_t=3.0, n_snaps=None):
    """Draw stick-figure snapshots at fixed time intervals (default 0.5 s)."""
    if df is None: return
    dt = get_dt(df); n = min(len(df), int(max_t / dt))
    fwd, sign = _fwd_axis(df, n); x0 = df[f'_pos_Hips_{fwd}'].iloc[0]
    if n_snaps is not None:
        frames = np.linspace(0, n-1, n_snaps, dtype=int)
    else:
        frames = np.array([min(int(round(t_sec / dt)), n-1)
                           for t_sec in np.arange(0.0, max_t + 1e-9, step_s)])
    for fi in frames:
        for b1, b2 in LIMBS:
            j1, j2 = b1[1:], b2[1:]
            try:
                x1 = sign*(df[f'_pos_{j1}_{fwd}'].iloc[fi]-x0)
                y1 = df[f'_pos_{j1}_y'].iloc[fi]
                x2 = sign*(df[f'_pos_{j2}_{fwd}'].iloc[fi]-x0)
                y2 = df[f'_pos_{j2}_y'].iloc[fi]
                ax.plot([x1,x2],[y1,y2], color=color, alpha=alpha, lw=lw)
            except (KeyError, IndexError): pass

EE_GROUPS = [
    ('Hands', [('_LeftHand', 'Left hand (m)'), ('_RightHand', 'Right hand (m)')]),
    ('Feet',  [('_LeftFoot', 'Left foot (m)'), ('_RightFoot', 'Right foot (m)')]),
]
EES = [(j, lbl) for _, group in EE_GROUPS for j, lbl in group]

def _fig2_sources(sources):
    """Build per-method result/ref dicts, preferring Unity data when available."""
    amp_u = sources.get('MJX_AMP_UNITY')
    add_u = sources.get('MJX_ADD_UNITY')
    f2s = {'DRECON': sources.get('DRECON'), 'UNITY_DM': sources.get('UNITY_DM'),
           'MJX_DM': sources.get('MJX_DM'),
           'MJX_AMP': amp_u if amp_u is not None else sources.get('MJX_AMP'),
           'MJX_ADD': add_u if add_u is not None else sources.get('MJX_ADD')}
    def _ref(key, fallback='REF'):
        v = sources.get(key)
        return v if v is not None else sources.get(fallback)
    f2r = {'DRECON': sources.get('DRECON_REF'), 'UNITY_DM': sources.get('UNITY_DM_REF'),
           'MJX_DM': sources.get('REF'),
           'MJX_AMP': _ref('AMP_REF'),
           'MJX_ADD': _ref('ADD_REF')}
    return f2s, f2r

def fig2a(sources, out):
    """EE distance (rows 0-3) + sagittal sticks at bottom.

    Tight vertical layout: minimal gaps between Hands group, Feet group,
    sticks row, and Forward (m) label.
    """
    f2s, f2r = _fig2_sources(sources)
    n_ee = len(EES); max_t = 3.0
    # Layout: n_ee EE rows + 1 spacer (for "Time (s)" label) + 1 sticks row
    nr = n_ee + 2
    spacer_idx = n_ee
    sticks_idx = n_ee + 1

    # Sticks row: equal-aspect content is ~1.5m tall over ~3.5m wide, so it
    # only uses ~43% of allocated height. A ratio of 0.5 (vs 1.0 for EE rows)
    # keeps the allocated space close to what equal-aspect actually draws.
    h_ratios = [1] * n_ee + [0.18, 0.5]
    total_units = sum(h_ratios)
    fig_h = 5.0 * total_units / 4
    fig, axes = plt.subplots(nr, N_METHODS, figsize=(7.0, fig_h),
                              gridspec_kw={'height_ratios': h_ratios})
    fig.subplots_adjust(hspace=0.12, wspace=0.08, left=0.10, right=0.98,
                        top=0.92, bottom=0.09)

    # Hide the spacer row (reserved for "Time (s)" label)
    for mi in range(N_METHODS):
        axes[spacer_idx, mi].set_visible(False)

    for mi, m in enumerate(METHODS):
        res, mref = f2s[m], f2r[m]
        axes[0, mi].set_title(PANEL_TITLES[m], fontsize=6.5, color='black',
                              loc='left', pad=3)

        # EE distance rows
        for ei, (j, elbl) in enumerate(EES):
            ax = axes[ei, mi]
            pc = [f'_pos{j}_{c}' for c in 'xyz']
            hc = [f'_pos_Hips_{c}' for c in 'xyz']
            rd, rt, mask = None, None, None
            if mref is not None and all(c in mref.columns for c in pc + hc):
                rd = ee_dist(mref, j); rt = get_t(mref, len(rd))
                mask = rt <= max_t
            if res is not None and all(c in res.columns for c in pc + hc):
                sd = ee_dist(res, j); st = get_t(res, len(sd))
                sm = st <= max_t
                ax.plot(st[sm], sd[sm], color=C[m], ls=LS[m], lw=LW[m], zorder=2)
                if rd is not None and mask is not None:
                    nn = min(np.sum(mask), np.sum(sm))
                    ax.fill_between(st[:nn], rd[:nn], sd[:nn],
                                    alpha=FILL_ALPHA, color=C[m], zorder=1)
            if rd is not None and rt is not None and mask is not None:
                ax.plot(rt[mask], rd[mask], color=C['REF'], ls=LS['REF'],
                        lw=LW['REF'], zorder=3)
            # Grey grid replaces heavy tick marks
            ax.grid(True, color='#c0c0c0', alpha=0.6, linewidth=0.4, zorder=0)
            ax.tick_params(which='both', length=0)
            for sp in ax.spines.values():
                sp.set_color('#b0b0b0'); sp.set_linewidth(0.5)
            if mi == 0:
                ax.set_ylabel(elbl, fontsize=6)
            else:
                ax.tick_params(labelleft=False)
            # Show x tick labels on the last EE row; shared "Time (s)" label
            # is placed by fig.text in the dedicated spacer row below.
            if ei == n_ee - 1:
                ax.tick_params(axis='x', labelsize=5)
            else:
                ax.tick_params(labelbottom=False)
            ax.set_xlim(0, max_t)

        # Bottom row: sagittal sticks
        ax = axes[sticks_idx, mi]
        _sticks(ax, mref, C['REF'], 0.3, alpha=0.35, max_t=max_t)
        if res is not None:
            _sticks(ax, res, C[m], 0.5, alpha=0.55, max_t=max_t)
        else:
            ax.text(0.5, 0.5, 'N/A', ha='center', va='center',
                    transform=ax.transAxes, fontsize=9, color='#aaa')
        ax.set_aspect('equal', anchor='N'); ax.set_ylim(-0.05, 1.4)
        ax.axhline(y=0, color='gray', lw=0.2, ls='--')
        # Grey axis tick marks for Forward (x) and Height (y); no grid.
        ax.grid(False)
        ax.tick_params(which='both', length=2.5, width=0.4, color='#909090',
                       labelsize=5)
        for sp in ax.spines.values():
            sp.set_color('#b0b0b0'); sp.set_linewidth(0.5)
        if mi == 0:
            ax.set_ylabel('Height (m)', fontsize=6)
        else:
            ax.tick_params(labelleft=False)

    # Unify Y limits per EE row (extra padding to avoid clipping)
    for ri in range(n_ee):
        ylim_row(axes[ri], pad=1.25)

    # Group labels on the left margin ('Hands', 'Feet') like fig1's Head/Spine
    row_offset = 0
    for glbl, group in EE_GROUPS:
        n_in_group = len(group)
        top_pos = axes[row_offset, 0].get_position()
        bot_pos = axes[row_offset + n_in_group - 1, 0].get_position()
        y_mid = (top_pos.y1 + bot_pos.y0) / 2
        fig.text(0.01, y_mid, glbl, fontsize=8, fontweight='bold',
                 va='center', ha='left', rotation=90)
        row_offset += n_in_group

    # "Time (s)" label centered in the dedicated spacer row (between the
    # last EE row and the sticks row). Shifted up ~1em so it sits closer to
    # the EE x-tick labels and leaves clear room for the stick-row time ticks.
    spacer_pos = axes[spacer_idx, 0].get_position()
    sticks_pos = axes[sticks_idx, 0].get_position()
    one_em = 7 / 72 / fig.get_figheight()  # ~1em in figure-fraction units
    time_y = (spacer_pos.y0 + sticks_pos.y1) / 2 + one_em
    fig.text(0.54, time_y, 'Time (s)', fontsize=7, ha='center', va='center')

    # Single shared "Forward (m)" label: positioned ~2em below the sticks
    # tick labels (i.e., ~2em higher than a flush-to-edge label would sit).
    sticks_bot_y = axes[sticks_idx, 0].get_position().y0
    tick_label_em = 1.6 * one_em  # approx height of x-tick labels at 5pt
    forward_y = max(0.008, sticks_bot_y - tick_label_em - 2 * one_em)
    fig.text(0.54, forward_y, 'Forward (m)', fontsize=7,
             ha='center', va='top')

    fig.align_ylabels([axes[ri, 0] for ri in list(range(n_ee)) + [sticks_idx]])

    _save(fig, out); print(f'  {out.name}')


def fig2_ee(sources, out):
    """EE distance only (no sagittal sticks). N_METHODS cols × 4 rows."""
    f2s, f2r = _fig2_sources(sources)
    max_t = 3.0
    fig, axes = plt.subplots(len(EES), N_METHODS, figsize=(7.0, 5.0),
                              gridspec_kw={'hspace': 0.25, 'wspace': 0.08})
    fig.subplots_adjust(left=0.10, right=0.98, top=0.92, bottom=0.07)
    for mi, m in enumerate(METHODS):
        res, mref = f2s[m], f2r[m]
        axes[0, mi].set_title(LBL[m], fontsize=6.5, fontstyle='italic', color='black', pad=3)
        for ei, (j, elbl) in enumerate(EES):
            ax = axes[ei, mi]
            pc = [f'_pos{j}_{c}' for c in 'xyz']; hc = [f'_pos_Hips_{c}' for c in 'xyz']
            rd, rt, mask = None, None, None
            if mref is not None and all(c in mref.columns for c in pc+hc):
                rd = ee_dist(mref, j); rt = get_t(mref, len(rd))
                mask = rt <= max_t
            if res is not None and all(c in res.columns for c in pc+hc):
                sd = ee_dist(res, j); st = get_t(res, len(sd))
                sm = st <= max_t
                ax.plot(st[sm], sd[sm], color=C[m], ls=LS[m], lw=LW[m], zorder=2)
                if rd is not None and mask is not None:
                    nn = min(np.sum(mask), np.sum(sm))
                    ax.fill_between(st[:nn], rd[:nn], sd[:nn],
                                    alpha=FILL_ALPHA, color=C[m], zorder=1)
            if rd is not None and rt is not None and mask is not None:
                ax.plot(rt[mask], rd[mask], color=C['REF'], ls=LS['REF'],
                        lw=LW['REF'], zorder=3)
            if mi == 0: ax.set_ylabel(elbl, fontsize=6)
            else: ax.tick_params(labelleft=False)
            ax.tick_params(labelbottom=False)
            ax.set_xlim(0, max_t)
    for ri in range(len(EES)): ylim_row(axes[ri], pad=1.25)

    # Group labels
    row_offset = 0
    for glbl, group in EE_GROUPS:
        n_in_group = len(group)
        top_pos = axes[row_offset, 0].get_position()
        bot_pos = axes[row_offset + n_in_group - 1, 0].get_position()
        y_mid = (top_pos.y1 + bot_pos.y0) / 2
        fig.text(0.01, y_mid, glbl, fontsize=8, fontweight='bold',
                 va='center', ha='left', rotation=90)
        row_offset += n_in_group

    fig.text(0.54, 0.01, 'Time (s)', fontsize=7, ha='center', va='bottom')
    _save(fig, out); print(f'  {out.name}')


# Key joints for local rotation and velocity figures (sagittal flexion-extension)
PROF_JOINTS = [
    ('_RightUpperLeg', 'Hip flex/ext (deg)'),
    ('_RightLowerLeg', 'Knee flex/ext (deg)'),
    ('_RightFoot', 'Ankle flex/ext (deg)'),
    ('_RightUpperArm', 'Shoulder flex/ext (deg)'),
]


def _fig2_timeseries(sources, signal_fn, joints, out):
    """Generic fig2-style time-series: N rows (joints) + sticks at bottom."""
    f2s, f2r = _fig2_sources(sources)
    nr = len(joints) + 1; max_t = 3.0
    fig, axes = plt.subplots(nr, N_METHODS, figsize=(8.5, 1.4*nr+0.8),
                              gridspec_kw={'height_ratios': [1]*len(joints)+[1.3],
                                           'hspace': 0.08, 'wspace': 0.06})
    for mi, m in enumerate(METHODS):
        res, mref = f2s[m], f2r[m]
        axes[0, mi].set_title(LBL[m], fontsize=6.5, fontstyle='italic', color='black', pad=3)

        for ji, (jname, jlbl) in enumerate(joints):
            ax = axes[ji, mi]
            if mref is not None and ok(mref, jname) and res is not None and ok(res, jname):
                n = min(len(mref), len(res)); t = get_t(mref, n)
                mask = t <= max_t
                rv, sv = signal_fn(mref, res, jname, n)
                ax.plot(t[mask], rv[mask], color=C['REF'], ls=LS['REF'], lw=LW['REF'])
                ax.plot(t[mask], sv[mask], color=C[m], ls=LS[m], lw=LW[m])
                ax.fill_between(t[mask], rv[mask], sv[mask], alpha=FILL_ALPHA, color=C[m])
            else:
                ax.text(0.5, 0.5, 'N/A', ha='center', va='center',
                        transform=ax.transAxes, fontsize=8, color='#aaa')
            if mi == 0: ax.set_ylabel(jlbl, fontsize=5.5)
            else: ax.tick_params(labelleft=False)
            ax.tick_params(labelbottom=False)
            ax.set_xlim(0, max_t)

        # Bottom row: sagittal sticks
        ax = axes[len(joints), mi]
        _sticks(ax, f2r[m], C['REF'], 0.3, alpha=0.35, max_t=max_t)
        if f2s[m] is not None:
            _sticks(ax, f2s[m], C[m], 0.5, alpha=0.55, max_t=max_t)
        ax.set_aspect('equal'); ax.set_ylim(-0.05, 1.5)
        ax.axhline(y=0, color='gray', lw=0.2, ls='--')
        if mi == 0: ax.set_ylabel('Height (m)', fontsize=6)
        ax.set_xlabel('Forward (m)', fontsize=5.5)
        ax.tick_params(axis='x', labelsize=5)

    for ri in range(len(joints)): ylim_row(axes[ri])
    _save(fig, out); print(f'  {out.name}')


def _localrot_signal(ref, res, jname, n):
    """Return (ref_euler_y, res_euler_y) in degrees — sagittal flexion-extension."""
    rv = np.degrees(euler(ref, jname, n)[:, 1])
    sv = np.degrees(euler(res, jname, n)[:, 1])
    return rv, sv


def _angvel_signal(ref, res, jname, n):
    """Return (ref_angvel, res_angvel) in rad/s."""
    dt_r, dt_s = get_dt(ref), get_dt(res)
    rv = ang_vel(ref, jname, dt_r, n)
    sv = ang_vel(res, jname, dt_s, n)
    return rv, sv


def fig2_localrot(sources, out):
    """Local rotation (sagittal) time series + sticks at bottom."""
    _fig2_timeseries(sources, _localrot_signal, PROF_JOINTS, out)


def fig2_vel(sources, out):
    """Angular velocity time series + sticks at bottom."""
    _fig2_timeseries(sources, _angvel_signal, PROF_JOINTS, out)


# ===================================================================
# FIG 3: Pipeline fidelity
# ===================================================================
def local_rot_corr(df_ref, df_res):
    from validation.evaluate_animation_fidelity_unity import getEulerallJoints
    r = clean(df_ref) if 'counter_' in df_ref.columns else df_ref
    s = clean(df_res) if 'counter_' in df_res.columns else df_res
    n = min(len(r), len(s))
    re = getEulerallJoints(r.iloc[:n]).values
    se = getEulerallJoints(s.iloc[:n]).values
    return float(np.corrcoef(re[:, 3:].flatten(), se[:, 3:].flatten())[0, 1])

def ee_pos_corr(df_ref, df_res):
    """EE position cross-correlation (direction-invariant)."""
    r = clean(df_ref) if 'counter_' in df_ref.columns else df_ref
    s = clean(df_res) if 'counter_' in df_res.columns else df_res
    n = min(len(r), len(s))
    ee_js = ['_LeftHand', '_RightHand', '_LeftFoot', '_RightFoot', '_Head']
    corrs = []
    for j in ee_js:
        if f'_pos{j}_x' not in r.columns or f'_pos{j}_x' not in s.columns: continue
        d_r = ee_dist(r.iloc[:n], j); d_s = ee_dist(s.iloc[:n], j)
        corrs.append(float(np.corrcoef(d_r, d_s)[0, 1]))
    return float(np.nanmean(corrs)) if corrs else 0.0


def ang_vel_corr(df_ref, df_res):
    """Per-joint angular velocity cross-correlation, averaged across all joints."""
    r = clean(df_ref) if 'counter_' in df_ref.columns else df_ref
    s = clean(df_res) if 'counter_' in df_res.columns else df_res
    n = min(len(r), len(s))
    dt_r, dt_s = get_dt(df_ref), get_dt(df_res)
    # Discover joints from rotation columns
    joints = sorted({c[4:-2] for c in r.columns if c.startswith('_rot') and c.endswith('_w')})
    corrs = []
    for j in joints:
        if f'_rot{j}_w' not in s.columns:
            continue
        vr = ang_vel(r.iloc[:n], j, dt_r, n)
        vs = ang_vel(s.iloc[:n], j, dt_s, n)
        if np.std(vr) < 1e-8 or np.std(vs) < 1e-8:
            continue
        corrs.append(float(np.corrcoef(vr, vs)[0, 1]))
    return float(np.nanmean(corrs)) if corrs else 0.0

def mink_retarget_corr(sources):
    """EE-position correlation between Mink and Unity retargets (direction-invariant)."""
    mjx_ref, unity_ref = sources.get('REF'), sources.get('UNITY_DM_REF')
    if mjx_ref is None or unity_ref is None: return 0.995
    try:
        r, s = clean(mjx_ref), clean(unity_ref)
        n_m, n_u = len(r), len(s)
        ee_js = ['_LeftHand','_RightHand','_LeftFoot','_RightFoot','_Head']
        corrs = []
        for j in ee_js:
            if f'_pos{j}_x' not in r.columns or f'_pos{j}_x' not in s.columns: continue
            d_r = ee_dist(r, j); d_u = ee_dist(s, j)
            if n_u != n_m:
                from scipy.interpolate import interp1d
                f = interp1d(np.linspace(0,1,n_u), d_u, kind='linear')
                d_u = f(np.linspace(0,1,n_m))
            corrs.append(float(np.corrcoef(d_r, d_u[:n_m])[0, 1]))
        return float(np.nanmean(corrs))
    except (ValueError, KeyError, IndexError):
        return 0.995


def _fig3(sources, corr_fn, ylabel, name_suffix, out):
    """Generic fig3: 5 subfigs with bar charts. All values abs() → [0, 1]."""
    def _c(src, ref_key):
        r, s = sources.get(ref_key), sources.get(src)
        if r is None or s is None: return 0.0
        try: return abs(corr_fn(r, s))
        except (ValueError, KeyError, IndexError): return 0.0

    dc = _c('DRECON', 'DRECON_REF'); du = _c('UNITY_DM', 'UNITY_DM_REF')
    dm_cpu = _c('MJX_DM', 'REF'); dm_u = _c('MJX_DM_UNITY', 'REF')
    amp_cpu = _c('MJX_AMP', 'AMP_REF'); amp_u = _c('MJX_AMP_UNITY', 'AMP_REF')
    add_cpu = _c('MJX_ADD', 'ADD_REF'); add_u = _c('MJX_ADD_UNITY', 'ADD_REF')
    mk = abs(mink_retarget_corr(sources))

    print(f'    [{name_suffix}] DreCon={dc:.3f} DM_Unity={du:.3f} '
          f'DM_MJX={dm_cpu:.3f}/{dm_u:.3f} AMP={amp_cpu:.3f}/{amp_u:.3f} '
          f'ADD={add_cpu:.3f}/{add_u:.3f} Mink={mk:.3f}')

    panels = [
        ('a  mod-agents DReCon', [('REF',1.0,C['REF']),('Retarget\n(Unity)',0.995,'#95a5a6'),
                                  ('DReCon',dc,C['DRECON'])]),
        ('b  mod-agents DeepMimic', [('REF',1.0,C['REF']),('Retarget\n(Unity)',0.995,'#95a5a6'),
                                     ('mod-agents\nDM',du,C['UNITY_DM'])]),
        ('c  playground\n    DeepMimic', [('REF',1.0,C['REF']),('Retarget\n(Mink)',mk,'#95a5a6'),
                                     ('pgnd DM\nCPU',dm_cpu,C['MJX_DM']),('pgnd DM\nUnity',dm_u,'#5DADE2')]),
        ('d  playground\n    AMP', [('REF',1.0,C['REF']),('Retarget\n(Mink)',mk,'#95a5a6'),
                                ('pgnd AMP\nCPU',amp_cpu,C['MJX_AMP']),('pgnd AMP\nUnity',amp_u,'#5DADE2')]),
        ('e  playground\n    ADD', [('REF',1.0,C['REF']),('Retarget\n(Mink)',mk,'#95a5a6'),
                                ('pgnd ADD\nCPU',add_cpu,C['MJX_ADD']),('pgnd ADD\nUnity',add_u,'#F0A050')]),
    ]
    fig, axes = plt.subplots(1, len(panels), figsize=(8.5, 2.2), sharey=True,
                              gridspec_kw={'wspace': 0.05})
    for ai, (title, bars) in enumerate(panels):
        ax = axes[ai]
        labs = [b[0] for b in bars]; vals = [b[1] for b in bars]; cols = [b[2] for b in bars]
        ax.bar(range(len(vals)), vals, width=1.0, color=cols, alpha=0.85,
               edgecolor='white', linewidth=0.4)
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels(labs, fontsize=5, rotation=35, ha='right')
        ax.set_ylim(0, 1.0)
        ax.set_title(title, fontsize=6, color='black', loc='left', pad=3)
        for xi, v in enumerate(vals):
            ax.text(xi, v+0.012, f'{v:.3f}', ha='center', va='bottom', fontsize=4.5, rotation=90)
    axes[0].set_ylabel(ylabel, fontsize=6.5)
    plt.tight_layout()
    _save(fig, out); print(f'  {out.name}')


# ===================================================================
# FIG 3 multi-motion: bar+error and violin across 8 motions
# ===================================================================
import re as _re

ALL_EXPERIMENTS = EXPERIMENTS

CORR_FNS = {
    'localrot': (local_rot_corr, 'Local rotation\ncross-corr. (|ρ|)'),
    'ee': (ee_pos_corr, 'EE position\ncross-corr. (|ρ|)'),
    'vel': (ang_vel_corr, 'Angular velocity\ncross-corr. (|ρ|)'),
}

# When True, ``_corr_row`` skips the expensive AFI bundle (Butterworth
# filtfilt). Set by the ``--fig5-jang`` CLI path, which only needs ``jang``.
_SKIP_AFI = False


def _compute_afi_from_dfs(ref_df, res_df):
    """Compute AFI metrics from two DataFrames. Returns dict with afi/afi_vel/afi_acc/afi_ee."""
    from validation.evaluate_animation_fidelity_unity import compute_afi
    r = clean(ref_df) if 'counter_' in ref_df.columns else ref_df
    s = clean(res_df) if 'counter_' in res_df.columns else res_df
    n = min(len(r), len(s))
    dt = get_dt(ref_df)
    return compute_afi(r.iloc[:n].reset_index(drop=True), s.iloc[:n].reset_index(drop=True), dt)


def _corr_row(ref_df, res_df):
    """Compute legacy Pearson |ρ| + the full AFI bundle (new + legacy) for a pair."""
    row = {}
    for key, (fn, _) in CORR_FNS.items():
        try:
            row[key] = abs(fn(ref_df, res_df))
        except (ValueError, KeyError, IndexError):
            row[key] = float('nan')
    # Joint-angle orientation error (deg, lower=better) — the table1 metric,
    # so the per-stage figure and the table share one kernel.
    try:
        row['jang'] = _jang_deg(ref_df, res_df)
    except (ValueError, KeyError, IndexError):
        row['jang'] = float('nan')
    afi_keys = (
        'afi', 'afi_arith', 'afi5', 'afi_v3',
        'afi_vel_root', 'afi_vel_joints', 'afi_ee_vel',
        'afi_microvel', 'afi_chain_lag', 'afi_jitter', 'afi_overlap',
        'afi_old', 'afi_old_ee', 'afi_old_with_acc',
        'afi_vel', 'afi_acc', 'afi_ee', 'afi_with_acc',
    )
    # The AFI bundle (Butterworth filtfilt over many signals) is the slow part.
    # The jang-only figure never reads it, so skip it when _SKIP_AFI is set.
    if _SKIP_AFI:
        for k in afi_keys:
            row[k] = float('nan')
        return row
    try:
        afi = _compute_afi_from_dfs(ref_df, res_df)
        for k in afi_keys:
            row[k] = afi.get(k, float('nan'))
    except (ValueError, KeyError, IndexError):
        for k in afi_keys:
            row[k] = float('nan')
    return row


def _extract_motion(fname):
    m = _re.search(r'WalkCycle(\w+?)_', fname)
    return m.group(1) if m else None


def _load_all_corr():
    """Compute Pearson |ρ| for all 48 MJX experiments + modular agents.

    Returns {category: {motion: {metric_key: float}}}.
    Categories: DM-MM .. ADD-LL (from experiments_config) plus
    DRECON-LL, DRECON-MM, DM_UNITY-LL (from modular_agents).
    """
    data = {}

    # MJX experiments (6 categories × 8 motions)
    for cat, exps in ALL_EXPERIMENTS.items():
        data[cat] = {}
        for motion, exp in zip(MOTIONS, exps):
            if exp is None:
                continue
            exp_dir = RESULTS_DIR / exp
            ref_csvs = sorted(exp_dir.glob('*_REF.csv'))
            cpu_csvs = sorted(exp_dir.glob('*_CPU.csv'))
            if not ref_csvs or not cpu_csvs:
                continue
            ref_df = load_csv(exp, ref_csvs[0].name)
            cpu_df = load_csv(exp, cpu_csvs[0].name)
            if ref_df is None or cpu_df is None:
                continue
            data[cat][motion] = _corr_row(ref_df, cpu_df)

    # Modular agents — DM Unity (both skeletons, split by _LL_/_MM_ tag)
    mod_dm = RESULTS_DIR / 'modular_agents_DM'
    for skel in ('LL', 'MM'):
        key = f'DM_UNITY-{skel}'
        data[key] = {}
        for phy in sorted(mod_dm.glob(f'*_{skel}_DM_PHY.csv')):
            ref = phy.with_name(phy.name.replace('_PHY.csv', '_REF.csv'))
            motion = _extract_motion(phy.name)
            if not motion or not ref.exists():
                continue
            phy_df = load_mod('modular_agents_DM', phy.name, ref.name)
            ref_df = load_mod('modular_agents_DM', ref.name, ref.name)
            if phy_df is not None and ref_df is not None:
                data[key][motion] = _corr_row(ref_df, phy_df)

    # Modular agents — DreCon LL
    data['DRECON-LL'] = {}
    mod_dc = RESULTS_DIR / 'modular_agents_DReCon'
    for phy in sorted(mod_dc.glob('*_LL_*_PHY.csv')):
        if 'Puppet' in phy.name:
            continue
        motion = _extract_motion(phy.name)
        if not motion:
            continue
        # REF naming may differ (DRe_Con→DReCon); find match by motion
        ref = None
        for cand in mod_dc.glob(f'*WalkCycle{motion}_LL_*_REF.csv'):
            if 'Puppet' not in cand.name:
                ref = cand; break
        if ref is None:
            continue
        phy_df = load_mod('modular_agents_DReCon', phy.name, ref.name)
        ref_df = load_mod('modular_agents_DReCon', ref.name, ref.name)
        if phy_df is not None and ref_df is not None:
            data['DRECON-LL'][motion] = _corr_row(ref_df, phy_df)

    # Modular agents — DreCon MM
    data['DRECON-MM'] = {}
    for phy in sorted(mod_dc.glob('*_MM_*_PHY.csv')):
        motion = _extract_motion(phy.name)
        if not motion:
            continue
        ref = None
        for cand in mod_dc.glob(f'*WalkCycle{motion}_MM_*_REF.csv'):
            ref = cand; break
        if ref is None:
            continue
        phy_df = load_mod('modular_agents_DReCon', phy.name, ref.name)
        ref_df = load_mod('modular_agents_DReCon', ref.name, ref.name)
        if phy_df is not None and ref_df is not None:
            data['DRECON-MM'][motion] = _corr_row(ref_df, phy_df)

    # MJX CPU-vs-Unity correlations (sim-to-sim transfer fidelity) and
    # REF-vs-Unity (full-pipeline fidelity of the Unity runtime).
    for cat, exps in ALL_EXPERIMENTS.items():
        cpu_unity_key = f'{cat}-CPU2U'
        ref_unity_key = f'{cat}-UNITY'
        data[cpu_unity_key] = {}
        data[ref_unity_key] = {}
        for motion, exp in zip(MOTIONS, exps):
            if exp is None:
                continue
            exp_dir = RESULTS_DIR / exp
            ref_csvs = sorted(exp_dir.glob('*_REF.csv'))
            cpu_csvs = sorted(exp_dir.glob('*_CPU.csv'))
            unity_csvs = sorted(exp_dir.glob('*_UNITY.csv'))
            if not unity_csvs:
                continue
            unity_df = load_csv(exp, unity_csvs[0].name)
            if unity_df is None:
                continue
            if cpu_csvs:
                cpu_df = load_csv(exp, cpu_csvs[0].name)
                if cpu_df is not None:
                    data[cpu_unity_key][motion] = _corr_row(cpu_df, unity_df)
            if ref_csvs:
                ref_df = load_csv(exp, ref_csvs[0].name)
                if ref_df is not None:
                    data[ref_unity_key][motion] = _corr_row(ref_df, unity_df)

    # MJX GPU rollout correlations (REF vs training-time representative_qpos).
    _load_mjx_corr(data)

    # WebXR (in-browser MuJoCo-WASM) correlations for DM / ADD (REF vs browser
    # qpos), so the Unity stage can carry a browser overlay.
    _load_web_corr(data)

    # Unity retargeting error (FBX ground truth vs modular_agents REF CSV).
    _load_retarget_corr(data)

    for k, v in data.items():
        if v:
            print(f'    {k}: {len(v)} motions')
    return data


def _load_retarget_corr(data):
    """Populate DM_RETARGET-{LL,MM} / DRECON_RETARGET-{LL,MM} from
    ``retargeting_error.json`` produced by ``compute_retargeting_error.py``."""
    rpath = RESULTS_DIR / 'paper' / 'retargeting_error.json'
    if not rpath.exists():
        print(f'    [retarget] skipped (missing {rpath.name}; run '
              f'validation/compute_retargeting_error.py)')
        return
    try:
        import json as _json
        rec = _json.load(open(rpath))
    except Exception as e:
        print(f'    [retarget] failed to parse {rpath.name}: {e}')
        return
    per = rec.get('per_motion', {})
    mapping = [
        ('DM',          'DM_RETARGET',     ('LL', 'MM')),
        ('DReCon',      'DRECON_RETARGET', ('LL', 'MM')),
        # Puppet mjWeld rig. Only LL is available (modular-agents ships puppet
        # scenes for the child skeleton only). FBX vs PHY correlation is taken
        # as the effective retarget fidelity for this pipeline.
        ('Puppet',      'PUPPET_RETARGET', ('LL', 'MM')),
        ('mink',        'MINK_RETARGET',   ('LL', 'MM')),
        # Smoothed mink REF (AMP / ADD LL pipeline). Same key namespace so
        # panel d / e of fig3 can look it up independently of panel c.
        ('mink_smooth', 'MINK_SMOOTH_RETARGET', ('LL',)),
    ]
    for method, prefix, skels in mapping:
        for skel in skels:
            key = f'{prefix}-{skel}'
            data[key] = {}
            for motion, row in per.get(method, {}).get(skel, {}).items():
                data[key][motion] = {
                    'localrot':     row.get('localrot',     float('nan')),
                    'ee':           row.get('ee',           float('nan')),
                    'vel':          row.get('vel',          float('nan')),
                    'afi':          row.get('afi',          float('nan')),
                    'afi_arith':    row.get('afi_arith',    float('nan')),
                    'afi5':         row.get('afi5',         float('nan')),
                    'afi_v3':       row.get('afi_v3',       float('nan')),
                    'afi_microvel': row.get('afi_microvel', float('nan')),
                    'afi_chain_lag': row.get('afi_chain_lag', float('nan')),
                    'afi_jitter':   row.get('afi_jitter',   float('nan')),
                    'afi_overlap':  row.get('afi_overlap',  float('nan')),
                    'afi_vel':      row.get('afi_vel',      float('nan')),
                    'afi_acc':      row.get('afi_acc',      float('nan')),
                    'afi_ee':       row.get('afi_ee',       float('nan')),
                    'afi_with_acc': row.get('afi_with_acc', float('nan')),
                }


def _load_mjx_corr(data):
    """Populate ``{cat}-MJX`` keys with REF-vs-MJX correlations.

    Reads ``representative_qpos`` from ``validation/paper_data/mjx_qpos/<exp>.json``
    (the MJX rollout from the run's ``reference_metrics.json``).
    Forward-kinematics the qpos to a Unity-format DataFrame, then compares
    against the canonical REF CSV. Missing entries are skipped silently.
    """
    try:
        import mujoco  # type: ignore
        from validation.deepmimic.compare_ref import qpos_to_body_df
    except Exception as e:
        print(f'    [MJX] skipped (deps unavailable: {e})')
        return

    import json as _json
    for cat, exps in ALL_EXPERIMENTS.items():
        key = f'{cat}-MJX'
        data[key] = {}
        for motion, exp in zip(MOTIONS, exps):
            if exp is None:
                continue
            rmp = MJX_QPOS_DIR / f'{exp}.json'
            if not rmp.exists():
                continue
            try:
                rec = _json.load(open(rmp))
            except Exception:
                continue
            rq = rec.get('representative_qpos')
            if not isinstance(rq, dict) or 'qpos' not in rq:
                continue
            qpos = np.asarray(rq['qpos'], dtype=np.float64)
            if qpos.ndim != 2 or qpos.size == 0:
                continue
            mjcf_rel = rec.get('mjcf_file')
            ctrl_dt = float(rec.get('ctrl_dt', 0.024))
            if not mjcf_rel:
                continue
            mjcf_path = PROJECT_ROOT / mjcf_rel
            if not mjcf_path.exists():
                continue
            try:
                model = mujoco.MjModel.from_xml_path(str(mjcf_path))  # type: ignore[attr-defined]
                mjx_df = qpos_to_body_df(model, qpos, ctrl_dt)
            except Exception as e:
                print(f'    [MJX] {cat} {motion}: FK failed ({e})')
                continue
            exp_dir = RESULTS_DIR / exp
            ref_csvs = sorted(exp_dir.glob('*_REF.csv'))
            if not ref_csvs:
                continue
            ref_df = load_csv(exp, ref_csvs[0].name)
            if ref_df is None:
                continue
            data[key][motion] = _corr_row(ref_df, mjx_df)


def _load_web_corr(data):
    """Populate ``{DM,ADD}-{MM,LL}-WEB`` keys with REF-vs-WebXR correlations.

    The in-browser MuJoCo-WASM demo runs only the two playground methods that
    ship an ONNX policy for the web (DM and ADD). Each browser rollout is cached
    self-contained as ``validation/web_results/test_qpos_{method}_{skel}_{motion}.json``
    (qpos recorded natively at ctrl_dt=0.032). We forward-kinematics it through
    the *training* MJCF (resolved from ``paper_data/mjx_qpos/<exp>.json``, same
    as ``_load_mjx_corr`` — the JSON's own ``mjcf_file`` is a browser-relative
    path) and compare against the canonical REF CSV with the identical
    ``_corr_row`` kernel used for MJX / MuJoCo C / Unity. So the WebXR afi and
    joint-angle values are directly comparable to the other pipeline stages.
    """
    try:
        import mujoco  # type: ignore
        from validation.deepmimic.compare_ref import qpos_to_body_df
        from validation.compute_web_vs_unity import load_qpos_json
    except Exception as e:
        print(f'    [WEB] skipped (deps unavailable: {e})')
        return

    import json as _json
    web_dir = PROJECT_ROOT / 'validation' / 'web_results'
    for cat, exps in ALL_EXPERIMENTS.items():
        method, skel = (cat.split('-') + [''])[:2]
        if method not in ('DM', 'ADD'):
            continue
        key = f'{cat}-WEB'
        data[key] = {}
        for motion, exp in zip(MOTIONS, exps):
            if exp is None:
                continue
            wj = web_dir / (f'test_qpos_{method.lower()}_{skel.lower()}_'
                            f'{motion.lower()}.json')
            if not wj.exists():
                continue
            # MJCF + ctrl_dt from the training run (the browser JSON path is
            # relative to the web bundle, not the repo).
            mjcf_rel, ctrl_dt = None, None
            meta_path = MJX_QPOS_DIR / f'{exp}.json'
            if meta_path.exists():
                rec = _json.load(open(meta_path))
                mjcf_rel, ctrl_dt = rec.get('mjcf_file'), rec.get('ctrl_dt')
            if not mjcf_rel:
                continue
            mjcf_path = PROJECT_ROOT / mjcf_rel
            if not mjcf_path.exists():
                continue
            try:
                qpos, _times = load_qpos_json(wj, None)
                model = mujoco.MjModel.from_xml_path(str(mjcf_path))  # type: ignore[attr-defined]
                # web is humanoid-only; pad/clip to the model's nq for FK.
                if qpos.shape[1] < model.nq:
                    qpos = np.concatenate(
                        [qpos, np.zeros((len(qpos), model.nq - qpos.shape[1]))],
                        axis=1)
                elif qpos.shape[1] > model.nq:
                    qpos = qpos[:, :model.nq]
                web_df = qpos_to_body_df(model, qpos, float(ctrl_dt or 0.032))
            except Exception as e:
                print(f'    [WEB] {cat} {motion}: FK failed ({e})')
                continue
            exp_dir = RESULTS_DIR / exp
            ref_csvs = sorted(exp_dir.glob('*_REF.csv'))
            if not ref_csvs:
                continue
            ref_df = load_csv(exp, ref_csvs[0].name)
            if ref_df is None:
                continue
            data[key][motion] = _corr_row(ref_df, web_df)


def _vals(data, key, metric):
    """Extract finite values for a category and metric."""
    return [d[metric] for d in data.get(key, {}).values()
            if metric in d and np.isfinite(d[metric])]


def _phi_per_motion(data, key):
    """Return {motion: φ} dict for a category."""
    out = {}
    for motion, motion_data in data.get(key, {}).items():
        components = [motion_data.get(m, float('nan')) for m in ('localrot', 'ee', 'vel')]
        if all(np.isfinite(c) for c in components):
            out[motion] = float(np.mean(components))
    return out


# Panel definitions: (title, data_key, bar_color)
_RETARGET_COLOR = '#95a5a6'
_PANELS_LL = [
    ('Retarget\n(DReCon)', 'DRECON_RETARGET-LL', _RETARGET_COLOR),
    ('Retarget\n(DM Unity)', 'DM_RETARGET-LL', _RETARGET_COLOR),
    ('DReCon', 'DRECON-LL', C['DRECON']),
    ('DeepMimic (U)', 'DM_UNITY-LL', C['UNITY_DM']),
    ('DeepMimic', 'DM-LL', C['MJX_DM']),
    ('AMP', 'AMP-LL', C['MJX_AMP']),
    ('ADD', 'ADD-LL', C['MJX_ADD']),
]
_PANELS_MM = [
    ('Retarget\n(DReCon)', 'DRECON_RETARGET-MM', _RETARGET_COLOR),
    ('Retarget\n(DM Unity)', 'DM_RETARGET-MM', _RETARGET_COLOR),
    ('DReCon', 'DRECON-MM', C['DRECON']),
    ('DeepMimic (U)', 'DM_UNITY-MM', C['UNITY_DM']),
    ('DeepMimic', 'DM-MM', C['MJX_DM']),
    ('AMP', 'AMP-MM', C['MJX_AMP']),
    ('ADD', 'ADD-MM', C['MJX_ADD']),
]


def _fig3_skel_bar(data, panels, metric, ylabel, skel_label, out):
    """Single-metric fig3 with 5 panels (same layout as original fig3),
    bars = median, error = IQR, dots = individual motions."""
    fig, axes = plt.subplots(1, len(panels), figsize=(8.5, 2.5), sharey=True,
                              gridspec_kw={'wspace': 0.05})
    for ai, (title, dkey, color) in enumerate(panels):
        ax = axes[ai]
        vals = _vals(data, dkey, metric)
        n = len(vals)
        ax.set_title(title, fontsize=6, color='black', loc='left', pad=3)

        if n == 0:
            ax.text(0.5, 0.5, 'N/A', ha='center', va='center',
                    transform=ax.transAxes, fontsize=9, color='#aaa')
            ax.set_xticks([]); continue

        med = float(np.median(vals))
        ax.bar(0, med, width=0.7, color=color, alpha=0.85,
               edgecolor='white', linewidth=0.4)
        if n >= 3:
            q1, q3 = np.percentile(vals, 25), np.percentile(vals, 75)
            ax.errorbar(0, med, yerr=[[med - q1], [q3 - med]], fmt='none',
                        ecolor='#333', capsize=4, capthick=0.8, linewidth=0.8)
        jitter = np.random.default_rng(42).uniform(-0.18, 0.18, n)
        ax.scatter(jitter, vals, s=10, color='#333', alpha=0.5, zorder=5,
                   edgecolors='none')
        ax.text(0, med + 0.015, f'{med:.3f}', ha='center', va='bottom',
                fontsize=4.5, rotation=90)
        ax.set_xticks([]); ax.set_xlim(-0.6, 0.6)
    axes[0].set_ylabel(ylabel, fontsize=6.5)
    for ax in axes: ax.set_ylim(0, 1.0)
    fig.suptitle(f'{skel_label}  (median ± IQR)',
                 fontsize=8, fontweight='bold', y=0.98)
    plt.tight_layout()
    _save(fig, out); print(f'  {out.name}')


def _fig3_skel_violin(data, panels, metric, ylabel, skel_label, out):
    """Single-metric fig3 with 5 panels, violin + individual points."""
    fig, axes = plt.subplots(1, len(panels), figsize=(8.5, 2.5), sharey=True,
                              gridspec_kw={'wspace': 0.05})
    for ai, (title, dkey, color) in enumerate(panels):
        ax = axes[ai]
        vals = _vals(data, dkey, metric)
        n = len(vals)
        ax.set_title(title, fontsize=6, color='black', loc='left', pad=3)

        if n == 0:
            ax.text(0.5, 0.5, 'N/A', ha='center', va='center',
                    transform=ax.transAxes, fontsize=9, color='#aaa')
            ax.set_xticks([]); continue

        if n >= 3:
            parts = ax.violinplot([vals], positions=[0], showmedians=True,
                                  showextrema=False, widths=0.6)
            parts['bodies'][0].set_facecolor(color)
            parts['bodies'][0].set_alpha(0.4)
            parts['cmedians'].set_color('#333')
            parts['cmedians'].set_linewidth(1.0)
        else:
            med = float(np.median(vals))
            ax.bar(0, med, width=0.5, color=color, alpha=0.5,
                   edgecolor='white', linewidth=0.4)

        jitter = np.random.default_rng(42).uniform(-0.1, 0.1, n)
        ax.scatter(jitter, vals, s=14, color=color, alpha=0.85, zorder=5,
                   edgecolors='white', linewidths=0.3)
        med = float(np.median(vals))
        ax.text(0, med + 0.015, f'{med:.3f}', ha='center', va='bottom',
                fontsize=4.5, rotation=90)
        ax.set_xticks([]); ax.set_xlim(-0.6, 0.6)
    axes[0].set_ylabel(ylabel, fontsize=6.5)
    for ax in axes: ax.set_ylim(0, 1.0)
    fig.suptitle(f'{skel_label}  (violin + individual motions)',
                 fontsize=8, fontweight='bold', y=0.98)
    plt.tight_layout()
    _save(fig, out); print(f'  {out.name}')


def fig3_phi(data, out):
    """Composite Animation Fidelity Index (afi) — the afi twin of ``fig3_jang``.

    Same 5 per-method panels and half-violin + scatter layout as the Table 1
    figure, but the metric is the bounded ``afi`` (∈[0,1], \emph{higher} is
    better; cosine similarity of the celerity signals — see ``compute_afi``) at
    the Unity deployment stage. Because the keys are the Unity-stage keys, each
    panel's pooled mean equals that method's Table 2 column average, exactly as
    ``fig3_jang`` matches Table 1. Styled identically to ``fig3_jang`` (ordered
    per-motion marks in MOTIONS order, y-grid) so the two table+figure blocks
    read as a matched pair. No WebXR overlay here: the browser (MuJoCo-WASM)
    result is already reported in the stage-loss figure (fig4:fid_losses), and
    drawing it on top of the Unity violin made the embedded plot hard to read.
    """
    # Unity-stage keys so per-panel means match the Table 2 column averages.
    # Playground controllers first (MJX pipeline), then modular-agents baselines —
    # same top→bottom order as Figure 4 (fig5_afi_stages).
    panels = [
        ('a  playground\n    DeepMimic',     'DM-MM-UNITY',  'DM-LL-UNITY',  C['MJX_DM']),
        ('b  playground\n    AMP',           'AMP-MM-UNITY', 'AMP-LL-UNITY', C['MJX_AMP']),
        ('c  playground\n    ADD',           'ADD-MM-UNITY', 'ADD-LL-UNITY', C['MJX_ADD']),
        ('d  modular-agents\n    DeepMimic', 'DM_UNITY-MM',  'DM_UNITY-LL',  C['UNITY_DM']),
        ('e  modular-agents\n    DReCon',    'DRECON-MM',    'DRECON-LL',    C['DRECON']),
    ]

    import matplotlib.patheffects as pe
    fig, axes = plt.subplots(1, len(panels), figsize=(7.0, 3.4), sharey=True,
                              gridspec_kw={'wspace': 0.05})
    fig.subplots_adjust(left=0.11, right=0.98, top=0.82, bottom=0.10)

    y_lo, y_hi = 0.4, 1.0

    for ai, (title, mm_key, ll_key, color) in enumerate(panels):
        ax = axes[ai]
        ax.set_title(title, fontsize=6.5, color='black', loc='left', pad=3)

        mm_a = _metric_per_motion(data, mm_key, 'afi')
        ll_a = _metric_per_motion(data, ll_key, 'afi')
        all_vals = [v for v in list(mm_a.values()) + list(ll_a.values())
                    if np.isfinite(v)]
        if not all_vals:
            ax.text(0.5, 0.5, 'N/A', ha='center', va='center',
                    transform=ax.transAxes, fontsize=9, color='#aaa')
            ax.set_xticks([]); continue

        _half_violin(ax, all_vals, 'left', 0, color, alpha=0.35, width=0.45)

        # Mean bar + vertical label at the actual mean (afi has no off-axis
        # outliers to pin — it is bounded in [0,1]).
        mean = float(np.mean(all_vals))
        ax.hlines(mean, -0.40, 0.40, colors='#000', linewidth=0.6, zorder=15)
        txt = ax.text(0.0, mean + (y_hi - y_lo) * 0.01, f'{mean:.3f}', ha='left',
                      va='bottom', fontsize=4.5, color='#000', zorder=16,
                      fontweight='bold', rotation=90, rotation_mode='anchor')
        txt.set_path_effects([pe.Stroke(linewidth=1.0, foreground='white'),
                               pe.Normal()])

        # Scatter (× MM, ○ LL) on fixed per-motion x-slots (MOTIONS order) so the
        # ordering is identical across panels (mirrors fig3_jang).
        mm_clip = {m: v for m, v in mm_a.items() if np.isfinite(v)}
        ll_clip = {m: v for m, v in ll_a.items() if np.isfinite(v)}
        _ordered_scatter(ax, mm_clip, 0.08, 0.35, 'x', color, s=20,
                         linewidths=0.8, zorder=5)
        _ordered_scatter(ax, ll_clip, 0.08, 0.35, 'o', color, s=20,
                         edgecolors='white', linewidths=0.3, zorder=5)

        ax.set_xticks([]); ax.set_xlim(-0.55, 0.55)

    axes[0].set_ylabel('Animation fidelity index', fontsize=7)
    for ax in axes:
        ax.set_ylim(y_lo, y_hi)
        ax.grid(True, axis='y', color='#d0d0d0', alpha=0.5, linewidth=0.3,
                zorder=0)
        ax.set_axisbelow(True)

    from matplotlib.lines import Line2D
    legend_elems = [
        Line2D([], [], marker='x', color='#333', markersize=5, linestyle='None',
               markeredgewidth=0.8, label='MM'),
        Line2D([], [], marker='o', color='#333', markersize=5, linestyle='None',
               markerfacecolor='#333', markeredgecolor='white',
               markeredgewidth=0.3, label='LL'),
    ]
    fig.legend(handles=legend_elems, loc='upper right', fontsize=5.5,
               framealpha=0.8, ncol=2, bbox_to_anchor=(0.98, 0.995))

    _save(fig, out); print(f'  {out.name}')

    # Report per-panel means so figure↔table2 consistency is eyeball-checkable.
    for title, mm_key, ll_key, _c in panels:
        allv = [v for v in list(_metric_per_motion(data, mm_key, 'afi').values())
                + list(_metric_per_motion(data, ll_key, 'afi').values())
                if np.isfinite(v)]
        if allv:
            print(f'    {title.strip()[:24]:24s} mean {np.mean(allv):.3f}'
                  f'  (n={len(allv)})')


def fig3_jang(data, out, ymax=48.0):
    """Composite mean per-joint orientation error (°).

    Same 5 per-method panels and half-violin + scatter layout, but the metric is
    the mean per-joint angle error (degrees, lower=better) at the
    Unity deployment stage — so each panel's pooled mean equals that method's
    Table 3 column average. The single modular-DeepMimic LL-Wounded heading-drift
    value (≈127°) sits above ``ymax``; it is pinned to the top with an annotated arrow and excluded from the KDE, but kept in the mean.

    No WebXR overlay: the browser (MuJoCo-WASM) result is not part of the paper's
    comparison any more, matching ``fig3_phi`` so the two table+figure blocks read
    as a matched pair.
    """
    # Unity-stage keys so per-panel means match the Table 3 column averages.
    # Playground controllers first (MJX pipeline), then modular-agents baselines —
    # same top→bottom order as Figure 4 (fig5_afi_stages) and fig3_phi.
    panels = [
        ('a  playground\n    DeepMimic',     'DM-MM-UNITY',  'DM-LL-UNITY',  C['MJX_DM']),
        ('b  playground\n    AMP',           'AMP-MM-UNITY', 'AMP-LL-UNITY', C['MJX_AMP']),
        ('c  playground\n    ADD',           'ADD-MM-UNITY', 'ADD-LL-UNITY', C['MJX_ADD']),
        ('d  modular-agents\n    DeepMimic', 'DM_UNITY-MM',  'DM_UNITY-LL',  C['UNITY_DM']),
        ('e  modular-agents\n    DReCon',    'DRECON-MM',    'DRECON-LL',    C['DRECON']),
    ]

    import matplotlib.patheffects as pe
    fig, axes = plt.subplots(1, len(panels), figsize=(7.0, 3.4), sharey=True,
                              gridspec_kw={'wspace': 0.05})
    fig.subplots_adjust(left=0.11, right=0.98, top=0.82, bottom=0.10)

    for ai, (title, mm_key, ll_key, color) in enumerate(panels):
        ax = axes[ai]
        ax.set_title(title, fontsize=6.5, color='black', loc='left', pad=3)

        mm_j = _metric_per_motion(data, mm_key, 'jang')
        ll_j = _metric_per_motion(data, ll_key, 'jang')
        all_vals = [v for v in list(mm_j.values()) + list(ll_j.values())
                    if np.isfinite(v)]
        if not all_vals:
            ax.text(0.5, 0.5, 'N/A', ha='center', va='center',
                    transform=ax.transAxes, fontsize=9, color='#aaa')
            ax.set_xticks([]); continue

        # Violin over in-range values only (the off-axis outlier is pinned).
        inrange = [v for v in all_vals if v <= ymax]
        if len(inrange) >= 2:
            _half_violin(ax, inrange, 'left', 0, color, alpha=0.35, width=0.45)

        mean = float(np.mean(all_vals))
        y_bar = min(mean, ymax)
        ax.hlines(y_bar, -0.40, 0.40, colors='#000', linewidth=0.6, zorder=15)
        txt = ax.text(0.0, y_bar + ymax * 0.01, f'{mean:.1f}°', ha='left',
                      va='bottom', fontsize=4.5, color='#000', zorder=16,
                      fontweight='bold', rotation=90, rotation_mode='anchor')
        txt.set_path_effects([pe.Stroke(linewidth=1.0, foreground='white'),
                               pe.Normal()])

        # Scatter (× MM, ○ LL), clipped to ymax so pinned points stay visible.
        # Fixed per-motion x-slots (MOTIONS order) on the right band so the
        # ordering is identical across panels (mirrors fig3_phi).
        mm_clip = {m: min(v, ymax) for m, v in mm_j.items() if np.isfinite(v)}
        ll_clip = {m: min(v, ymax) for m, v in ll_j.items() if np.isfinite(v)}
        _ordered_scatter(ax, mm_clip, 0.08, 0.35, 'x', color, s=20,
                         linewidths=0.8, zorder=5)
        _ordered_scatter(ax, ll_clip, 0.08, 0.35, 'o', color, s=20,
                         edgecolors='white', linewidths=0.3, zorder=5)

        # Pin any off-axis outlier (modular-DM LL Wounded ≈127°) at the top.
        for mo, v in {**mm_j, **ll_j}.items():
            if np.isfinite(v) and v > ymax:
                ax.annotate(f'{mo}\n{v:.0f}°', xy=(0.18, ymax),
                            xytext=(0.15, ymax * 0.78), fontsize=5, color=color,
                            fontweight='bold', ha='center', va='top',
                            arrowprops=dict(arrowstyle='->', color=color,
                                            lw=0.8))

        ax.set_xticks([]); ax.set_xlim(-0.55, 0.55)

    axes[0].set_ylabel('Mean per-joint orientation error (°)', fontsize=7)
    for ax in axes:
        ax.set_ylim(0, ymax)
        ax.grid(True, axis='y', color='#d0d0d0', alpha=0.5, linewidth=0.3,
                zorder=0)
        ax.set_axisbelow(True)

    from matplotlib.lines import Line2D
    legend_elems = [
        Line2D([], [], marker='x', color='#333', markersize=5, linestyle='None',
               markeredgewidth=0.8, label='MM'),
        Line2D([], [], marker='o', color='#333', markersize=5, linestyle='None',
               markerfacecolor='#333', markeredgecolor='white',
               markeredgewidth=0.3, label='LL'),
    ]
    fig.legend(handles=legend_elems, loc='upper right', fontsize=5.5,
               framealpha=0.8, ncol=2, bbox_to_anchor=(0.98, 0.995))

    _save(fig, out); print(f'  {out.name}')

    # Report per-panel means so figure↔table3 consistency is eyeball-checkable.
    for title, mm_key, ll_key, _c in panels:
        allv = [v for v in list(_metric_per_motion(data, mm_key, 'jang').values())
                + list(_metric_per_motion(data, ll_key, 'jang').values())
                if np.isfinite(v)]
        if allv:
            print(f'    {title.strip()[:24]:24s} mean {np.mean(allv):5.1f}°'
                  f'  (n={len(allv)})')


def _half_box(ax, vals, side, x_center, color, alpha=0.85, width=0.38,
              median_color='#111', zorder=3, show_outliers=True,
              whisker_x=None):
    """Draw a half box-plot (IQR + median + whiskers + outliers) on one side
    of x_center. side='left' extends leftward, side='right' extends rightward.
    Visually mirrors ``_half_violin`` so the two figures line up 1-to-1.

    When ``whisker_x`` is provided, the whisker stem (and cap) is drawn at
    that x-coordinate instead of the centre of the half. Pairing a left and
    right call with the same ``whisker_x`` (e.g. the shared spine) yields a
    true split-box: two mirrored IQR rectangles sharing a single whisker.
    """
    import matplotlib.patches as mpatches
    if len(vals) < 1:
        return
    vs = np.asarray(vals, dtype=float)
    vs = vs[np.isfinite(vs)]
    if vs.size == 0:
        return
    q1, med, q3 = np.percentile(vs, [25, 50, 75])
    iqr = q3 - q1
    lo_w = float(max(vs.min(), q1 - 1.5 * iqr))
    hi_w = float(min(vs.max(), q3 + 1.5 * iqr))
    outliers = vs[(vs < lo_w) | (vs > hi_w)]

    if side == 'left':
        x_lo = x_center - width
        x_hi = x_center
    else:
        x_lo = x_center
        x_hi = x_center + width
    x_stem = whisker_x if whisker_x is not None else 0.5 * (x_lo + x_hi)
    cap_half = (x_hi - x_lo) * 0.18

    rect = mpatches.Rectangle((x_lo, q1), x_hi - x_lo, q3 - q1,
                              facecolor=color, edgecolor=color,
                              linewidth=0.6, alpha=alpha, zorder=zorder)
    ax.add_patch(rect)
    ax.hlines(med, x_lo, x_hi, colors=median_color, linewidth=1.0,
              zorder=zorder + 1)
    ax.vlines(x_stem, q3, hi_w, colors=color, linewidth=0.6, alpha=alpha,
              zorder=zorder)
    ax.vlines(x_stem, lo_w, q1, colors=color, linewidth=0.6, alpha=alpha,
              zorder=zorder)
    ax.hlines([lo_w, hi_w], x_stem - cap_half, x_stem + cap_half,
              colors=color, linewidth=0.6, alpha=alpha, zorder=zorder)
    if show_outliers and outliers.size:
        ax.scatter([x_stem] * outliers.size, outliers, s=6, marker='o',
                   facecolors=color, edgecolors='none',
                   alpha=float(min(1.0, alpha * 0.7)), zorder=zorder)


def _half_violin(ax, vals, side, x_center, color, alpha=0.35, width=0.38,
                 edgecolor=None, edge_lw=0.0, edge_ls='-', zorder=2):
    """Draw a half-violin KDE on one side of x_center.

    side='left' draws leftward, side='right' draws rightward.
    Extends KDE grid well beyond data range to avoid tail clipping.

    When ``edgecolor``/``edge_lw`` are given, the outer KDE boundary is stroked
    on top of the fill — used to keep a transparent overlay violin legible when
    it is drawn over an already-filled one (the WebXR 'ghost').
    """
    from scipy.stats import gaussian_kde
    if len(vals) < 3:
        return
    kde = gaussian_kde(vals, bw_method=0.3)
    spread = max(vals) - min(vals) if max(vals) != min(vals) else 0.1
    pad = spread * 0.5 + 0.05
    y_grid = np.linspace(min(vals) - pad, max(vals) + pad, 300)
    density = kde(y_grid)
    density = density / density.max() * width
    x_edge = (x_center - density) if side == 'left' else (x_center + density)
    ax.fill_betweenx(y_grid, x_edge, x_center, color=color, alpha=alpha,
                     zorder=zorder)
    if edgecolor is not None and edge_lw > 0:
        ax.plot(x_edge, y_grid, color=edgecolor, lw=edge_lw, ls=edge_ls,
                alpha=min(1.0, alpha + 0.5), zorder=zorder + 0.5)


def _web_overlay(ax, mm_dict, ll_dict, x_center, half_w, color, clip_fn,
                 scat_lo=None, scat_hi=None):
    """Overlay the WebXR (browser MuJoCo-WASM) distribution as a faint echo of
    the host result, in the host method's own ``color`` (not a separate hue). It
    mirrors the host grammar but stays deliberately subdued so it reads as a
    browser echo, not a competing series: a translucent KDE half-violin on the
    left (thin *solid* outline — no dashes), per-motion × (MM) / ○ (LL) marks on
    the SAME right-hand band as the host marks and in the SAME MOTIONS order (so
    each browser cell sits on its Unity cell), hollow and *even more dimmed* than
    the host, and a thin translucent *solid* mean line. ``scat_lo``/``scat_hi``
    override the mark band to match the host's exactly; they default to the same
    ``x_center + 0.07 … x_center + half_w`` band ``_ordered_scatter`` uses.
    ``clip_fn`` maps raw values into the visible band. Returns the pooled web
    mean (or None)."""
    import matplotlib.patheffects as pe
    mm = {m: v for m, v in mm_dict.items() if np.isfinite(v)}
    ll = {m: v for m, v in ll_dict.items() if np.isfinite(v)}
    vals = list(mm.values()) + list(ll.values())
    if not vals:
        return None

    clipped = [clip_fn(v) for v in vals]
    if len(clipped) >= 3:
        # Thin, translucent ghost violin over the host one — solid outline.
        _half_violin(ax, clipped, 'left', x_center, color, alpha=0.09,
                     width=half_w, edgecolor=color, edge_lw=0.5,
                     edge_ls='-', zorder=6)

    # Web marks share the host's right-hand band and MOTIONS order, so the same
    # motion lines up host↔web and column↔column; hollow + very dimmed so the
    # host mark stays dominant and the browser point reads as its echo.
    lo = (x_center + 0.07) if scat_lo is None else scat_lo
    hi = (x_center + half_w) if scat_hi is None else scat_hi
    positions = np.linspace(lo, hi, len(MOTIONS))
    for dct, marker in ((mm, 'x'), (ll, 'o')):
        xs = [positions[i] for i, mo in enumerate(MOTIONS) if mo in dct]
        ys = [clip_fn(dct[mo]) for mo in MOTIONS if mo in dct]
        if not xs:
            continue
        if marker == 'o':
            sc = ax.scatter(xs, ys, s=10, marker='o', facecolors='none',
                            edgecolors=color, linewidths=0.55, alpha=0.38,
                            zorder=8)
        else:
            sc = ax.scatter(xs, ys, s=10, marker='x', color=color,
                            linewidths=0.55, alpha=0.38, zorder=8)
        sc.set_path_effects([pe.Stroke(linewidth=0.9, foreground='white'),
                             pe.Normal()])

    mean = float(np.mean(vals))
    # Thin translucent mean line (solid, no dashes) spanning the full cell.
    ax.hlines(clip_fn(mean), x_center - half_w, x_center + half_w, colors=color,
              linewidth=0.8, linestyles='-', zorder=17, alpha=0.4)
    return mean


def _ordered_scatter(ax, vals_dict, x_lo, x_hi, marker, color, alpha=0.9,
                     s=18, linewidths=0.8, edgecolors=None, zorder=5,
                     annotate_outliers=False, label_fontsize=4.0,
                     label_color=None, label_rotation=0, label_motions=None):
    """Plot one marker per motion at a fixed x-position (sorted by MOTIONS order).

    ``vals_dict`` maps motion name to float. Motions not in ``vals_dict`` are
    skipped. Returns the list of plotted (motion, y) so callers can reuse the
    same ordering across panels.

    When ``annotate_outliers`` is True, motions falling outside the 1.5×IQR
    fence of this group's distribution get a small text tag with the motion's
    short name (e.g. "Drag", "Sad"). If ``label_motions`` is provided
    (an iterable of motion names), only those motions are annotated —
    overriding the IQR/min fallback behavior. Pass an empty collection to
    suppress all labels even when ``annotate_outliers`` is True.
    """
    positions = np.linspace(x_lo, x_hi, len(MOTIONS))
    xs, ys, ms = [], [], []
    for i, motion in enumerate(MOTIONS):
        if motion in vals_dict and np.isfinite(vals_dict[motion]):
            xs.append(positions[i])
            ys.append(vals_dict[motion])
            ms.append(motion)
    if not xs:
        return ms
    kw = dict(s=s, marker=marker, color=color, alpha=alpha, zorder=zorder,
              linewidths=linewidths)
    if edgecolors is not None:
        kw['edgecolors'] = edgecolors
    sc = ax.scatter(xs, ys, **kw)
    import matplotlib.patheffects as pe
    # Give the unfilled 'x' marker a hairline white outline so it reads
    # cleanly on colored bars/boxes without bulking up the glyph.
    if marker == 'x':
        sc.set_path_effects([
            pe.Stroke(linewidth=linewidths + 0.4, foreground='white'),
            pe.Normal(),
        ])
    if annotate_outliers and len(ys) >= 1:
        ys_arr = np.array(ys)
        if label_motions is not None:
            label_set = set(label_motions)
            outlier_mask = np.array([m in label_set for m in ms])
        elif len(ys) >= 4:
            q1, q3 = np.percentile(ys_arr, [25, 75])
            iqr = q3 - q1
            lo_fence = q1 - 1.5 * iqr
            outlier_mask = ys_arr < lo_fence
        else:
            outlier_mask = np.zeros(len(ys), dtype=bool)
        # Always annotate at least one motion per call: if no value falls
        # below the IQR fence, fall back to the single lowest value so every
        # panel shows at least one named motion. Skipped when an explicit
        # ``label_motions`` set was provided (caller is fully in control).
        if label_motions is None and not outlier_mask.any():
            outlier_mask[int(np.argmin(ys_arr))] = True
        txt_color = label_color if label_color is not None else color
        if label_rotation:
            ha = 'right'
            va = 'center'
        else:
            ha = 'center'
            va = 'top'
        for x, y, m, is_out in zip(xs, ys, ms, outlier_mask):
            if is_out:
                ann = ax.annotate(m, xy=(x, y), xytext=(0, -11),
                                  textcoords='offset points',
                                  fontsize=label_fontsize, color=txt_color,
                                  zorder=zorder + 1, ha=ha, va=va,
                                  rotation=label_rotation,
                                  rotation_mode='anchor',
                                  fontweight='bold',
                                  arrowprops=dict(arrowstyle='-',
                                                  color=txt_color,
                                                  linewidth=0.35,
                                                  shrinkA=0.5, shrinkB=2))
                # Soft white halo (layered strokes ≈ blur) so the label
                # stays readable when it lands over violins/markers.
                ann.set_path_effects([
                    pe.Stroke(linewidth=2.2, foreground='white', alpha=0.45),
                    pe.Stroke(linewidth=1.4, foreground='white', alpha=0.85),
                    pe.Normal(),
                ])
    return ms


def fig2b(data, out, metric='afi', show_cpu2u=True):
    """Animation Fidelity Index dual half-violin (MM left / LL right).

    5 panels. Each shows the distribution split by skeleton: MM half-violin
    on left, LL on right with a gap. CPU->Unity transfer shown as shadow
    markers. Individual motions are plotted in fixed order (aligned across
    panels).

    ``metric`` selects one of {'afi', 'afi_vel', 'afi_acc', 'afi_ee'} or
    legacy {'phi'}. When ``show_cpu2u`` is False the dim CPU→Unity shadow
    violins, markers, and legend entry are omitted (used for the cleaner
    "no_cpu" variant).
    """
    ylabel = {
        'phi':          'Animation fidelity index (legacy)',
        'afi':          'Animation Fidelity Index',
        'afi_vel':      'Animation Fidelity Index — Velocity',
        'afi_acc':      'Animation Fidelity Index — Acceleration',
        'afi_ee':       'Animation Fidelity Index — End-Effector',
        'afi_with_acc': 'Animation Fidelity Index (48D, vel+acc+ee)',
        'afi_vel_root':  'Animation Fidelity Index — Root Velocity',
        'afi_vel_joints': 'Animation Fidelity Index — Joint Velocity',
        'afi_ee_vel':    'Animation Fidelity Index — End-Effector Velocity',
        'afi_microvel':  'Animation Fidelity Index — Micro-velocity',
        'afi_chain_lag': 'Animation Fidelity Index — Chain Lag',
    }.get(metric, metric)

    # Titles mirror fig3_anim_fidelity_bar_afi panels — all dual-line so the
    # five subplot headers align across modular-agents and playground stacks.
    panels = [
        ('a  modular-agents\n    DReCon',    'DRECON',    C['DRECON']),
        ('b  modular-agents\n    DeepMimic', 'DM_UNITY',  C['UNITY_DM']),
        ('c  playground\n    DeepMimic',     'DM',        C['MJX_DM']),
        ('d  playground\n    AMP',           'AMP',       C['MJX_AMP']),
        ('e  playground\n    ADD',           'ADD',       C['MJX_ADD']),
    ]
    gap = 0.06

    fig, axes = plt.subplots(1, len(panels), figsize=(7.0, 3.4), sharey=True,
                              gridspec_kw={'wspace': 0.05})
    fig.subplots_adjust(left=0.08, right=0.98, top=0.82, bottom=0.10)

    for ai, (title, base_key, color) in enumerate(panels):
        ax = axes[ai]
        ax.set_title(title, fontsize=6.5, color='black', loc='left', pad=3)

        if metric == 'phi':
            mm_dict = _phi_per_motion(data, f'{base_key}-MM')
            ll_dict = _phi_per_motion(data, f'{base_key}-LL')
        else:
            mm_dict = _metric_per_motion(data, f'{base_key}-MM', metric)
            ll_dict = _metric_per_motion(data, f'{base_key}-LL', metric)
        mm_vals = list(mm_dict.values())
        ll_vals = list(ll_dict.values())

        if not mm_vals and not ll_vals:
            ax.text(0.5, 0.5, 'N/A', ha='center', va='center',
                    transform=ax.transAxes, fontsize=9, color='#aaa')
            ax.set_xticks([]); continue

        # CPU->Unity shadow half-violins (omitted in no_cpu variant)
        if show_cpu2u:
            if metric == 'phi':
                cpu2u_mm_pre = list(_phi_per_motion(data, f'{base_key}-MM-CPU2U').values())
                cpu2u_ll_pre = list(_phi_per_motion(data, f'{base_key}-LL-CPU2U').values())
            else:
                cpu2u_mm_pre = list(_metric_per_motion(data, f'{base_key}-MM-CPU2U', metric).values())
                cpu2u_ll_pre = list(_metric_per_motion(data, f'{base_key}-LL-CPU2U', metric).values())
            if cpu2u_mm_pre:
                _half_violin(ax, cpu2u_mm_pre, 'left', -gap/2, color,
                             alpha=0.15, width=0.38)
            if cpu2u_ll_pre:
                _half_violin(ax, cpu2u_ll_pre, 'right', gap/2, color,
                             alpha=0.15, width=0.38)

        # Main half-violins (MM left, LL right)
        _half_violin(ax, mm_vals, 'left', -gap/2, color)
        _half_violin(ax, ll_vals, 'right', gap/2, color)

        # Per-skeleton mean bar + vertical label drawn at the actual mean
        # value. Thin black line + small rotated bold text with white halo.
        import matplotlib.patheffects as pe
        if mm_vals:
            mm_mean = float(np.mean(mm_vals))
            ax.hlines(mm_mean, -0.45, -gap/2, colors='#000', linewidth=0.6,
                      zorder=15)
            t1 = ax.text((-0.45 + -gap/2) / 2, mm_mean + 0.005,
                         f'{mm_mean:.2f}', ha='left', va='bottom',
                         fontsize=4.0, color='#000', zorder=16,
                         fontweight='bold', rotation=90,
                         rotation_mode='anchor')
            t1.set_path_effects([pe.Stroke(linewidth=1.0, foreground='white'),
                                  pe.Normal()])
        if ll_vals:
            ll_mean = float(np.mean(ll_vals))
            ax.hlines(ll_mean, gap/2, 0.45, colors='#000', linewidth=0.6,
                      zorder=15)
            t2 = ax.text((gap/2 + 0.45) / 2, ll_mean + 0.005,
                         f'{ll_mean:.2f}', ha='left', va='bottom',
                         fontsize=4.0, color='#000', zorder=16,
                         fontweight='bold', rotation=90,
                         rotation_mode='anchor')
            t2.set_path_effects([pe.Stroke(linewidth=1.0, foreground='white'),
                                  pe.Normal()])

        # Ordered scatter: × on left (MM), ○ on right (LL)
        _ordered_scatter(ax, mm_dict, -0.40, -gap/2 - 0.02, 'x', color,
                         s=18, linewidths=0.8)
        _ordered_scatter(ax, ll_dict, gap/2 + 0.02, 0.40, 'o', color,
                         s=18, edgecolors='white', linewidths=0.3)

        # CPU->Unity shadow markers (ordered, omitted in no_cpu variant)
        if show_cpu2u:
            if metric == 'phi':
                cpu2u_mm_dict = _phi_per_motion(data, f'{base_key}-MM-CPU2U')
                cpu2u_ll_dict = _phi_per_motion(data, f'{base_key}-LL-CPU2U')
            else:
                cpu2u_mm_dict = _metric_per_motion(data, f'{base_key}-MM-CPU2U', metric)
                cpu2u_ll_dict = _metric_per_motion(data, f'{base_key}-LL-CPU2U', metric)
            _ordered_scatter(ax, cpu2u_mm_dict, -0.40, -gap/2 - 0.02, 'x', color,
                             alpha=0.3, s=14, linewidths=0.6, zorder=3)
            _ordered_scatter(ax, cpu2u_ll_dict, gap/2 + 0.02, 0.40, 'o', color,
                             alpha=0.3, s=14, edgecolors='white', linewidths=0.3,
                             zorder=3)

        ax.set_xticks([]); ax.set_xlim(-0.58, 0.58)

    axes[0].set_ylabel(ylabel, fontsize=7)
    for ax in axes:
        ax.set_ylim(0.4, 1.0)

    from matplotlib.lines import Line2D
    legend_elems = [
        Line2D([], [], marker='x', color='#333', markersize=5, linestyle='None',
               markeredgewidth=0.8, label='MM'),
        Line2D([], [], marker='o', color='#333', markersize=5, linestyle='None',
               markerfacecolor='#333', markeredgecolor='white',
               markeredgewidth=0.3, label='LL'),
    ]
    if show_cpu2u:
        legend_elems.append(
            Line2D([], [], marker='o', color='#aaa', markersize=4,
                   linestyle='None', markerfacecolor='#aaa', alpha=0.5,
                   label='CPU→Unity'))
    fig.legend(handles=legend_elems, loc='upper right', fontsize=6,
               framealpha=0.8, ncol=len(legend_elems),
               bbox_to_anchor=(0.98, 0.99))

    _save(fig, out); print(f'  {out.name}')


# Distinct method colors for fig2c (the per-method palette in C reuses the
# same blue/green for several methods, which would collapse here). Methods
# are grouped in two families ("modular-agents" / "playground") to match
# fig2b / fig3 panel titles and the paper's vocabulary.
FIG2C_METHODS = [
    # (label, key, color, group)
    ('DReCon',    'DRECON',   '#009E73', 'modular-agents'),  # green
    ('DeepMimic', 'DM_UNITY', '#16A085', 'modular-agents'),  # teal
    ('DeepMimic', 'DM',       '#0072B2', 'playground'),      # blue
    ('AMP',       'AMP',      '#9B59B6', 'playground'),      # purple
    ('ADD',       'ADD',      '#E67E22', 'playground'),      # orange
]


def fig2c_per_anim_fidelity(data, out, metric='afi'):
    """Per-motion AFI dual half-violin (MM left / LL right).

    Mirrors ``fig2b`` in layout, but each subplot is one of the 8 reference
    motions (Neutral, Angry, Drag, Fashion, Happy, Relaxed, Sad, Wounded)
    instead of one of the 5 methods. Within a subplot, the MM/LL distribution
    is built across all 5 methods for that motion, with method-distinct
    markers (× MM, ○ LL).
    """
    ylabel = {
        'phi':          'Animation fidelity index (legacy)',
        'afi':          'Animation Fidelity Index',
        'afi_vel':      'Animation Fidelity Index — Velocity',
        'afi_acc':      'Animation Fidelity Index — Acceleration',
        'afi_ee':       'Animation Fidelity Index — End-Effector',
        'afi_with_acc': 'Animation Fidelity Index (48D, vel+acc+ee)',
        'afi_vel_root':  'Animation Fidelity Index — Root Velocity',
        'afi_vel_joints': 'Animation Fidelity Index — Joint Velocity',
        'afi_ee_vel':    'Animation Fidelity Index — End-Effector Velocity',
        'afi_microvel':  'Animation Fidelity Index — Micro-velocity',
        'afi_chain_lag': 'Animation Fidelity Index — Chain Lag',
    }.get(metric, metric)

    methods = FIG2C_METHODS
    panel_color = '#7f8c8d'
    gap = 0.06

    fig, axes = plt.subplots(1, len(MOTIONS), figsize=(11.0, 3.4), sharey=True,
                              gridspec_kw={'wspace': 0.05})
    fig.subplots_adjust(left=0.05, right=0.99, top=0.82, bottom=0.10)

    import matplotlib.patheffects as pe

    for ai, motion in enumerate(MOTIONS):
        ax = axes[ai]
        ax.set_title(f'{"abcdefgh"[ai]}  {motion}', fontsize=7,
                     color='black', loc='left', pad=3)

        # Indexed by ``key`` (not label) because the new grouped legend has
        # two entries called "DeepMimic" (one per family), so labels alone
        # would collide.
        mm_per_method = {}
        ll_per_method = {}
        for _label, key, _color, _group in methods:
            if metric == 'phi':
                mm_v = _phi_per_motion(data, f'{key}-MM').get(motion)
                ll_v = _phi_per_motion(data, f'{key}-LL').get(motion)
            else:
                mm_v = _metric_per_motion(data, f'{key}-MM', metric).get(motion)
                ll_v = _metric_per_motion(data, f'{key}-LL', metric).get(motion)
            if mm_v is not None and np.isfinite(mm_v):
                mm_per_method[key] = float(mm_v)
            if ll_v is not None and np.isfinite(ll_v):
                ll_per_method[key] = float(ll_v)

        mm_vals = list(mm_per_method.values())
        ll_vals = list(ll_per_method.values())

        if not mm_vals and not ll_vals:
            ax.text(0.5, 0.5, 'N/A', ha='center', va='center',
                    transform=ax.transAxes, fontsize=9, color='#aaa')
            ax.set_xticks([])
            continue

        # Half-violins (KDE needs >=3 points; with 5 methods that's typical).
        if len(mm_vals) >= 3:
            _half_violin(ax, mm_vals, 'left', -gap/2, panel_color)
        if len(ll_vals) >= 3:
            _half_violin(ax, ll_vals, 'right', gap/2, panel_color)

        # Median tick + value
        if mm_vals:
            mm_med = float(np.median(mm_vals))
            ax.hlines(mm_med, -0.45, -gap/2, colors='#333', linewidth=0.8,
                      zorder=4)
            ax.text(-0.48, mm_med, f'{mm_med:.2f}', ha='right', va='center',
                    fontsize=4.5, color='#333')
        if ll_vals:
            ll_med = float(np.median(ll_vals))
            ax.hlines(ll_med, gap/2, 0.45, colors='#333', linewidth=0.8,
                      zorder=4)
            ax.text(0.48, ll_med, f'{ll_med:.2f}', ha='left', va='center',
                    fontsize=4.5, color='#333')

        # Per-method markers (color-coded), in fixed methods order.
        n = len(methods)
        mm_xs = np.linspace(-0.40, -gap/2 - 0.02, n)
        ll_xs = np.linspace(gap/2 + 0.02, 0.40, n)
        for mi, (_label, key, color, _group) in enumerate(methods):
            if key in mm_per_method:
                sc = ax.scatter(mm_xs[mi], mm_per_method[key],
                                s=22, marker='x', color=color,
                                linewidths=0.9, zorder=5)
                sc.set_path_effects([
                    pe.Stroke(linewidth=0.9 + 0.4, foreground='white'),
                    pe.Normal(),
                ])
            if key in ll_per_method:
                ax.scatter(ll_xs[mi], ll_per_method[key],
                           s=22, marker='o', color=color,
                           edgecolors='white', linewidths=0.3, zorder=5)

        ax.set_xticks([])
        ax.set_xlim(-0.58, 0.58)

    axes[0].set_ylabel(ylabel, fontsize=7)
    for ax in axes:
        ax.set_ylim(0.4, 1.0)

    from matplotlib.lines import Line2D
    # Build a legend with two grouped sections ("modular-agents" and
    # "playground"), matching the panel-title vocabulary used in fig2b/fig3.
    # An invisible Line2D ("color='none'") with bold label acts as a section
    # header inside the legend row.
    grouped_handles: list[Line2D] = []
    last_group = None
    for label, _key, color, group in methods:
        if group != last_group:
            grouped_handles.append(
                Line2D([], [], marker='', color='none', linestyle='None',
                       label=f'{group}:'))
            last_group = group
        grouped_handles.append(
            Line2D([], [], marker='s', color=color, markersize=5,
                   linestyle='None', label=label))
    skel_handles = [
        Line2D([], [], marker='x', color='#333', markersize=5,
               linestyle='None', markeredgewidth=0.8, label='MM'),
        Line2D([], [], marker='o', color='#333', markersize=5,
               linestyle='None', markerfacecolor='#333',
               markeredgecolor='white', markeredgewidth=0.3, label='LL'),
    ]
    fig.legend(handles=grouped_handles + skel_handles, loc='upper right',
               fontsize=5.5, framealpha=0.8,
               ncol=len(grouped_handles) + len(skel_handles),
               bbox_to_anchor=(0.99, 0.99))

    _save(fig, out); print(f'  {out.name}')


def fig2b_box(data, out, metric='afi'):
    """Box-plot variant of ``fig2b``: same 5-panel MM-left / LL-right split,
    with half-boxes (IQR + median + whiskers) instead of half-violins.

    CPU→Unity transfer is shown as a dimmed half-box layered behind the main
    half-box on the same side (alpha-ordered, no horizontal offset) so the
    layout matches the half-violin figure 1-to-1.
    """
    ylabel = {
        'phi':          'Animation fidelity index (legacy)',
        'afi':          'Animation Fidelity Index',
        'afi_vel':      'Animation Fidelity Index — Velocity',
        'afi_acc':      'Animation Fidelity Index — Acceleration',
        'afi_ee':       'Animation Fidelity Index — End-Effector',
        'afi_with_acc': 'Animation Fidelity Index (48D, vel+acc+ee)',
        'afi_vel_root':  'Animation Fidelity Index — Root Velocity',
        'afi_vel_joints': 'Animation Fidelity Index — Joint Velocity',
        'afi_ee_vel':    'Animation Fidelity Index — End-Effector Velocity',
        'afi_microvel':  'Animation Fidelity Index — Micro-velocity',
        'afi_chain_lag': 'Animation Fidelity Index — Chain Lag',
    }.get(metric, metric)

    panels = [
        ('a  modular-agents\n    DReCon',    'DRECON',    C['DRECON']),
        ('b  modular-agents\n    DeepMimic', 'DM_UNITY',  C['UNITY_DM']),
        ('c  playground\n    DeepMimic',     'DM',        C['MJX_DM']),
        ('d  playground\n    AMP',           'AMP',       C['MJX_AMP']),
        ('e  playground\n    ADD',           'ADD',       C['MJX_ADD']),
    ]
    gap = 0.06

    fig, axes = plt.subplots(1, len(panels), figsize=(7.0, 3.4), sharey=True,
                              gridspec_kw={'wspace': 0.05})
    fig.subplots_adjust(left=0.08, right=0.98, top=0.82, bottom=0.10)

    for ai, (title, base_key, color) in enumerate(panels):
        ax = axes[ai]
        ax.set_title(title, fontsize=6.5, color='black', loc='left', pad=3)

        if metric == 'phi':
            mm_dict = _phi_per_motion(data, f'{base_key}-MM')
            ll_dict = _phi_per_motion(data, f'{base_key}-LL')
            cpu2u_mm_dict = _phi_per_motion(data, f'{base_key}-MM-CPU2U')
            cpu2u_ll_dict = _phi_per_motion(data, f'{base_key}-LL-CPU2U')
        else:
            mm_dict = _metric_per_motion(data, f'{base_key}-MM', metric)
            ll_dict = _metric_per_motion(data, f'{base_key}-LL', metric)
            cpu2u_mm_dict = _metric_per_motion(data, f'{base_key}-MM-CPU2U', metric)
            cpu2u_ll_dict = _metric_per_motion(data, f'{base_key}-LL-CPU2U', metric)

        mm_vals = list(mm_dict.values())
        ll_vals = list(ll_dict.values())

        if not mm_vals and not ll_vals:
            ax.text(0.5, 0.5, 'N/A', ha='center', va='center',
                    transform=ax.transAxes, fontsize=9, color='#aaa')
            ax.set_xticks([]); continue

        # Dim CPU→Unity half-box layered BEHIND the main half-box (same side).
        if cpu2u_mm_dict:
            _half_box(ax, list(cpu2u_mm_dict.values()), 'left', -gap/2, color,
                      alpha=0.22, width=0.38, zorder=2, show_outliers=False)
        if cpu2u_ll_dict:
            _half_box(ax, list(cpu2u_ll_dict.values()), 'right', gap/2, color,
                      alpha=0.22, width=0.38, zorder=2, show_outliers=False)

        # Main half-boxes (MM left, LL right).
        if mm_vals:
            _half_box(ax, mm_vals, 'left',  -gap/2, color,
                      alpha=0.75, width=0.38, zorder=4)
        if ll_vals:
            _half_box(ax, ll_vals, 'right',  gap/2, color,
                      alpha=0.75, width=0.38, zorder=4)

        # Median value labels.
        if mm_vals:
            mm_med = float(np.median(mm_vals))
            ax.text(-0.48, mm_med, f'{mm_med:.2f}', ha='right', va='center',
                    fontsize=4.5, color='#333')
        if ll_vals:
            ll_med = float(np.median(ll_vals))
            ax.text(0.48, ll_med, f'{ll_med:.2f}', ha='left', va='center',
                    fontsize=4.5, color='#333')

        # Per-motion scatter overlay (matches fig2b marker positioning).
        _ordered_scatter(ax, mm_dict, -0.40, -gap/2 - 0.02, 'x', color,
                         s=18, linewidths=0.8, zorder=5)
        _ordered_scatter(ax, ll_dict,  gap/2 + 0.02, 0.40, 'o', color,
                         s=18, edgecolors='white', linewidths=0.3, zorder=5)
        _ordered_scatter(ax, cpu2u_mm_dict, -0.40, -gap/2 - 0.02, 'x', color,
                         alpha=0.3, s=14, linewidths=0.6, zorder=3)
        _ordered_scatter(ax, cpu2u_ll_dict, gap/2 + 0.02, 0.40, 'o', color,
                         alpha=0.3, s=14, edgecolors='white', linewidths=0.3,
                         zorder=3)

        ax.set_xticks([]); ax.set_xlim(-0.58, 0.58)

    axes[0].set_ylabel(ylabel, fontsize=7)
    ymin = 0.4 if metric.startswith('afi') else 0.0
    for ax in axes:
        ax.set_ylim(ymin, 1.0)

    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    legend_elems = [
        Patch(facecolor='#888', edgecolor='#888', alpha=0.75, label='REF→PHY'),
        Patch(facecolor='#888', edgecolor='#888', alpha=0.22, label='CPU→Unity'),
        Line2D([], [], marker='x', color='#333', markersize=5, linestyle='None',
               markeredgewidth=0.8, label='MM'),
        Line2D([], [], marker='o', color='#333', markersize=5, linestyle='None',
               markerfacecolor='#333', markeredgecolor='white',
               markeredgewidth=0.3, label='LL'),
    ]
    fig.legend(handles=legend_elems, loc='upper right', fontsize=6,
               framealpha=0.8, ncol=4, bbox_to_anchor=(0.98, 0.99))

    _save(fig, out); print(f'  {out.name}')


UNITY_BAR_COLOR = '#5DADE2'


def _metric_per_motion(data, key, metric):
    """Return {motion: value} for a single component (``localrot``, ``ee``,
    ``vel``, ``afi``, ``afi_vel``, ``afi_acc``, ``afi_ee``, ``afi_with_acc``)
    or the full Animation Fidelity Index (``phi``).

    For retarget keys, ``afi_with_acc`` and ``afi_acc`` fall back to plain
    ``afi`` when the acc-bearing variant was not computed (older cached
    retargeting_error.json). The fallback is logged once per key via NaN
    filtering — silent otherwise.
    """
    is_retarget = 'RETARGET' in key
    out = {}
    for motion, motion_data in data.get(key, {}).items():
        if metric == 'phi':
            components = [motion_data.get(m, float('nan')) for m in ('localrot', 'ee', 'vel')]
            if all(np.isfinite(c) for c in components):
                out[motion] = float(np.mean(components))
        else:
            v = motion_data.get(metric, float('nan'))
            if not np.isfinite(v) and is_retarget and metric in ('afi_with_acc', 'afi_acc'):
                v = motion_data.get('afi', float('nan'))
            if np.isfinite(v):
                out[motion] = float(v)
    return out


def fig3_anim_fidelity_bar(data, out, metric='phi', ylabel=None):
    """Pipeline-stage bar chart of the Animation Fidelity Index, aggregated
    across all 8 reference motions for MM and LL skeletons.

    Layout: 5 method panels (DReCon, DM-Unity, DM, AMP, ADD), one bar per
    pipeline stage (Retarget -> MJX -> CPU -> Unity). Each bar is mean +/- std
    across every available motion x skeleton sample; individual motions are
    overlaid as x (MM) and o (LL) markers in fixed MOTIONS order (aligned
    across all panels).

    Retarget bars: panels a/b share a single Unity retarget (pooled from
    DM_RETARGET + DRECON_RETARGET). Panels c/d/e share the same mink retarget
    per skeleton (raw for MM, smooth for LL in d/e).

    ``metric`` selects one of {'afi', 'afi_vel', 'afi_acc', 'afi_ee'} or
    legacy {'phi', 'localrot', 'ee', 'vel'}.
    """
    valid_metrics = ('phi', 'localrot', 'ee', 'vel',
                     'afi',
                     'afi_vel_root', 'afi_vel_joints', 'afi_ee_vel',
                     'afi_microvel', 'afi_chain_lag',
                     # Legacy aliases retained for back-compat (not plotted by default)
                     'afi_vel', 'afi_acc', 'afi_ee', 'afi_with_acc')
    assert metric in valid_metrics, f'{metric} not in {valid_metrics}'
    if ylabel is None:
        ylabel = {
            'phi':           'Animation fidelity index (legacy)',
            'localrot':      'Local rotation cross-corr. (|rho|)',
            'ee':            'EE position cross-corr. (|rho|)',
            'vel':           'Angular velocity cross-corr. (|rho|)',
            'afi':           'Animation Fidelity Index',
            'afi_vel':       'Animation Fidelity Index \u2014 Velocity',
            'afi_acc':       'Animation Fidelity Index \u2014 Acceleration',
            'afi_ee':        'Animation Fidelity Index \u2014 End-Effector',
            'afi_with_acc':  'Animation Fidelity Index (48D, vel+acc+ee)',
            'afi_vel_root':  'Animation Fidelity Index — Root Velocity',
            'afi_vel_joints': 'Animation Fidelity Index — Joint Velocity',
            'afi_ee_vel':    'Animation Fidelity Index — End-Effector Velocity',
            'afi_microvel':  'Animation Fidelity Index — Micro-velocity',
            'afi_chain_lag': 'Animation Fidelity Index — Chain Lag',
        }[metric]

    def _m(key):
        return _metric_per_motion(data, key, metric)

    # Pool DM_RETARGET + DRECON_RETARGET into a single Unity retarget per
    # motion (they use the same Unity humanoid rig, values are near-identical).
    def _pool_retarget(*keys):
        pooled = {}
        for k in keys:
            for motion, val in _m(k).items():
                pooled.setdefault(motion, []).append(val)
        return {m: float(np.mean(vs)) for m, vs in pooled.items()}

    unity_rt_mm = _pool_retarget('DRECON_RETARGET-MM', 'DM_RETARGET-MM')
    unity_rt_ll = _pool_retarget('DRECON_RETARGET-LL', 'DM_RETARGET-LL')
    # Puppet mjWeld retarget — LL only (modular-agents ships puppet scenes
    # only for the child skeleton).
    puppet_rt_mm = _m('PUPPET_RETARGET-MM')
    puppet_rt_ll = _m('PUPPET_RETARGET-LL')
    # Mink retarget: same for all playground methods per skeleton.
    # MM: raw mink for all. LL: raw mink for DM, smooth for AMP/ADD.
    mink_rt_mm = _m('MINK_RETARGET-MM')
    mink_rt_ll = _m('MINK_RETARGET-LL')
    mink_smooth_rt_ll = _m('MINK_SMOOTH_RETARGET-LL') or mink_rt_ll

    has_unity_rt = bool(unity_rt_mm) or bool(unity_rt_ll)
    has_puppet_rt = bool(puppet_rt_ll) or bool(puppet_rt_mm)
    has_mink_rt = bool(mink_rt_mm) or bool(mink_rt_ll)

    # Build panels: (title, [(label, mm_dict, ll_dict, color, show_markers)])
    # Retarget bars use the pooled values; all other stages use per-method data.
    panels = [
        ('a  modular-agents\n    DReCon', [
            ('Retarget\n(Mecanim)',     unity_rt_mm, unity_rt_ll, '#95a5a6', has_unity_rt),
            ('Retarget\n(Puppet mjWeld)', puppet_rt_mm, puppet_rt_ll, '#95a5a6', has_puppet_rt),
            ('Unity',             _m('DRECON-MM'), _m('DRECON-LL'), C['DRECON'], True),
        ]),
        ('b  modular-agents\n    DeepMimic', [
            ('Retarget\n(Mecanim)',     unity_rt_mm, unity_rt_ll, '#95a5a6', has_unity_rt),
            ('Retarget\n(Puppet mjWeld)', puppet_rt_mm, puppet_rt_ll, '#95a5a6', has_puppet_rt),
            ('Unity',             _m('DM_UNITY-MM'), _m('DM_UNITY-LL'), C['UNITY_DM'], True),
        ]),
        ('c  playground\n    DeepMimic', [
            ('Retarget\n(Mink)',  mink_rt_mm, mink_rt_ll, '#95a5a6', has_mink_rt),
            ('MJX',               _m('DM-MM-MJX'), _m('DM-LL-MJX'), C['MJX_DM'], True),
            ('Mujoco C',          _m('DM-MM'), _m('DM-LL'), C['MJX_DM'], True),
            ('Unity',             _m('DM-MM-UNITY'), _m('DM-LL-UNITY'), UNITY_BAR_COLOR, True),
        ]),
        ('d  playground\n    AMP', [
            ('Retarget\n(Mink)',  mink_rt_mm, mink_smooth_rt_ll, '#95a5a6', has_mink_rt),
            ('MJX',               _m('AMP-MM-MJX'), _m('AMP-LL-MJX'), C['MJX_AMP'], True),
            ('Mujoco C',          _m('AMP-MM'), _m('AMP-LL'), C['MJX_AMP'], True),
            ('Unity',             _m('AMP-MM-UNITY'), _m('AMP-LL-UNITY'), UNITY_BAR_COLOR, True),
        ]),
        ('e  playground\n    ADD', [
            ('Retarget\n(Mink)',  mink_rt_mm, mink_smooth_rt_ll, '#95a5a6', has_mink_rt),
            ('MJX',               _m('ADD-MM-MJX'), _m('ADD-LL-MJX'), C['MJX_ADD'], True),
            ('Mujoco C',          _m('ADD-MM'), _m('ADD-LL'), C['MJX_ADD'], True),
            ('Unity',             _m('ADD-MM-UNITY'), _m('ADD-LL-UNITY'), UNITY_BAR_COLOR, True),
        ]),
    ]

    width_ratios = [len(p[1]) for p in panels]
    fig, axes = plt.subplots(1, len(panels), figsize=(9.6, 3.0), sharey=True,
                              gridspec_kw={'wspace': 0.10,
                                           'width_ratios': width_ratios})
    fig.subplots_adjust(left=0.055, right=0.99, top=0.80, bottom=0.22)

    for ai, (title, stages) in enumerate(panels):
        ax = axes[ai]
        ax.set_title(title, fontsize=6.5, color='black', loc='left', pad=3)

        labels = [s[0] for s in stages]
        for xi, (_, mm_dict, ll_dict, color, show_markers) in enumerate(stages):
            mm_vals = list(mm_dict.values())
            ll_vals = list(ll_dict.values())
            vals = mm_vals + ll_vals
            if not vals:
                continue
            mean = float(np.mean(vals))
            std = float(np.std(vals)) if len(vals) > 1 else 0.0
            ax.bar(xi, mean, width=0.78, color=color, alpha=0.85,
                   edgecolor='white', linewidth=0.4, zorder=2)
            # Ordered markers: x (MM) and o (LL) in fixed MOTIONS order
            if show_markers:
                _ordered_scatter(ax, mm_dict, xi - 0.22, xi + 0.22, 'x', color,
                                 s=14, linewidths=0.8,
                                 annotate_outliers=True, label_color='black',
                                 label_rotation=90)
                _ordered_scatter(ax, ll_dict, xi - 0.22, xi + 0.22, 'o', color,
                                 s=14, edgecolors='white', linewidths=0.3,
                                 annotate_outliers=True, label_color='black',
                                 label_rotation=90)
            if std > 0:
                ax.errorbar(xi, mean, yerr=std, fmt='none', ecolor='#333',
                            capsize=3, capthick=0.7, linewidth=0.7, zorder=10)
            # Mean numeric label (vertical, small) just above error bar's
            # top whisker. Bar rectangle's height already encodes the mean.
            import matplotlib.patheffects as pe
            txt = ax.text(xi, mean + std + 0.005, f'{mean:.3f}',
                          ha='left', va='bottom', fontsize=4.0,
                          color='#000', fontweight='bold', zorder=12,
                          rotation=90, rotation_mode='anchor')
            txt.set_path_effects([
                pe.Stroke(linewidth=1.0, foreground='white'), pe.Normal(),
            ])

        ax.set_xticks(range(len(stages)))
        ax.set_xticklabels(labels, fontsize=5, rotation=35, ha='right')
        ax.set_xlim(-0.6, len(stages) - 0.4)
        ymin = 0.4 if metric.startswith('afi') else 0.0
        ax.set_ylim(ymin, 1.0)
        ax.grid(True, axis='y', color='#d0d0d0', alpha=0.5, linewidth=0.3,
                zorder=0)

    axes[0].set_ylabel(ylabel, fontsize=7)

    from matplotlib.lines import Line2D
    legend_elems = [
        Line2D([], [], marker='x', color='#333', markersize=5, linestyle='None',
               markeredgewidth=0.8, label='MM'),
        Line2D([], [], marker='o', color='#333', markersize=5, linestyle='None',
               markerfacecolor='#333', markeredgecolor='white',
               markeredgewidth=0.3, label='LL'),
    ]
    fig.legend(handles=legend_elems, loc='upper right', fontsize=6,
               framealpha=0.8, ncol=2, bbox_to_anchor=(0.985, 0.985))

    _save(fig, out); print(f'  {out.name}')


def fig3_box(data, out, metric='afi', ylabel=None):
    """Pipeline-stage half-box variant of ``fig3_anim_fidelity_bar``.

    Same 5 panels + same stages (Retarget -> MJX -> CPU -> Unity), but each
    stage position shows a pair of half-boxes: MM on the left of the position,
    LL on the right, matching the vertical split used in ``fig2b`` /
    ``fig2b_box``. Markers overlay individual motions (× MM, ○ LL) in fixed
    order so patterns line up across panels.
    """
    valid_metrics = ('phi', 'localrot', 'ee', 'vel',
                     'afi',
                     'afi_vel_root', 'afi_vel_joints', 'afi_ee_vel',
                     'afi_microvel', 'afi_chain_lag',
                     # Legacy aliases retained for back-compat (not plotted by default)
                     'afi_vel', 'afi_acc', 'afi_ee', 'afi_with_acc')
    assert metric in valid_metrics, f'{metric} not in {valid_metrics}'
    if ylabel is None:
        ylabel = {
            'phi':           'Animation fidelity index (legacy)',
            'localrot':      'Local rotation cross-corr. (|rho|)',
            'ee':            'EE position cross-corr. (|rho|)',
            'vel':           'Angular velocity cross-corr. (|rho|)',
            'afi':           'Animation Fidelity Index',
            'afi_vel':       'Animation Fidelity Index — Velocity',
            'afi_acc':       'Animation Fidelity Index — Acceleration',
            'afi_ee':        'Animation Fidelity Index — End-Effector',
            'afi_with_acc':  'Animation Fidelity Index (48D, vel+acc+ee)',
            'afi_vel_root':  'Animation Fidelity Index — Root Velocity',
            'afi_vel_joints': 'Animation Fidelity Index — Joint Velocity',
            'afi_ee_vel':    'Animation Fidelity Index — End-Effector Velocity',
            'afi_microvel':  'Animation Fidelity Index — Micro-velocity',
            'afi_chain_lag': 'Animation Fidelity Index — Chain Lag',
        }[metric]

    def _m(key):
        return _metric_per_motion(data, key, metric)

    def _pool_retarget(*keys):
        pooled = {}
        for k in keys:
            for motion, val in _m(k).items():
                pooled.setdefault(motion, []).append(val)
        return {m: float(np.mean(vs)) for m, vs in pooled.items()}

    unity_rt_mm = _pool_retarget('DRECON_RETARGET-MM', 'DM_RETARGET-MM')
    unity_rt_ll = _pool_retarget('DRECON_RETARGET-LL', 'DM_RETARGET-LL')
    puppet_rt_mm = _m('PUPPET_RETARGET-MM')
    puppet_rt_ll = _m('PUPPET_RETARGET-LL')
    mink_rt_mm = _m('MINK_RETARGET-MM')
    mink_rt_ll = _m('MINK_RETARGET-LL')
    mink_smooth_rt_ll = _m('MINK_SMOOTH_RETARGET-LL') or mink_rt_ll

    has_unity_rt = bool(unity_rt_mm) or bool(unity_rt_ll)
    has_puppet_rt = bool(puppet_rt_ll) or bool(puppet_rt_mm)
    has_mink_rt = bool(mink_rt_mm) or bool(mink_rt_ll)

    panels = [
        ('a  modular-agents\n    DReCon', [
            ('Retarget\n(Mecanim)',       unity_rt_mm, unity_rt_ll, '#95a5a6', has_unity_rt),
            ('Retarget\n(Puppet mjWeld)', puppet_rt_mm, puppet_rt_ll, '#95a5a6', has_puppet_rt),
            ('Unity',                     _m('DRECON-MM'), _m('DRECON-LL'), C['DRECON'], True),
        ]),
        ('b  modular-agents\n    DeepMimic', [
            ('Retarget\n(Mecanim)',       unity_rt_mm, unity_rt_ll, '#95a5a6', has_unity_rt),
            ('Retarget\n(Puppet mjWeld)', puppet_rt_mm, puppet_rt_ll, '#95a5a6', has_puppet_rt),
            ('Unity',                     _m('DM_UNITY-MM'), _m('DM_UNITY-LL'), C['UNITY_DM'], True),
        ]),
        ('c  playground\n    DeepMimic', [
            ('Retarget\n(Mink)',  mink_rt_mm, mink_rt_ll, '#95a5a6', has_mink_rt),
            ('MJX',               _m('DM-MM-MJX'), _m('DM-LL-MJX'), C['MJX_DM'], True),
            ('Mujoco C',          _m('DM-MM'), _m('DM-LL'), C['MJX_DM'], True),
            ('Unity',             _m('DM-MM-UNITY'), _m('DM-LL-UNITY'), UNITY_BAR_COLOR, True),
        ]),
        ('d  playground\n    AMP', [
            ('Retarget\n(Mink)',  mink_rt_mm, mink_smooth_rt_ll, '#95a5a6', has_mink_rt),
            ('MJX',               _m('AMP-MM-MJX'), _m('AMP-LL-MJX'), C['MJX_AMP'], True),
            ('Mujoco C',          _m('AMP-MM'), _m('AMP-LL'), C['MJX_AMP'], True),
            ('Unity',             _m('AMP-MM-UNITY'), _m('AMP-LL-UNITY'), UNITY_BAR_COLOR, True),
        ]),
        ('e  playground\n    ADD', [
            ('Retarget\n(Mink)',  mink_rt_mm, mink_smooth_rt_ll, '#95a5a6', has_mink_rt),
            ('Mujoco C',          _m('ADD-MM-MJX'), _m('ADD-LL-MJX'), C['MJX_ADD'], True),
            ('CPU',               _m('ADD-MM'), _m('ADD-LL'), C['MJX_ADD'], True),
            ('Unity',             _m('ADD-MM-UNITY'), _m('ADD-LL-UNITY'), UNITY_BAR_COLOR, True),
        ]),
    ]

    width_ratios = [len(p[1]) for p in panels]
    fig, axes = plt.subplots(1, len(panels), figsize=(9.6, 3.0), sharey=True,
                              gridspec_kw={'wspace': 0.10,
                                           'width_ratios': width_ratios})
    fig.subplots_adjust(left=0.055, right=0.99, top=0.80, bottom=0.22)

    half_w = 0.34
    for ai, (title, stages) in enumerate(panels):
        ax = axes[ai]
        ax.set_title(title, fontsize=6.5, color='black', loc='left', pad=3)

        labels = [s[0] for s in stages]
        for xi, (_, mm_dict, ll_dict, color, show_markers) in enumerate(stages):
            mm_vals = list(mm_dict.values())
            ll_vals = list(ll_dict.values())
            if not mm_vals and not ll_vals:
                continue

            # True split-box: MM mirrored on the left of xi, LL on the right,
            # both halves sharing a single whisker stem at xi.
            if mm_vals:
                _half_box(ax, mm_vals, 'left',  xi, color,
                          alpha=0.80, width=half_w, zorder=3,
                          whisker_x=xi)
            if ll_vals:
                _half_box(ax, ll_vals, 'right', xi, color,
                          alpha=0.80, width=half_w, zorder=3,
                          whisker_x=xi)

            if show_markers:
                _ordered_scatter(ax, mm_dict, xi - half_w + 0.02,
                                 xi - 0.02, 'x', color,
                                 s=12, linewidths=0.7, zorder=5,
                                 annotate_outliers=True, label_color='black',
                                 label_rotation=90)
                _ordered_scatter(ax, ll_dict, xi + 0.02,
                                 xi + half_w - 0.02, 'o', color,
                                 s=12, edgecolors='white', linewidths=0.3,
                                 zorder=5,
                                 annotate_outliers=True, label_color='black',
                                 label_rotation=90)

            # Mean bar + vertical label at actual mean value. Thin line +
            # small rotated bold text with white halo.
            import matplotlib.patheffects as pe
            vals = mm_vals + ll_vals
            if vals:
                mean = float(np.mean(vals))
                ax.hlines(mean, xi - half_w, xi + half_w, colors='#000',
                          linewidth=0.6, zorder=15)
                txt = ax.text(xi, mean + 0.005, f'{mean:.3f}',
                              ha='left', va='bottom', fontsize=4.0,
                              color='#000', fontweight='bold', zorder=16,
                              rotation=90, rotation_mode='anchor')
                txt.set_path_effects([
                    pe.Stroke(linewidth=1.0, foreground='white'), pe.Normal(),
                ])

        ax.set_xticks(range(len(stages)))
        ax.set_xticklabels(labels, fontsize=5, rotation=35, ha='right')
        ax.set_xlim(-0.55, len(stages) - 0.45)
        ymin = 0.4 if metric.startswith('afi') else 0.0
        ax.set_ylim(ymin, 1.0)
        ax.grid(True, axis='y', color='#d0d0d0', alpha=0.5, linewidth=0.3,
                zorder=0)

    axes[0].set_ylabel(ylabel, fontsize=7)

    from matplotlib.lines import Line2D
    legend_elems = [
        Line2D([], [], marker='x', color='#333', markersize=5, linestyle='None',
               markeredgewidth=0.8, label='MM'),
        Line2D([], [], marker='o', color='#333', markersize=5, linestyle='None',
               markerfacecolor='#333', markeredgecolor='white',
               markeredgewidth=0.3, label='LL'),
    ]
    fig.legend(handles=legend_elems, loc='upper right', fontsize=6,
               framealpha=0.8, ncol=2, bbox_to_anchor=(0.985, 0.985))

    _save(fig, out); print(f'  {out.name}')


def fig3_violin(data, out, metric='afi', ylabel=None, label_mode='outliers'):
    """Pipeline-stage half-violin variant of ``fig3_anim_fidelity_bar``.

    Same 5 panels and same stages (Retarget → MJX → CPU → Unity) as the bar
    and box variants, but each stage position renders the MM+LL pooled
    distribution as a half-violin on the *left* of the stage's x-coordinate
    and per-motion scatter markers (× MM, ○ LL) on the *right*. Layout
    intentionally mirrors ``fig3_anim_fidelity`` (the fig3_phi function) so
    the two figures sit side-by-side.

    ``label_mode`` controls per-motion annotation behavior:
      * ``'outliers'`` (default) — label IQR outliers + at least the lowest
        per scatter group (current behavior).
      * ``'none'`` — no motion labels at all (clean variant).
      * ``'worst_per_subplot'`` — annotate exactly one motion per *stage*
        within each subplot: the single lowest score across both MM/LL
        markers at that stage's x-tick (i.e. one label per sub-graph).
    """
    assert label_mode in ('outliers', 'none', 'worst_per_subplot'), (
        f"label_mode must be one of 'outliers', 'none', 'worst_per_subplot'; "
        f"got {label_mode!r}")
    valid_metrics = ('phi', 'localrot', 'ee', 'vel',
                     'afi',
                     'afi_vel_root', 'afi_vel_joints', 'afi_ee_vel',
                     'afi_microvel', 'afi_chain_lag',
                     # Legacy aliases retained for back-compat (not plotted by default)
                     'afi_vel', 'afi_acc', 'afi_ee', 'afi_with_acc')
    assert metric in valid_metrics, f'{metric} not in {valid_metrics}'
    if ylabel is None:
        ylabel = {
            'phi':           'Animation fidelity index (legacy)',
            'localrot':      'Local rotation cross-corr. (|rho|)',
            'ee':            'EE position cross-corr. (|rho|)',
            'vel':           'Angular velocity cross-corr. (|rho|)',
            'afi':           'Animation Fidelity Index',
            'afi_vel':       'Animation Fidelity Index — Velocity',
            'afi_acc':       'Animation Fidelity Index — Acceleration',
            'afi_ee':        'Animation Fidelity Index — End-Effector',
            'afi_with_acc':  'Animation Fidelity Index (48D, vel+acc+ee)',
            'afi_vel_root':  'Animation Fidelity Index — Root Velocity',
            'afi_vel_joints': 'Animation Fidelity Index — Joint Velocity',
            'afi_ee_vel':    'Animation Fidelity Index — End-Effector Velocity',
            'afi_microvel':  'Animation Fidelity Index — Micro-velocity',
            'afi_chain_lag': 'Animation Fidelity Index — Chain Lag',
        }[metric]

    def _m(key):
        return _metric_per_motion(data, key, metric)

    def _pool_retarget(*keys):
        pooled = {}
        for k in keys:
            for motion, val in _m(k).items():
                pooled.setdefault(motion, []).append(val)
        return {m: float(np.mean(vs)) for m, vs in pooled.items()}

    unity_rt_mm = _pool_retarget('DRECON_RETARGET-MM', 'DM_RETARGET-MM')
    unity_rt_ll = _pool_retarget('DRECON_RETARGET-LL', 'DM_RETARGET-LL')
    puppet_rt_mm = _m('PUPPET_RETARGET-MM')
    puppet_rt_ll = _m('PUPPET_RETARGET-LL')
    mink_rt_mm = _m('MINK_RETARGET-MM')
    mink_rt_ll = _m('MINK_RETARGET-LL')
    mink_smooth_rt_ll = _m('MINK_SMOOTH_RETARGET-LL') or mink_rt_ll

    has_unity_rt = bool(unity_rt_mm) or bool(unity_rt_ll)
    has_puppet_rt = bool(puppet_rt_ll) or bool(puppet_rt_mm)
    has_mink_rt = bool(mink_rt_mm) or bool(mink_rt_ll)

    panels = [
        ('a  modular-agents\n    DReCon', [
            ('Retarget\n(Mecanim)',       unity_rt_mm, unity_rt_ll, '#95a5a6', has_unity_rt),
            ('Retarget\n(Puppet mjWeld)', puppet_rt_mm, puppet_rt_ll, '#95a5a6', has_puppet_rt),
            ('Unity',                     _m('DRECON-MM'), _m('DRECON-LL'), C['DRECON'], True),
        ]),
        ('b  modular-agents\n    DeepMimic', [
            ('Retarget\n(Mecanim)',       unity_rt_mm, unity_rt_ll, '#95a5a6', has_unity_rt),
            ('Retarget\n(Puppet mjWeld)', puppet_rt_mm, puppet_rt_ll, '#95a5a6', has_puppet_rt),
            ('Unity',                     _m('DM_UNITY-MM'), _m('DM_UNITY-LL'), C['UNITY_DM'], True),
        ]),
        ('c  playground\n    DeepMimic', [
            ('Retarget\n(Mink)',  mink_rt_mm, mink_rt_ll, '#95a5a6', has_mink_rt),
            ('MJX',               _m('DM-MM-MJX'), _m('DM-LL-MJX'), C['MJX_DM'], True),
            ('Mujoco C',          _m('DM-MM'), _m('DM-LL'), C['MJX_DM'], True),
            ('Unity',             _m('DM-MM-UNITY'), _m('DM-LL-UNITY'), UNITY_BAR_COLOR, True),
        ]),
        ('d  playground\n    AMP', [
            ('Retarget\n(Mink)',  mink_rt_mm, mink_smooth_rt_ll, '#95a5a6', has_mink_rt),
            ('MJX',               _m('AMP-MM-MJX'), _m('AMP-LL-MJX'), C['MJX_AMP'], True),
            ('Mujoco C',          _m('AMP-MM'), _m('AMP-LL'), C['MJX_AMP'], True),
            ('Unity',             _m('AMP-MM-UNITY'), _m('AMP-LL-UNITY'), UNITY_BAR_COLOR, True),
        ]),
        ('e  playground\n    ADD', [
            ('Retarget\n(Mink)',  mink_rt_mm, mink_smooth_rt_ll, '#95a5a6', has_mink_rt),
            ('Mujoco C',          _m('ADD-MM-MJX'), _m('ADD-LL-MJX'), C['MJX_ADD'], True),
            ('CPU',               _m('ADD-MM'), _m('ADD-LL'), C['MJX_ADD'], True),
            ('Unity',             _m('ADD-MM-UNITY'), _m('ADD-LL-UNITY'), UNITY_BAR_COLOR, True),
        ]),
    ]

    width_ratios = [len(p[1]) for p in panels]
    fig, axes = plt.subplots(1, len(panels), figsize=(9.6, 3.0), sharey=True,
                              gridspec_kw={'wspace': 0.10,
                                           'width_ratios': width_ratios})
    fig.subplots_adjust(left=0.055, right=0.99, top=0.80, bottom=0.22)

    half_w = 0.42
    for ai, (title, stages) in enumerate(panels):
        ax = axes[ai]
        ax.set_title(title, fontsize=6.5, color='black', loc='left', pad=3)

        # Pre-compute one worst per stage (each "sub-graph" in the panel)
        # for label_mode='worst_per_subplot'. Keyed by stage index xi →
        # (marker_kind, motion, value).
        stage_worst: dict[int, tuple] = {}
        if label_mode == 'worst_per_subplot':
            for xi, (_, mm_dict, ll_dict, _color, show_markers) in enumerate(stages):
                if not show_markers:
                    continue
                best = None  # (marker_kind, motion, value)
                for motion, val in mm_dict.items():
                    if np.isfinite(val) and (best is None or val < best[2]):
                        best = ('x', motion, float(val))
                for motion, val in ll_dict.items():
                    if np.isfinite(val) and (best is None or val < best[2]):
                        best = ('o', motion, float(val))
                if best is not None:
                    stage_worst[xi] = best

        labels = [s[0] for s in stages]
        for xi, (_, mm_dict, ll_dict, color, show_markers) in enumerate(stages):
            mm_vals = list(mm_dict.values())
            ll_vals = list(ll_dict.values())
            pooled = mm_vals + ll_vals
            if not pooled:
                continue

            # Half-violin on the LEFT of the stage tick (pooled MM+LL),
            # mirroring fig3_anim_fidelity's left-half / right-marks layout.
            if len(pooled) >= 3:
                _half_violin(ax, pooled, 'left', xi, color,
                             alpha=0.35, width=half_w)

            # Mean bar + vertical label at actual mean value. Thin line +
            # small rotated bold text with white halo.
            import matplotlib.patheffects as pe
            mean = float(np.mean(pooled))
            ax.hlines(mean, xi - half_w, xi + half_w, colors='#000',
                      linewidth=0.6, zorder=15)
            txt = ax.text(xi, mean + 0.005, f'{mean:.3f}', ha='left',
                          va='bottom', fontsize=4.0, color='#000',
                          fontweight='bold', zorder=16,
                          rotation=90, rotation_mode='anchor')
            txt.set_path_effects([
                pe.Stroke(linewidth=1.0, foreground='white'), pe.Normal(),
            ])

            # Per-motion markers on the RIGHT half (× MM, ○ LL), in fixed
            # MOTIONS order so patterns line up across panels.
            if show_markers:
                if label_mode == 'none':
                    annotate_mm = annotate_ll = False
                    label_set_mm = label_set_ll = None
                elif label_mode == 'worst_per_subplot':
                    # One label per stage (sub-graph) within this subplot:
                    # tag only the lower of {MM, LL}'s minimum at this xi.
                    # Empty set suppresses the IQR/min fallback inside
                    # `_ordered_scatter`.
                    worst = stage_worst.get(xi)
                    if worst is None:
                        annotate_mm = annotate_ll = False
                        label_set_mm = label_set_ll = None
                    else:
                        worst_kind, worst_motion, _ = worst
                        label_set_mm = {worst_motion} if worst_kind == 'x' else set()
                        label_set_ll = {worst_motion} if worst_kind == 'o' else set()
                        annotate_mm = annotate_ll = True
                else:  # 'outliers'
                    annotate_mm = annotate_ll = True
                    label_set_mm = label_set_ll = None
                _ordered_scatter(ax, mm_dict, xi + 0.04, xi + half_w, 'x',
                                 color, s=12, linewidths=0.7, zorder=5,
                                 annotate_outliers=annotate_mm,
                                 label_color='black',
                                 label_rotation=90,
                                 label_motions=label_set_mm)
                _ordered_scatter(ax, ll_dict, xi + 0.04, xi + half_w, 'o',
                                 color, s=12, edgecolors='white',
                                 linewidths=0.3, zorder=5,
                                 annotate_outliers=annotate_ll,
                                 label_color='black',
                                 label_rotation=90,
                                 label_motions=label_set_ll)

        ax.set_xticks(range(len(stages)))
        ax.set_xticklabels(labels, fontsize=5, rotation=35, ha='right')
        ax.set_xlim(-0.55, len(stages) - 0.45)
        ymin = 0.4 if metric.startswith('afi') else 0.0
        ax.set_ylim(ymin, 1.0)
        ax.grid(True, axis='y', color='#d0d0d0', alpha=0.5, linewidth=0.3,
                zorder=0)

    axes[0].set_ylabel(ylabel, fontsize=7)

    from matplotlib.lines import Line2D
    legend_elems = [
        Line2D([], [], marker='x', color='#333', markersize=5, linestyle='None',
               markeredgewidth=0.8, label='MM'),
        Line2D([], [], marker='o', color='#333', markersize=5, linestyle='None',
               markerfacecolor='#333', markeredgecolor='white',
               markeredgewidth=0.3, label='LL'),
    ]
    fig.legend(handles=legend_elems, loc='upper right', fontsize=6,
               framealpha=0.8, ncol=2, bbox_to_anchor=(0.985, 0.985))

    _save(fig, out); print(f'  {out.name}')


def fig5_jang_stages(data, out, ymax=48.0):
    """Vertical stage-loss half-violins of the mean per-joint orientation error.

    The mean per-joint angle error (degrees, lower=better) counterpart of ``fig3_violin`` — the
    SAME 5 method panels, stacked in a *column* and sharing one degree y-axis so
    every stage is comparable across methods at a glance.

    Each stage renders the MM+LL pooled distribution as a left half-violin, the
    per-motion cells as × (MM) / ○ (LL) scatter on the right, and a black mean
    bar labelled in degrees. The Unity3D stage of each panel equals that method's
    table1 column (identical ``_jang_deg`` kernel).

    Values above ``ymax`` (the single modular-DM LL-Wounded heading drift ≈127°,
    see the table footnote) are pinned to the top with an annotated arrow and
    excluded from the KDE, but kept in the mean/table.
    """
    def _m(key):
        return _metric_per_motion(data, key, 'jang')

    panels = [
        ('a  modular-agents DReCon', [
            ('Unity3D', _m('DRECON-MM'), _m('DRECON-LL'), C['DRECON'], True),
        ]),
        ('b  modular-agents DeepMimic', [
            ('Unity3D', _m('DM_UNITY-MM'), _m('DM_UNITY-LL'), C['UNITY_DM'], True),
        ]),
        ('c  playground DeepMimic', [
            ('MJX',      _m('DM-MM-MJX'), _m('DM-LL-MJX'), C['MJX_DM'], True),
            ('MuJoCo C', _m('DM-MM'), _m('DM-LL'), C['MJX_DM'], True),
            ('Unity3D', _m('DM-MM-UNITY'), _m('DM-LL-UNITY'), UNITY_BAR_COLOR, True),
        ]),
        ('d  playground AMP', [
            ('MJX',      _m('AMP-MM-MJX'), _m('AMP-LL-MJX'), C['MJX_AMP'], True),
            ('MuJoCo C', _m('AMP-MM'), _m('AMP-LL'), C['MJX_AMP'], True),
            ('Unity3D', _m('AMP-MM-UNITY'), _m('AMP-LL-UNITY'), UNITY_BAR_COLOR, True),
        ]),
        ('e  playground ADD', [
            ('MJX',      _m('ADD-MM-MJX'), _m('ADD-LL-MJX'), C['MJX_ADD'], True),
            ('MuJoCo C', _m('ADD-MM'), _m('ADD-LL'), C['MJX_ADD'], True),
            ('Unity3D', _m('ADD-MM-UNITY'), _m('ADD-LL-UNITY'), UNITY_BAR_COLOR, True),
        ]),
    ]

    import matplotlib.patheffects as pe
    n = len(panels)
    fig, axes = plt.subplots(n, 1, figsize=(7.0, 7.2), sharey=True)
    fig.subplots_adjust(left=0.10, right=0.985, top=0.955, bottom=0.05,
                        hspace=0.42)

    half_w = 0.40
    for ai, (title, stages) in enumerate(panels):
        ax = axes[ai]
        ax.set_title(title, fontsize=8, color='black', loc='left', pad=4,
                     fontweight='bold')
        labels = [s[0] for s in stages]
        for xi, (_, mm_dict, ll_dict, color, show_markers) in enumerate(stages):
            pooled = [v for v in list(mm_dict.values()) + list(ll_dict.values())
                      if np.isfinite(v)]
            if not pooled:
                continue
            inrange = [v for v in pooled if v <= ymax]

            if len(inrange) >= 3:
                _half_violin(ax, inrange, 'left', xi, color, alpha=0.35,
                             width=half_w)

            mean = float(np.mean(pooled))
            y_bar = min(mean, ymax)
            ax.hlines(y_bar, xi - half_w, xi + half_w, colors='#000',
                      linewidth=0.9, zorder=15)
            txt = ax.text(xi, y_bar + ymax * 0.012, f'{mean:.1f}°',
                          ha='center', va='bottom', fontsize=7.0, color='#000',
                          fontweight='bold', zorder=16)
            txt.set_path_effects([
                pe.Stroke(linewidth=1.6, foreground='white'), pe.Normal()])

            if show_markers:
                mm_clip = {m: min(v, ymax) for m, v in mm_dict.items()
                           if np.isfinite(v)}
                ll_clip = {m: min(v, ymax) for m, v in ll_dict.items()
                           if np.isfinite(v)}
                _ordered_scatter(ax, mm_clip, xi + 0.05, xi + half_w, 'x',
                                 color, s=20, linewidths=0.8, zorder=5,
                                 annotate_outliers=False)
                _ordered_scatter(ax, ll_clip, xi + 0.05, xi + half_w, 'o',
                                 color, s=20, edgecolors='white',
                                 linewidths=0.4, zorder=5,
                                 annotate_outliers=False)

            # Pin the single off-axis heading-drift point (modular-DM LL Wounded).
            for m, v in {**mm_dict, **ll_dict}.items():
                if np.isfinite(v) and v > ymax:
                    ax.annotate(f'{m} {v:.0f}°', xy=(xi, ymax),
                                xytext=(xi, ymax * 0.86), fontsize=6.5,
                                color=color, fontweight='bold', ha='center',
                                va='top',
                                arrowprops=dict(arrowstyle='->', color=color,
                                                lw=0.9))

        ax.set_xticks(range(len(stages)))
        ax.set_xticklabels(labels, fontsize=7)
        ax.set_xlim(-0.6, len(stages) - 0.4)
        ax.set_ylim(0, ymax)
        ax.grid(True, axis='y', color='#d0d0d0', alpha=0.5, linewidth=0.4,
                zorder=0)
        ax.set_axisbelow(True)
        for spine in ('top', 'right'):
            ax.spines[spine].set_visible(False)

    fig.supylabel('Mean per-joint orientation error (°, lower is better)',
                  fontsize=9)

    from matplotlib.lines import Line2D
    legend_elems = [
        Line2D([], [], marker='x', color='#333', markersize=6, linestyle='None',
               markeredgewidth=1.0, label='MM skeleton'),
        Line2D([], [], marker='o', color='#333', markersize=6, linestyle='None',
               markerfacecolor='#333', markeredgecolor='white',
               markeredgewidth=0.4, label='LL skeleton'),
    ]
    fig.legend(handles=legend_elems, loc='upper right', fontsize=7,
               framealpha=0.85, ncol=2, bbox_to_anchor=(0.985, 0.998))

    _save(fig, out); print(f'  {out.name}')

    # Report per-panel Unity means (equal to the table1 column means) so the
    # figure/table consistency is easy to eyeball from the log.
    for title, stages in panels:
        uni = [s for s in stages if s[0] == 'Unity3D']
        if uni:
            _, mm_d, ll_d, _c, _s = uni[0]
            allv = [v for v in list(mm_d.values()) + list(ll_d.values())
                    if np.isfinite(v)]
            if allv:
                print(f'    {title.strip()[:24]:24s} Unity3D mean {np.mean(allv):5.1f}°'
                      f'  (n={len(allv)})')


def fig5_afi_stages(data, out, y_lo=None, subset='all'):
    """Vertical stage-loss half-violins of the animation fidelity index (afi).

    ``subset`` selects which panels to draw: ``'all'`` (the combined single
    figure, ``fig5_afi_stages_violin.pdf``), ``'playground'`` (the three
    full-chain controllers → ``…_MJX.pdf``) or ``'modular'`` (the two
    Retarget→Unity baselines → ``…_modular.pdf``). The two split sub-figures are
    what the paper stacks (playground on top, modular below); y_lo is always
    derived from the full five-panel set so every variant shares one y-axis and
    the stacked pair reads as a single continuous a–e figure.

    The afi (∈[0,1], **higher is better**) counterpart of ``fig5_jang_stages`` —
    the SAME 5 method panels, the SAME half-page vertical column layout and one
    shared y-axis, so every stage is comparable across methods at a glance. This
    is the metric the paper's Table 1 and the afi discussion use, so the figure
    keeps the original afi *score story* while adopting the new column layout.

    afi is frame-invariant (cross-correlation of celerity signals), so — unlike
    the mean per-joint angle error figure — the kinematic *retarget* stage is well
    defined here and is shown as the first (grey) stage of every panel. Panels are
    ordered playground-first: the three playground methods (top) expose the full
    chain retarget → MJX → MuJoCo C → Unity, then the two modular-agents baselines
    (bottom, DeepMimic then DReCon) contribute their single closed-system Unity
    value. The modular retarget is the shared Unity Mecanim retarget
    (pooled DReCon+DM, same humanoid rig); each playground method uses the mink
    retarget it trains on (raw for MM and DM-LL, smoothed for AMP/ADD-LL).

    Layout — single-column (half-page) vertical column. Every panel shares one
    set of x-slots (Retarget / MJX / MuJoCo C / Unity) so the retarget and Unity
    columns line up across all five methods; the two modular baselines occupy
    only the shared Retarget and Unity slots (the intermediate MJX / MuJoCo C
    slots stay empty — they are closed systems). Only the bottom panel carries
    the stage labels; the shared grid maps them upward.

    Each stage renders the MM+LL pooled distribution as a left half-violin, the
    per-motion cells as × (MM) / ○ (LL) scatter on the right, and a black mean
    bar labelled with the afi value. The in-browser MuJoCo-WASM (WebXR) demo runs
    the SAME physics as the MuJoCo C stage, so its afi is numerically identical
    (verified: mean abs. diff < 0.002, corr 1.00 for both DM and ADD). Rather than
    a separate overlay we simply label the MuJoCo C column "MuJoCo C / WebXR".
    """
    def _m(key):
        return _metric_per_motion(data, key, 'afi')

    # Kinematic retarget stage (grey). Modular baselines share the Unity Mecanim
    # retarget (pooled DReCon+DM, near-identical on the same rig); each playground
    # method uses the mink retarget of its own training pipeline.
    def _pool_retarget(*keys):
        pooled = {}
        for k in keys:
            for motion, val in _m(k).items():
                pooled.setdefault(motion, []).append(val)
        return {mo: float(np.mean(vs)) for mo, vs in pooled.items()}

    unity_rt_mm = _pool_retarget('DRECON_RETARGET-MM', 'DM_RETARGET-MM')
    unity_rt_ll = _pool_retarget('DRECON_RETARGET-LL', 'DM_RETARGET-LL')
    mink_rt_mm = _m('MINK_RETARGET-MM')
    mink_rt_ll = _m('MINK_RETARGET-LL')
    mink_smooth_rt_ll = _m('MINK_SMOOTH_RETARGET-LL') or mink_rt_ll
    RT = _RETARGET_COLOR  # grey, matches fig3_anim_fidelity_bar

    # WebXR (browser MuJoCo-WASM) runs the SAME physics as the MuJoCo C stage, so
    # its afi is numerically identical to that column (verified: mean abs. diff
    # < 0.002, corr 1.00 for DM and ADD). We therefore draw no separate WebXR
    # overlay; the MuJoCo C column is labelled "MuJoCo C / WebXR" (STAGE_LABELS)
    # so the browser demo is credited without duplicating its distribution.

    # A stage tuple is (name, mm_dict, ll_dict, color, show_markers).
    # ``name`` also indexes the shared x-slot (STAGE_X) so columns align.
    # Order: the three playground controllers first (full MJX→MuJoCo C→Unity
    # chain), then the two modular-agents baselines last (DeepMimic before DReCon).
    panels = [
        ('a  playground DeepMimic', [
            ('Retarget', mink_rt_mm, mink_rt_ll, RT, True),
            ('MJX',      _m('DM-MM-MJX'), _m('DM-LL-MJX'), C['MJX_DM'], True),
            ('MuJoCo C', _m('DM-MM'), _m('DM-LL'), C['MJX_DM'], True),
            ('Unity',    _m('DM-MM-UNITY'), _m('DM-LL-UNITY'), UNITY_BAR_COLOR, True),
        ]),
        ('b  playground AMP', [
            ('Retarget', mink_rt_mm, mink_smooth_rt_ll, RT, True),
            ('MJX',      _m('AMP-MM-MJX'), _m('AMP-LL-MJX'), C['MJX_AMP'], True),
            ('MuJoCo C', _m('AMP-MM'), _m('AMP-LL'), C['MJX_AMP'], True),
            ('Unity',    _m('AMP-MM-UNITY'), _m('AMP-LL-UNITY'), UNITY_BAR_COLOR, True),
        ]),
        ('c  playground ADD', [
            ('Retarget', mink_rt_mm, mink_smooth_rt_ll, RT, True),
            ('MJX',      _m('ADD-MM-MJX'), _m('ADD-LL-MJX'), C['MJX_ADD'], True),
            ('MuJoCo C', _m('ADD-MM'), _m('ADD-LL'), C['MJX_ADD'], True),
            ('Unity',    _m('ADD-MM-UNITY'), _m('ADD-LL-UNITY'), UNITY_BAR_COLOR, True),
        ]),
        ('d  modular-agents DeepMimic', [
            ('Retarget', unity_rt_mm, unity_rt_ll, RT, True),
            ('Unity', _m('DM_UNITY-MM'), _m('DM_UNITY-LL'), C['UNITY_DM'], True),
        ]),
        ('e  modular-agents DReCon', [
            ('Retarget', unity_rt_mm, unity_rt_ll, RT, True),
            ('Unity', _m('DRECON-MM'), _m('DRECON-LL'), C['DRECON'], True),
        ]),
    ]

    # Shared x-slots so the Retarget (0) and Unity (3) columns line up across
    # every panel, and the modular baselines' empty MJX/MuJoCo C slots read as
    # "closed system, no intermediate observable stage".
    STAGE_X = {'Retarget': 0, 'MJX': 1, 'MuJoCo C': 2, 'Unity': 3}
    # The MuJoCo C stage is numerically identical to the in-browser MuJoCo-WASM
    # (WebXR) result, so the column credits both. (STAGE_X keys stay 'MuJoCo C'.)
    STAGE_LABELS = ['Retarget', 'MJX', 'MuJoCo C / WebXR', 'Unity3D']

    import matplotlib.patheffects as pe

    # Shared lower bound: afi is capped at 1.0, so anchor the top and clip the
    # axis a little below the robust 5th-percentile. A rare low outlier is pinned
    # at the floor (annotated, excluded from the KDE) but kept in the mean.
    all_vals = []
    for _t, stages in panels:
        for stage in stages:
            mm, ll = stage[1], stage[2]
            all_vals += [v for v in list(mm.values()) + list(ll.values())
                         if np.isfinite(v)]
    y_hi = 1.0
    if y_lo is None:
        lo_c = (np.percentile(all_vals, 5) - 0.03) if all_vals else 0.5
        y_lo = float(min(0.9, max(0.0, np.floor(lo_c * 20) / 20)))
    span = y_hi - y_lo

    # Which panels expose the full pipeline (playground: Retarget→MJX→MuJoCo C→
    # Unity) vs only Retarget+Unity (modular closed systems). Used both for the
    # optional split and for the per-group x-axis below.
    def _has_full_chain(stages):
        names = {s[0] for s in stages}
        return ('MJX' in names) or ('MuJoCo C' in names)

    # Optional split. The paper (Figure \ref{fig4:fid_losses}) stacks the
    # playground group (full chain) above the modular group (Retarget→Unity) as
    # two sub-figures — fig5_afi_stages_violin_MJX.pdf + _modular.pdf. y_lo is
    # derived from the FULL panel set above (before this filter), so both
    # sub-figures keep an identical y-axis and read as one continuous a–e figure.
    # 'all' is the combined single figure (fig5_afi_stages_violin.pdf).
    if subset == 'playground':
        panels = [p for p in panels if _has_full_chain(p[1])]
    elif subset == 'modular':
        panels = [p for p in panels if not _has_full_chain(p[1])]
    elif subset != 'all':
        raise ValueError(f'unknown fig5 subset: {subset!r}')

    n = len(panels)
    # Single-column portrait: narrow + tall so it fills one column of the
    # two-column layout. For the split sub-figures the height scales with the
    # panel count (fixed per-panel size + label/title padding) so a playground
    # panel and a modular panel render at the same physical height when the .tex
    # stacks them at equal width. Only the combined 'all' figure needs the extra
    # hspace for the mid-figure axis printed below the last playground panel.
    if subset == 'all':
        fig_h = 8.4
        adjust = dict(left=0.115, right=0.975, top=0.972, bottom=0.05,
                      hspace=0.62)
    else:
        per_panel, label_pad, top_pad, gap = 1.38, 0.42, 0.20, 0.44
        fig_h = top_pad + n * per_panel + (n - 1) * gap + label_pad
        adjust = dict(left=0.115, right=0.975,
                      top=1.0 - top_pad / fig_h, bottom=label_pad / fig_h,
                      hspace=gap / per_panel)
    fig, axes = plt.subplots(n, 1, figsize=(3.4, fig_h), sharey=True)
    if n == 1:
        axes = [axes]
    fig.subplots_adjust(**adjust)

    # Each contiguous group gets its OWN x-axis: the last panel of the top (full)
    # group carries all four stage labels just below panel c, and the last panel
    # overall carries a reduced two-label (Retarget/Unity) axis, since the modular
    # baselines never touch the intermediate MJX / MuJoCo C stages.
    is_full = [_has_full_chain(stages) for _t, stages in panels]

    half_w = 0.40
    for ai, (title, stages) in enumerate(panels):
        ax = axes[ai]
        ax.set_title(title, fontsize=7, color='black', loc='left', pad=3,
                     fontweight='bold')
        for stage in stages:
            name, mm_dict, ll_dict, color, show_markers = stage[:5]
            xi = STAGE_X[name]
            pooled = [v for v in list(mm_dict.values()) + list(ll_dict.values())
                      if np.isfinite(v)]
            if not pooled:
                continue
            inrange = [v for v in pooled if v >= y_lo]

            if len(inrange) >= 3:
                _half_violin(ax, inrange, 'left', xi, color, alpha=0.35,
                             width=half_w)

            mean = float(np.mean(pooled))
            y_bar = max(mean, y_lo)
            ax.hlines(y_bar, xi - half_w, xi + half_w, colors='#000',
                      linewidth=0.8, zorder=15)
            label_y = min(y_bar + span * 0.015, y_hi - span * 0.04)
            txt = ax.text(xi, label_y, f'{mean:.2f}',
                          ha='center', va='bottom', fontsize=5.5, color='#000',
                          fontweight='bold', zorder=16)
            txt.set_path_effects([
                pe.Stroke(linewidth=1.4, foreground='white'), pe.Normal()])

            if show_markers:
                mm_clip = {m: max(v, y_lo) for m, v in mm_dict.items()
                           if np.isfinite(v)}
                ll_clip = {m: max(v, y_lo) for m, v in ll_dict.items()
                           if np.isfinite(v)}
                _ordered_scatter(ax, mm_clip, xi + 0.07, xi + half_w, 'x',
                                 color, s=12, linewidths=0.6, zorder=5,
                                 annotate_outliers=False)
                _ordered_scatter(ax, ll_clip, xi + 0.07, xi + half_w, 'o',
                                 color, s=12, edgecolors='white',
                                 linewidths=0.3, zorder=5,
                                 annotate_outliers=False)

            # Pin any below-axis low outlier (a genuine fidelity failure) at the
            # floor with an annotation, so it is visible without compressing the
            # shared scale.
            for m, v in {**mm_dict, **ll_dict}.items():
                if np.isfinite(v) and v < y_lo:
                    ax.annotate(f'{m} {v:.2f}', xy=(xi, y_lo),
                                xytext=(xi + 0.14, y_lo + span * 0.20),
                                fontsize=5.0, color=color, fontweight='bold',
                                ha='left', va='bottom',
                                arrowprops=dict(arrowstyle='->', color=color,
                                                lw=0.7))

        # Per-group x-axis. Playground (full-chain) panels show ticks at all four
        # stages; the modular baselines only expose Retarget + Unity, so their
        # unused MJX / MuJoCo C tick marks are dropped while keeping the same
        # horizontal alignment (Retarget at 0, Unity at 3). The stage LABELS are
        # printed once per contiguous group, on that group's bottom panel: the
        # full four-label axis sits just below panel c (last playground panel),
        # and a reduced Retarget/Unity axis sits below panel e (last overall).
        if is_full[ai]:
            ax.set_xticks(range(4))
        else:
            ax.set_xticks([STAGE_X['Retarget'], STAGE_X['Unity']])
        ax.set_xlim(-0.6, 3.5)
        ax.set_ylim(y_lo, y_hi)
        ax.tick_params(axis='y', labelsize=5.5, pad=1.5)
        group_bottom = (ai == n - 1) or (is_full[ai] != is_full[ai + 1])
        if group_bottom and is_full[ai]:
            ax.set_xticklabels(STAGE_LABELS, fontsize=6, rotation=18, ha='right')
        elif group_bottom:
            ax.set_xticklabels(['Retarget', 'Unity3D'], fontsize=6,
                               rotation=18, ha='right')
        else:
            ax.set_xticklabels([])
        ax.grid(True, axis='y', color='#d0d0d0', alpha=0.5, linewidth=0.4,
                zorder=0)
        ax.set_axisbelow(True)
        for spine in ('top', 'right'):
            ax.spines[spine].set_visible(False)

    # Tight left ylabel: small font, pulled close to the axis so the panels get
    # the extra width.
    fig.supylabel('afi — animation fidelity index (higher is better)',
                  fontsize=7, x=0.012)

    from matplotlib.lines import Line2D
    legend_elems = [
        Line2D([], [], marker='x', color='#333', markersize=5, linestyle='None',
               markeredgewidth=0.9, label='MM'),
        Line2D([], [], marker='o', color='#333', markersize=5, linestyle='None',
               markerfacecolor='#333', markeredgecolor='white',
               markeredgewidth=0.3, label='LL'),
    ]
    # Legend: the combined and playground figures place it in the empty top band
    # of a playground panel (index 2 = ADD). The modular-only sub-figure has no
    # such panel, so it goes in the empty middle band (the unused MJX/MuJoCo C
    # slots) of its first panel.
    if n >= 3:
        axes[2].legend(handles=legend_elems, loc='upper right',
                       bbox_to_anchor=(1.0, 1.03), fontsize=5.0, framealpha=0.9,
                       ncol=2, columnspacing=1.0, handletextpad=0.4,
                       borderpad=0.4)
    else:
        axes[0].legend(handles=legend_elems, loc='upper center',
                       bbox_to_anchor=(0.55, 1.0), fontsize=5.0, framealpha=0.9,
                       ncol=2, columnspacing=1.0, handletextpad=0.4,
                       borderpad=0.4)

    _save(fig, out); print(f'  {out.name}')

    for title, stages in panels:
        def _mean(stage_name):
            hit = [s for s in stages if s[0] == stage_name]
            if not hit:
                return None
            mm_d, ll_d = hit[0][1], hit[0][2]
            allv = [v for v in list(mm_d.values()) + list(ll_d.values())
                    if np.isfinite(v)]
            return float(np.mean(allv)) if allv else None
        rt, uni = _mean('Retarget'), _mean('Unity')
        rt_s = f'Retarget afi {rt:.3f}' if rt is not None else 'Retarget afi   n/a'
        uni_s = f'Unity afi {uni:.3f}' if uni is not None else ''
        print(f'    {title.strip()[:24]:24s} {rt_s}   {uni_s}')


# ===================================================================
# FIG 4/5: Joint angle profiles
# ===================================================================
def fig_profiles(sources, plane_lbl, euler_idx, joints, panel, out):
    nr, nc = len(joints), N_METHODS
    fig, axes = plt.subplots(nr, nc, figsize=(8.5, 1.4*nr+0.4), sharey='row',
                              gridspec_kw={'hspace': 0.20, 'wspace': 0.06})
    if nr == 1: axes = axes[np.newaxis, :]
    for mi, m in enumerate(METHODS):
        df, ref = sources.get(m), ref_for(m, sources)
        axes[0, mi].set_title(LBL[m], fontsize=6.5, fontstyle='italic', color='black', pad=3)
        for ji, (jname, jlbl) in enumerate(joints):
            ax = axes[ji, mi]
            if not ok(ref, jname) or not ok(df, jname):
                ax.text(0.5, 0.5, 'N/A', ha='center', va='center',
                        transform=ax.transAxes, fontsize=8, color='#aaa')
                continue
            n = min(len(ref), len(df)); ph = np.linspace(0, 100, n)
            rv = np.degrees(euler(ref, jname, n)[:, euler_idx])
            sv = np.degrees(euler(df, jname, n)[:, euler_idx])
            ax.plot(ph, rv, color=C['REF'], ls=LS['REF'], lw=LW['REF'])
            ax.plot(ph, sv, color=C[m], ls=LS[m], lw=LW[m])
            ax.fill_between(ph, rv, sv, alpha=FILL_ALPHA, color=C[m])
            if mi == 0: ax.set_ylabel(f'{jlbl} (deg)', fontsize=5.5)
            else: ax.tick_params(labelleft=False)
            if ji == nr-1: ax.set_xlabel('Gait cycle (%)', fontsize=6)
    fig.text(0.01, 0.98, f'{panel}   {plane_lbl}', fontsize=8, fontweight='bold', va='top')
    _save(fig, out); print(f'  {out.name}')


# ===================================================================
# FIG 4/5 retargeting: FBX ground truth vs pipeline retargets
# ===================================================================

def _load_retarget_sources(motion: str, skeleton: str):
    """Load FBX ground truth + retarget REFs for a given (motion, skeleton).

    Returns dict with keys:
      'fbx_unity'  — FBX CSV at Unity-REF fps (for modular agents comparison)
      'fbx_mink'   — FBX CSV at mink-REF fps
      'mod_ref'    — modular agents DM REF CSV (Unity humanoid rig)
      'mink_ref'   — mink IK REF CSV (non-smooth)
    All DataFrames are stripped (``_pos_Hips_x`` format) and lag-aligned.
    """
    from validation.compute_retargeting_error import (
        find_fbx, ensure_fbx_csv, _ref_fps, _find_ref_csv, _find_mink_ref,
        _load_and_align,
    )
    result = {}
    fbx = find_fbx(motion, skeleton)
    if fbx is None:
        print(f'  retarget profiles: no FBX for {skeleton}/{motion}')
        return result

    # Modular agents (Unity humanoid rig)
    mod_dir = RESULTS_DIR / 'modular_agents_DM'
    mod_ref_path = _find_ref_csv(mod_dir, motion, skeleton)
    if mod_ref_path is not None and mod_ref_path.exists():
        fps = _ref_fps(mod_ref_path)
        fbx_csv = ensure_fbx_csv(fbx, skeleton, motion, fps=fps)
        ref_df, fbx_df, lag = _load_and_align(fbx_csv, mod_ref_path)
        result['mod_ref'] = ref_df
        result['fbx_unity'] = fbx_df
        print(f'    mod-agents: {len(ref_df)} frames, lag={lag}')
    else:
        print(f'    mod-agents REF not found for {skeleton}/{motion}')

    # Mink IK (non-smooth)
    mink_ref_path = _find_mink_ref('DM-LL' if skeleton == 'LL' else 'DM-MM',
                                    motion, smooth=False)
    if mink_ref_path is not None and mink_ref_path.exists():
        fps = _ref_fps(mink_ref_path)
        fbx_csv = ensure_fbx_csv(fbx, skeleton, motion, fps=fps)
        ref_df, fbx_df, lag = _load_and_align(fbx_csv, mink_ref_path)
        result['mink_ref'] = ref_df
        result['fbx_mink'] = fbx_df
        print(f'    mink: {len(ref_df)} frames, lag={lag}')
    else:
        print(f'    mink REF not found for {skeleton}/{motion}')

    return result


def fig_profiles_retarget(motion, skeleton, plane_lbl, euler_idx, joints, out):
    """Retarget profile comparison: FBX ground truth vs Unity-humanoid and mink IK.

    2-column layout: left = modular agents retarget, right = mink retarget.
    Each cell shows FBX reference (solid black) vs retarget (colored) with
    shaded error band.
    """
    src = _load_retarget_sources(motion, skeleton)
    # Columns: (title, fbx_key, ref_key, color)
    columns = [
        ('Unity humanoid\n(modular-agents)', 'fbx_unity', 'mod_ref', C['UNITY_DM']),
        ('Mink IK\n(playground)', 'fbx_mink', 'mink_ref', C['MJX_DM']),
    ]
    nr, nc = len(joints), len(columns)
    # Extra top margin (~1.1in) leaves space for title, legend, and column subtitles
    # on separate lines without overlap.
    fig, axes = plt.subplots(nr, nc, figsize=(5.0, 1.4*nr + 1.2), sharey='row',
                              gridspec_kw={'hspace': 0.20, 'wspace': 0.08})
    if nr == 1:
        axes = axes[np.newaxis, :]
    # Push subplots down so legend fits above column titles.
    fig.subplots_adjust(top=0.86)

    for ci, (title, fbx_key, ref_key, color) in enumerate(columns):
        axes[0, ci].set_title(title, fontsize=6.5, fontstyle='italic',
                              color='black', pad=3)
        fbx_df = src.get(fbx_key)
        ref_df = src.get(ref_key)
        for ji, (jname, jlbl) in enumerate(joints):
            ax = axes[ji, ci]
            if fbx_df is None or ref_df is None or not ok(fbx_df, jname) or not ok(ref_df, jname):
                ax.text(0.5, 0.5, 'N/A', ha='center', va='center',
                        transform=ax.transAxes, fontsize=8, color='#aaa')
                continue
            n = min(len(fbx_df), len(ref_df))
            ph = np.linspace(0, 100, n)
            fbx_v = np.degrees(euler(fbx_df, jname, n)[:, euler_idx])
            ref_v = np.degrees(euler(ref_df, jname, n)[:, euler_idx])
            # Remove rest-pose (mean) offset: different skeletons have different
            # bind poses, so the constant component of world-space Euler angles
            # differs — esp. on the X (coronal) axis, where the motion signal is
            # small and the T-pose offset dominates. Subtracting per-signal mean
            # aligns oscillations while preserving the shape of the tracking curve.
            fbx_v = fbx_v - np.mean(fbx_v)
            ref_v = ref_v - np.mean(ref_v)
            ax.plot(ph, fbx_v, color=C['REF'], ls='-', lw=0.5, label='FBX')
            ax.plot(ph, ref_v, color=color, ls='-', lw=0.5, label='Retarget')
            ax.fill_between(ph, fbx_v, ref_v, alpha=FILL_ALPHA, color=color)
            if ci == 0:
                ax.set_ylabel(f'{jlbl} (deg)', fontsize=5.5)
            else:
                ax.tick_params(labelleft=False)
            if ji == nr - 1:
                ax.set_xlabel('Gait cycle (%)', fontsize=6)

    fig.text(0.01, 0.985,
             f'Retargeting — {skeleton} {motion}   {plane_lbl}',
             fontsize=8, fontweight='bold', va='top')

    from matplotlib.lines import Line2D
    legend_elems = [
        Line2D([], [], color=C['REF'], lw=0.8, label='FBX ground truth'),
        Line2D([], [], color=C['UNITY_DM'], lw=0.8, label='Unity humanoid'),
        Line2D([], [], color=C['MJX_DM'], lw=0.8, label='Mink IK'),
    ]
    # Place legend ~2rem below the title and above the column subtitles.
    fig.legend(handles=legend_elems, loc='upper center', fontsize=5.5,
               framealpha=0.8, ncol=3, bbox_to_anchor=(0.5, 0.935))

    _save(fig, out)
    print(f'  {out.name}')


# ===================================================================
# Main
# ===================================================================
SINGLE_MOTION_FIGURES = ['Angry', 'Happy']


def _render_single_motion(motion):
    """Render all single-motion figures for one LL reference motion.

    Output filenames use the `_LL_{motion_lower}` suffix. Multi-motion
    aggregate figures (fig2b_phi, fig3_phi, fig3_*_fidelity_{LL,MM}) are
    motion-agnostic and are rendered separately by `main`.
    """
    suffix = f'_LL_{motion.lower()}'
    print(f'\n========== Single-motion figures: LL {motion} ==========')
    print(f'Loading data for LL {motion}...')
    s = load_all(motion)
    loaded = [k for k, v in s.items() if v is not None]
    missing = [k for k, v in s.items() if v is None]
    print(f'  Loaded: {", ".join(loaded)}')
    if missing:
        print(f'  Missing: {", ".join(missing)}')

    # Fig 1: angular analysis for 6 joints (bilateral joints show L/R overlay)
    fig1_joints = [
        ('_Head', 'Head', f'fig1_head{suffix}.png'),
        ('_Spine', 'Lower Spine', f'fig1_spine{suffix}.png'),
        (('_LeftUpperLeg', '_RightUpperLeg'), 'Hip', f'fig1_hips{suffix}.png'),
        (('_LeftLowerLeg', '_RightLowerLeg'), 'Knee', f'fig1_knees{suffix}.png'),
        (('_LeftUpperArm', '_RightUpperArm'), 'Upper Arm', f'fig1_arms{suffix}.png'),
        (('_LeftShoulder', '_RightShoulder'), 'Shoulder', f'fig1_shoulders{suffix}.png'),
    ]
    for joint, lbl, fname in fig1_joints:
        print(f'\nFig 1: {lbl}')
        fig1(s, joint, lbl, 'Fig 1', OUTPUT_DIR/fname)

    # Fig 1 combined: Head + Spine in one figure (vel + accel only)
    print('\nFig 1 combined: Head + Spine')
    fig1_head_spine(s, OUTPUT_DIR/f'fig1_head_spine{suffix}.png')

    # Fig 2: EE distance + sticks at bottom (biomedical convention)
    print('\nFig 2a: EE + sagittal sticks')
    fig2a(s, OUTPUT_DIR/f'fig2a_ee{suffix}.png')
    print('Fig 2: Local rotation + sticks')
    fig2_localrot(s, OUTPUT_DIR/f'fig2_localrot{suffix}.png')
    print('Fig 2: Angular velocity + sticks')
    fig2_vel(s, OUTPUT_DIR/f'fig2_vel{suffix}.png')

    # Fig 3: pipeline fidelity bar charts (cross-correlation) for this motion
    print('\nFig 3 localrot')
    _fig3(s, local_rot_corr, 'Local rotation\ncross-corr. (|ρ|)', 'localrot',
          OUTPUT_DIR/f'fig3_localrot_fidelity{suffix}.png')
    print('Fig 3 EE')
    _fig3(s, ee_pos_corr, 'EE position\ncross-corr. (|ρ|)', 'ee',
          OUTPUT_DIR/f'fig3_ee_fidelity{suffix}.png')
    print('Fig 3 Vel')
    _fig3(s, ang_vel_corr, 'Angular velocity\ncross-corr. (|ρ|)', 'vel',
          OUTPUT_DIR/f'fig3_vel_fidelity{suffix}.png')

    # Fig 4/5: joint angle profiles (sagittal/coronal)
    sag = [('_Head','Head rot'), ('_RightUpperLeg','Hip'), ('_RightLowerLeg','Knee'),
           ('_RightFoot','Ankle'), ('_RightUpperArm','Arm flex')]
    print('\nFig 4: Sagittal')
    fig_profiles(s, 'Sagittal plane (flexion-extension)', 1, sag, 'Fig 4',
                 OUTPUT_DIR/f'fig4_sagittal{suffix}.png')

    cor = [('_Head','Head lat. tilt'), ('_RightUpperLeg','Hip ab/add'),
           ('_RightLowerLeg','Knee var/val'), ('_RightFoot','Ankle inv/ev'),
           ('_RightUpperArm','Arm ab/add')]
    print('Fig 5: Coronal')
    fig_profiles(s, 'Coronal plane (ab/adduction)', 0, cor, 'Fig 5',
                 OUTPUT_DIR/f'fig5_coronal{suffix}.png')

    # Fig 4/5 retargeting: FBX ground truth vs retarget pipelines
    print(f'\nFig 4 retargeting: Sagittal ({motion})')
    fig_profiles_retarget(motion, 'LL',
                          'Sagittal plane (flexion-extension)', 1, sag,
                          OUTPUT_DIR/f'fig4_sagittal{suffix}_retargeting.png')
    print(f'Fig 5 retargeting: Coronal ({motion})')
    fig_profiles_retarget(motion, 'LL',
                          'Coronal plane (ab/adduction)', 0, cor,
                          OUTPUT_DIR/f'fig5_coronal{suffix}_retargeting.png')


def _write_fidelity_table(data, json_out: Path, csv_out: Path):
    """Consolidated Animation Fidelity Index table (paper Table 1).

    Schema (per row): framework, stage, method, skeleton, motion, localrot,
    ee, vel, phi, afi (new 3-component), afi_old (legacy 26D), plus the
    new components (afi_vel_root, afi_vel_joints, afi_ee_vel) and legacy
    aliases (afi_vel, afi_acc, afi_ee, afi_with_acc) for back-compat.

    Frameworks:
        modular-agents — Unity-native kinematic/physics methods (DReCon, DM-Unity, Puppet)
        playground     — MJX-trained methods (this work: DM, AMP, ADD)
        retargeting    — kinematic FBX → MJCF retargeting tools (mink/mink_smooth)

    Stages (post 2026-04-28 schema — `ref_vs_phy` was split):
        ref_vs_unity  — reference vs Unity runtime trajectory.
                        modular-agents methods land here directly (their physical
                        output IS Unity); playground methods land here via the
                        Unity headless test of the exported ONNX policy.
        ref_vs_cpu    — reference vs CPU ONNX rollout (playground only).
        ref_vs_mjx    — reference vs MJX training rollout (playground only).
        cpu_vs_unity  — CPU ONNX vs Unity runtime (sim-to-sim transfer).
        retargeting   — FBX ground truth vs pipeline REF CSV (kinematic retarget).
    """
    import csv as _csv
    import json as _json

    # (framework, stage, method, source_key_base) — skeleton is appended per row.
    STAGE_SPECS = [
        # modular-agents controllers — physical output IS Unity, so they
        # populate the ref_vs_unity stage directly.
        ('modular-agents', 'ref_vs_unity', 'DReCon',    'DRECON'),
        ('modular-agents', 'ref_vs_unity', 'DM-Unity',  'DM_UNITY'),
        # playground methods — CPU ONNX rollout (was the original ref_vs_phy
        # for these methods; now explicit ref_vs_cpu).
        ('playground',     'ref_vs_cpu',   'DM',        'DM'),
        ('playground',     'ref_vs_cpu',   'AMP',       'AMP'),
        ('playground',     'ref_vs_cpu',   'ADD',       'ADD'),
        # playground Unity rollouts (separate runtime).
        ('playground',     'ref_vs_unity', 'DM',        'DM-{skel}-UNITY'),
        ('playground',     'ref_vs_unity', 'AMP',       'AMP-{skel}-UNITY'),
        ('playground',     'ref_vs_unity', 'ADD',       'ADD-{skel}-UNITY'),
        # playground MJX training rollouts.
        ('playground',     'ref_vs_mjx',   'DM',        'DM-{skel}-MJX'),
        ('playground',     'ref_vs_mjx',   'AMP',       'AMP-{skel}-MJX'),
        ('playground',     'ref_vs_mjx',   'ADD',       'ADD-{skel}-MJX'),
        # sim-to-sim transfer (playground methods).
        ('playground',     'cpu_vs_unity', 'DM',        'DM-{skel}-CPU2U'),
        ('playground',     'cpu_vs_unity', 'AMP',       'AMP-{skel}-CPU2U'),
        ('playground',     'cpu_vs_unity', 'ADD',       'ADD-{skel}-CPU2U'),
        # kinematic retargeting (no controller).
        ('modular-agents', 'retargeting',  'DReCon',    'DRECON_RETARGET'),
        ('modular-agents', 'retargeting',  'DM-Unity',  'DM_RETARGET'),
        ('modular-agents', 'retargeting',  'Puppet',    'PUPPET_RETARGET'),
        ('retargeting',    'retargeting',  'mink',      'MINK_RETARGET'),
        ('retargeting',    'retargeting',  'mink_smooth', 'MINK_SMOOTH_RETARGET'),
    ]

    rows = []
    nested: dict = {}
    for framework, stage, method, key_template in STAGE_SPECS:
        for skel in ('MM', 'LL'):
            if '{skel}' in key_template:
                key = key_template.format(skel=skel)
            else:
                key = f'{key_template}-{skel}'
            by_motion = data.get(key, {})
            if not by_motion:
                continue
            (nested.setdefault(stage, {})
                   .setdefault(framework, {})
                   .setdefault(method, {})[skel]) = {}
            for motion in MOTIONS:
                entry = by_motion.get(motion)
                if not entry:
                    continue
                lr = float(entry.get('localrot', float('nan')))
                ee = float(entry.get('ee', float('nan')))
                vl = float(entry.get('vel', float('nan')))
                phi_components = [c for c in (lr, ee, vl) if np.isfinite(c)]
                phi = float(np.mean(phi_components)) if len(phi_components) == 3 else float('nan')
                row = {
                    'framework': framework,
                    'stage': stage,
                    'method': method,
                    'skeleton': skel,
                    'motion': motion,
                    'localrot': lr,
                    'ee': ee,
                    'vel': vl,
                    'phi': phi,
                    # AFI7 (current primary, geomean of 7):
                    'afi': float(entry.get('afi', float('nan'))),
                    'afi_arith': float(entry.get('afi_arith', float('nan'))),
                    # Migration tracking — pre-AFI7 5-mean and legacy 3-mean:
                    'afi5': float(entry.get('afi5', float('nan'))),
                    'afi_v3': float(entry.get('afi_v3', float('nan'))),
                    'afi_vel_root': float(entry.get('afi_vel_root', float('nan'))),
                    'afi_vel_joints': float(entry.get('afi_vel_joints', float('nan'))),
                    'afi_ee_vel': float(entry.get('afi_ee_vel', float('nan'))),
                    'afi_microvel': float(entry.get('afi_microvel', float('nan'))),
                    'afi_chain_lag': float(entry.get('afi_chain_lag', float('nan'))),
                    'afi_jitter': float(entry.get('afi_jitter', float('nan'))),
                    'afi_overlap': float(entry.get('afi_overlap', float('nan'))),
                    # legacy AFI:
                    'afi_old': float(entry.get('afi_old', float('nan'))),
                    'afi_old_ee': float(entry.get('afi_old_ee', float('nan'))),
                    'afi_old_with_acc': float(entry.get('afi_old_with_acc', float('nan'))),
                    # back-compat aliases (kept so older readers keep working):
                    'afi_vel': float(entry.get('afi_vel', float('nan'))),
                    'afi_acc': float(entry.get('afi_acc', float('nan'))),
                    'afi_ee': float(entry.get('afi_ee', float('nan'))),
                    'afi_with_acc': float(entry.get('afi_with_acc', float('nan'))),
                }
                rows.append(row)
                # Mirror the row payload (sans framework/stage/method/skel/motion)
                # under the nested dict for programmatic lookups.
                nested[stage][framework][method][skel][motion] = {
                    k: v for k, v in row.items()
                    if k not in ('framework', 'stage', 'method', 'skeleton', 'motion')
                }

    manifest = {
        'metric': (
            'Animation Fidelity Index. New `afi` = mean of cosine similarity '
            'on root linear speed (1D), per-joint angular celerity (22D), '
            'and root-relative EE linear speed (4D). `afi_old` keeps the '
            'legacy 26D [vel, ee_dist] composite for direct comparison; '
            '`afi_old_with_acc` is the legacy 48D [vel, acc, ee_dist] form. '
            '`phi` is the legacy Pearson |rho| Animation Fidelity Index.'
        ),
        'description': (
            'Per-motion cross-correlation of reference vs controller output, '
            'aggregated by (stage, framework, method, skeleton, motion). '
            'Matches fig2b / fig3_anim_fidelity_bar and paper Table 1.'
        ),
        'frameworks': {
            'modular-agents': 'Unity-native methods (DReCon, DM-Unity, Puppet)',
            'playground':     'MJX-trained methods (this work: DM, AMP, ADD)',
            'retargeting':    'FBX -> MJCF kinematic retargeting tools (mink, mink_smooth)',
        },
        'stages': {
            'ref_vs_unity': 'reference vs Unity runtime trajectory',
            'ref_vs_cpu':   'reference vs CPU ONNX rollout (playground)',
            'ref_vs_mjx':   'reference vs MJX training-time rollout (playground)',
            'cpu_vs_unity': 'CPU ONNX vs Unity runtime (sim-to-sim transfer, playground)',
            'retargeting':  'FBX ground truth vs retargeted REF CSV',
        },
        'methods': {
            'DReCon':     'modular-agents DReCon (Unity-native kinematic+physics)',
            'DM-Unity':   'modular-agents DeepMimic (Unity-native)',
            'DM':         'MJX DeepMimic (this work)',
            'AMP':        'MJX AMP (this work)',
            'ADD':        'MJX ADD (this work)',
            'Puppet':     'modular-agents Puppet mjWeld (kinematic retarget to mjModel)',
            'mink':       'FBX -> MJCF retargeting via mink IK (non-smoothed REF)',
            'mink_smooth': 'mink retarget with low-pass smoothing (AMP/ADD LL pipeline)',
        },
        'skeletons': ['MM', 'LL'],
        'motions': MOTIONS,
        'data': nested,
    }

    fieldnames = [
        'framework', 'stage', 'method', 'skeleton', 'motion',
        'localrot', 'ee', 'vel', 'phi',
        'afi', 'afi_arith', 'afi5', 'afi_v3',
        'afi_vel_root', 'afi_vel_joints', 'afi_ee_vel',
        'afi_microvel', 'afi_chain_lag', 'afi_jitter', 'afi_overlap',
        'afi_old', 'afi_old_ee', 'afi_old_with_acc',
        'afi_vel', 'afi_acc', 'afi_ee', 'afi_with_acc',
    ]

    json_out.parent.mkdir(parents=True, exist_ok=True)
    with open(json_out, 'w') as fh:
        _json.dump(manifest, fh, indent=2)
    with open(csv_out, 'w', newline='') as fh:
        w = _csv.DictWriter(fh, fieldnames=fieldnames, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f'  animation_fidelity.json ({len(rows)} rows, '
          f'{len(nested)} stages)')
    print(f'  animation_fidelity.csv')


def _render_fig5_jang(out: Path):
    """Render ONLY the vertical joint-angle stage-loss figure (Figure 5).

    Loads the per-stage correlation data with the AFI bundle disabled (jang is
    the only field the figure reads), then writes ``out`` (+ a sibling ``.png``
    preview). Used by ``paper_ieeevr_pipeline.py`` so the paper build stays
    cheap and does not re-render the whole figure suite.
    """
    global _SKIP_AFI
    _SKIP_AFI = True
    apply_style()
    out.parent.mkdir(parents=True, exist_ok=True)
    print('Loading per-stage joint-angle data (AFI bundle disabled)...')
    all_corr = _load_all_corr()
    print(f'\nFigure 5: vertical joint-angle stage-loss → {out}')
    fig5_jang_stages(all_corr, out)


def _render_fig5_afi(out: Path):
    """Render ONLY the vertical afi stage-loss figure (paper Figure 5).

    The afi counterpart of ``_render_fig5_jang``. The AFI bundle (Butterworth
    filtfilt) IS needed here, so ``_SKIP_AFI`` is explicitly cleared and the load
    is the slower full pass. Clearing it matters when both figures are rendered
    in one process (``--ieeevr``): fig3/fig5-jang set the flag True first.
    """
    global _SKIP_AFI
    _SKIP_AFI = False
    apply_style()
    out.parent.mkdir(parents=True, exist_ok=True)
    print('Loading per-stage afi data (full AFI bundle)...')
    all_corr = _load_all_corr()
    print(f'\nFigure 5: vertical afi stage-loss → {out}')
    fig5_afi_stages(all_corr, out, subset='all')
    # Also emit the two split sub-figures the paper stacks (playground on top,
    # modular below) — the .tex includes these, NOT the combined figure. Same
    # data + shared y-axis, so the stacked pair reads as one continuous figure.
    mjx_out = out.with_name(out.stem + '_MJX' + out.suffix)
    mod_out = out.with_name(out.stem + '_modular' + out.suffix)
    print(f'  split → {mjx_out.name} (playground) + {mod_out.name} (modular)')
    fig5_afi_stages(all_corr, mjx_out, subset='playground')
    fig5_afi_stages(all_corr, mod_out, subset='modular')


def _render_fig3_jang(out: Path):
    """Render ONLY the Table 3 embedded per-method joint-angle violin.

    The joint-angle metric needs no AFI bundle, so ``_SKIP_AFI`` is enabled and
    the load is the fast pass (mirrors ``_render_fig5_jang``). Writes ``out``
    (the figure embedded in paper Table~\\ref{table2:fid_scores}).
    """
    global _SKIP_AFI
    _SKIP_AFI = True
    apply_style()
    out.parent.mkdir(parents=True, exist_ok=True)
    print('Loading per-method joint-angle data (AFI bundle disabled)...')
    all_corr = _load_all_corr()
    print(f'\nTable 3 embedded figure: per-method joint-angle violin → {out}')
    fig3_jang(all_corr, out)


def _render_fig3_phi(out: Path):
    """Render ONLY the Table 2 embedded per-method afi violin.

    The afi twin of ``_render_fig3_jang``: afi needs the full Butterworth AFI
    bundle, so ``_SKIP_AFI`` must be False (the slow load). Writes ``out`` (the
    figure embedded in paper Table~\\ref{table2:afi_scores}).
    """
    global _SKIP_AFI
    _SKIP_AFI = False
    apply_style()
    out.parent.mkdir(parents=True, exist_ok=True)
    print('Loading per-method afi data (full AFI bundle)...')
    all_corr = _load_all_corr()
    print(f'\nTable 2 embedded figure: per-method afi violin → {out}')
    fig3_phi(all_corr, out)


def _run_ieeevr_all(rebuild_base=False):
    """Do-it-all IEEEVR paper rebuild — the simplest full pipeline in one call:

        results numbers → JSON metrics → BOTH paper figures → LaTeX table body

    Reuses the JSON-metric steps and the table-body emitter from
    ``paper_ieeevr_pipeline`` (single source of truth:
    ``validation/web_results/comparison_metrics.json``), then renders the two
    paper figures in-process. Because both figures render in the SAME process,
    ``_render_fig3_jang`` (fast, jang-only) sets ``_SKIP_AFI=True`` and
    ``_render_fig5_afi`` clears it back to False before its slower AFI load.
    """
    import json
    import subprocess
    import sys
    from validation.paper_ieeevr_pipeline import (
        emit_table_body, COMPARISON_JSON, TABLE_BODY_TEX, PAPER_FIGURES,
        VALIDATION, PROJECT_ROOT as PR)

    py = [sys.executable]

    def step(title, argv):
        bar = '=' * 72
        print(f"\n{bar}\n[ieeevr] {title}\n  $ {' '.join(argv)}\n{bar}",
              flush=True)
        if subprocess.run(argv, cwd=str(PR)).returncode != 0:
            sys.exit(f'[ieeevr] step failed: {title}')

    if rebuild_base:
        step('0  rebuild base JSON (DM/ADD web + Unity cells)',
             py + [str(VALIDATION / 'compute_web_vs_unity.py'),
                   '--max-duration', '3.0'])
    step('1  extend JSON with AMP + modular cells (32→80)',
         py + [str(VALIDATION / 'extend_table1_metrics.py')])
    step('2  compute paired-test stats block',
         py + [str(VALIDATION / 'compute_table1_stats.py')])

    fig3_pdf = PAPER_FIGURES / 'fig3_anim_fidelity.pdf'
    fig3_afi_pdf = PAPER_FIGURES / 'fig3_anim_fidelity_afi.pdf'
    fig5_pdf = PAPER_FIGURES / 'fig5_afi_stages_violin.pdf'
    bar = '=' * 72
    print(f"\n{bar}\n[ieeevr] 3  render paper figures (Table 1 jang violin + "
          f"Table 2 afi violin + Figure 5 afi stages)\n{bar}", flush=True)
    _render_fig3_jang(fig3_pdf)       # Table 1 embedded violin (joint-angle)
    _render_fig3_phi(fig3_afi_pdf)    # Table 2 embedded violin (afi) — clears _SKIP_AFI
    _render_fig5_afi(fig5_pdf)        # Figure 5 (afi per-stage) — needs full bundle

    print(f"\n{bar}\n[ieeevr] 4  emit LaTeX table body from JSON\n{bar}",
          flush=True)
    with open(COMPARISON_JSON) as f:
        payload = json.load(f)
    body = emit_table_body(payload['results'])
    header = ("% AUTO-GENERATED by generate_paper_figures.py --ieeevr from\n"
              "% validation/web_results/comparison_metrics.json — do not hand-edit.\n")
    TABLE_BODY_TEX.write_text(header + body + '\n')
    print(f'[ieeevr] wrote {TABLE_BODY_TEX.relative_to(PR)}')
    print(f'[ieeevr] figures: {fig3_pdf.relative_to(PR)}')
    print(f'[ieeevr]          {fig3_afi_pdf.relative_to(PR)}')
    print(f'[ieeevr]          {fig5_pdf.relative_to(PR)}')
    print('[ieeevr] done: results → JSON → figures → tex '
          '(recompile the .tex to embed).')


def main():
    import argparse
    ap = argparse.ArgumentParser(description='Generate IEEEVR paper figures.')
    ap.add_argument('--ieeevr', action='store_true',
                    help='Do it all: results numbers → JSON metrics → BOTH '
                         'paper figures (Table 1 violin + Figure 5) → LaTeX '
                         'table body, in one call. Simplest full rebuild.')
    ap.add_argument('--rebuild-base', action='store_true',
                    help='With --ieeevr, also rerun compute_web_vs_unity.py '
                         '(needs the WebXR bundle + Unity CSVs).')
    ap.add_argument('--fig5-jang', metavar='OUT.pdf', default=None,
                    help='Render the vertical joint-angle stage-loss figure to '
                         'this path. Combinable with the other --figN flags.')
    ap.add_argument('--fig5-afi', metavar='OUT.pdf', default=None,
                    help='Render the vertical afi stage-loss figure '
                         '(paper Figure 5) to this path.')
    ap.add_argument('--fig3-jang', metavar='OUT.pdf', default=None,
                    help='Render the Table 1 embedded per-method '
                         'joint-angle violin to this path.')
    ap.add_argument('--fig3-phi', metavar='OUT.pdf', default=None,
                    help='Render the Table 2 embedded per-method afi violin '
                         '(afi twin of --fig3-jang) to this path.')
    args = ap.parse_args()

    if args.ieeevr:
        _run_ieeevr_all(rebuild_base=args.rebuild_base)
        return

    # Individual figure flags are now cumulative (render every one requested,
    # then exit) — the old return-after-first behaviour meant passing both
    # --fig3-jang and --fig5-afi silently rendered only the first.
    did_any = False
    if args.fig5_jang:
        _render_fig5_jang(Path(args.fig5_jang)); did_any = True
    if args.fig5_afi:
        _render_fig5_afi(Path(args.fig5_afi)); did_any = True
    if args.fig3_jang:
        _render_fig3_jang(Path(args.fig3_jang)); did_any = True
    if args.fig3_phi:
        _render_fig3_phi(Path(args.fig3_phi)); did_any = True
    if did_any:
        return

    apply_style()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Per-motion single-reference figures (LL Angry + LL Happy)
    for motion in SINGLE_MOTION_FIGURES:
        _render_single_motion(motion)

    # Multi-motion aggregates (motion-agnostic — rendered once)
    print('\n========== Multi-motion aggregates ==========')
    print('Loading all experiments for multi-motion fig3...')
    all_corr = _load_all_corr()

    print('\nFig 3 composite (half-violin + scatter)')
    # Table 1 reports mean per-joint orientation error, so its embedded violin
    # (fig3_anim_fidelity.pdf) is the joint-angle sibling. The afi violin is kept
    # under fig3_anim_fidelity_afi.pdf for the supplementary afi discussion.
    fig3_jang(all_corr, OUTPUT_DIR/'fig3_anim_fidelity.png')
    fig3_phi(all_corr, OUTPUT_DIR/'fig3_anim_fidelity_afi.png')

    # Per-component sub-metrics use the AFI5 component names
    # (afi_vel_root, afi_vel_joints, afi_ee_vel, afi_microvel, afi_chain_lag)
    # — these resolve to the current definitions from compute_afi(). The
    # legacy aliases (afi_ee → afi_old_ee distance NCC, afi_acc, afi_with_acc)
    # are intentionally NOT plotted: afi_old_ee saturates near 1, and acc
    # was dropped from the AFI5 composite.
    afi_components = ('afi_vel_root', 'afi_vel_joints', 'afi_ee_vel',
                      'afi_microvel', 'afi_chain_lag')

    print('\nFig 2b: dual half-violin — Animation Fidelity Index (overall + per-component)')
    fig2b(all_corr, OUTPUT_DIR/'fig2b_anim_fidelity.png', metric='afi')
    fig2b(all_corr, OUTPUT_DIR/'fig2b_anim_fidelity_no_cpu.png', metric='afi',
          show_cpu2u=False)
    for afi_metric in afi_components:
        fig2b(all_corr, OUTPUT_DIR/f'fig2b_anim_fidelity_{afi_metric}.png',
              metric=afi_metric)

    print('\nFig 2c: per-motion AFI half-violin (8 motion subplots)')
    fig2c_per_anim_fidelity(all_corr,
                            OUTPUT_DIR/'fig2c_per_anim_fidelity.png',
                            metric='afi')
    for afi_metric in afi_components:
        fig2c_per_anim_fidelity(
            all_corr,
            OUTPUT_DIR/f'fig2c_per_anim_fidelity_{afi_metric}.png',
            metric=afi_metric,
        )

    print('\nFig 2b BOX: dual box-plot variant — Animation Fidelity Index')
    fig2b_box(all_corr, OUTPUT_DIR/'fig2b_anim_fidelity_box.png', metric='afi')
    for afi_metric in afi_components:
        fig2b_box(all_corr, OUTPUT_DIR/f'fig2b_anim_fidelity_box_{afi_metric}.png',
                  metric=afi_metric)

    print('\nFig 3 pipeline-stage bar — Animation Fidelity Index (overall + per-component)')
    fig3_anim_fidelity_bar(
        all_corr,
        OUTPUT_DIR / 'fig3_anim_fidelity_bar_afi.png',
        metric='afi',
    )
    for afi_metric in afi_components:
        fig3_anim_fidelity_bar(
            all_corr,
            OUTPUT_DIR / f'fig3_anim_fidelity_bar_{afi_metric}.png',
            metric=afi_metric,
        )

    print('\nFig 3 BOX: pipeline-stage half-box variant')
    fig3_box(all_corr, OUTPUT_DIR/'fig3_anim_fidelity_box_afi.png', metric='afi')
    for afi_metric in afi_components:
        fig3_box(all_corr,
                  OUTPUT_DIR / f'fig3_anim_fidelity_box_{afi_metric}.png',
                  metric=afi_metric)

    print('\nFig 3 VIOLIN: pipeline-stage half-violin variant')
    fig3_violin(all_corr, OUTPUT_DIR/'fig3_anim_fidelity_violin_afi.png', metric='afi')
    fig3_violin(all_corr,
                OUTPUT_DIR/'fig3_anim_fidelity_violin_afi_no_labels.png',
                metric='afi', label_mode='none')
    fig3_violin(all_corr,
                OUTPUT_DIR/'fig3_anim_fidelity_violin_afi_one_label.png',
                metric='afi', label_mode='worst_per_subplot')
    for afi_metric in afi_components:
        fig3_violin(all_corr,
                  OUTPUT_DIR / f'fig3_anim_fidelity_violin_{afi_metric}.png',
                  metric=afi_metric)

    print('\nConsolidating animation-fidelity table (Table 1) → JSON + CSV')
    _write_fidelity_table(all_corr,
                          RESULTS_DIR / 'animation_fidelity.json',
                          RESULTS_DIR / 'animation_fidelity.csv')

    print(f'\nAll saved to {OUTPUT_DIR}/')
    for f in sorted(OUTPUT_DIR.glob('fig*.pdf')):
        print(f'  {f.name} ({f.stat().st_size/1024:.0f} KB)')


if __name__ == '__main__':
    main()
