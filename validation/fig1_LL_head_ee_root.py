#!/usr/bin/env python3
"""fig1_LL_head_ee_root — LL Happy multi-section figure (A4 portrait).

Per-column = method (full version: DRECON, UNITY_DM, MJX_DM, MJX_AMP, MJX_ADD;
DM-only version: just MJX_DM).

Sections, top to bottom:

  Row 0   sagittal stick snapshots per method (equal-aspect, meter:meter)
  Row 1   root linear speed |v_root| (m/s) — ref + result
  Row 2   head linear speed |v_head| (m/s) — ref + result
  Rows 3-6   end-effector relative velocity magnitude |v_ee − v_root| (m/s)
          (LeftHand / RightHand / LeftFoot / RightFoot)

Run:
  uv run validation/fig1_LL_head_ee_root.py
"""
from __future__ import annotations
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import PchipInterpolator

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

from validation.generate_paper_figures import (  # noqa: E402
    METHODS, PANEL_TITLES,
    C, LS, LW, FILL_ALPHA, EES,
    _sticks, _fig2_sources, get_dt,
    ylim_row, load_all,
)

OUT_FULL = PROJECT_ROOT / 'papers' / 'preprint' / 'figures' / 'fig1_LL_head_ee_root.pdf'
OUT_DM = PROJECT_ROOT / 'papers' / 'preprint' / 'figures' / 'fig1_LL_head_ee_root_DM.pdf'

MOTION = 'Happy'
MAX_T = 3.0

YL_FS = 6
SMOOTH_FACTOR = 4  # spline up-sample factor for velocity curves


def _vel_xyz(df, joint, max_t):
    cols = [f'_pos_{joint}_{c}' for c in 'xyz']
    if df is None or not all(c in df.columns for c in cols):
        return None
    dt = get_dt(df)
    n = min(len(df), int(max_t / dt) + 2)
    p = df[cols].iloc[:n].to_numpy(dtype=float)
    if len(p) < 3:
        return None
    v = np.gradient(p, dt, axis=0)
    speed = np.linalg.norm(v, axis=1)
    t = np.arange(len(p)) * dt
    mask = t <= max_t
    return t[mask], v[mask, 0], v[mask, 1], v[mask, 2], speed[mask]


def _root_speed(df, max_t):
    v = _vel_xyz(df, 'Hips', max_t)
    if v is None:
        return None
    t, _, _, _, s = v
    return t, s


def _rel_vel_speed(df, joint, max_t):
    """|v_joint − v_hips| over time."""
    j = _vel_xyz(df, joint, max_t)
    h = _vel_xyz(df, 'Hips', max_t)
    if j is None or h is None:
        return None
    tj, vjx, vjy, vjz, _ = j
    _, vhx, vhy, vhz, _ = h
    n = min(len(tj), len(vhx))
    rv = np.stack(
        [vjx[:n] - vhx[:n], vjy[:n] - vhy[:n], vjz[:n] - vhz[:n]], axis=1
    )
    return tj[:n], np.linalg.norm(rv, axis=1)


def _smooth_pair(tr, yr, ts, ys, factor=SMOOTH_FACTOR):
    """Smooth ref and result onto the same dense timeline (for fill_between)."""
    if tr is None and ts is None:
        return None, None, None
    n_min = min(len(tr) if tr is not None else 10**9,
                len(ts) if ts is not None else 10**9)
    if tr is not None:
        tr, yr = tr[:n_min], yr[:n_min]
    if ts is not None:
        ts, ys = ts[:n_min], ys[:n_min]
    base_t = tr if tr is not None else ts
    if len(base_t) < 4 or factor <= 1:
        return base_t, yr, ys
    t_dense = np.linspace(base_t[0], base_t[-1],
                          (len(base_t) - 1) * factor + 1)
    yr_d = PchipInterpolator(tr, yr)(t_dense) if tr is not None else None
    ys_d = PchipInterpolator(ts, ys)(t_dense) if ts is not None else None
    return t_dense, yr_d, ys_d


def _layout_for(n_methods):
    """Per-figure dimensions and gridspec choices."""
    n_ee = len(EES)
    if n_methods == 1:
        # Full A4 page; sticks fills the column at meter:meter aspect.
        # Page margins: ~0.5 in left/right, top/bottom.
        fig_w = 8.27
        fig_h = 11.69
        left, right = 0.10, 0.95
        # Tuned so sticks_H/col_w ≈ data_y_range/data_x_range (≈ 1.5/4.7 ≈ 0.32).
        sticks_h = 1.95
        spacer_h = 0.35  # holds Forward (m) label at sticks_y0 - 2.5em
        has_spacer = True
        forward_offset_em = 2.5
    else:
        # Compact 5-column figure; gap between sticks and root reduced by ~4em.
        fig_w = 7.0
        fig_h = 7.0 * 297.0 / 210.0
        left, right = 0.10, 0.985
        sticks_h = 0.5
        spacer_h = 0.0
        has_spacer = False
        forward_offset_em = 2.5

    if has_spacer:
        h_ratios = [sticks_h, spacer_h, 1.0, 1.0] + [1.0] * n_ee
    else:
        h_ratios = [sticks_h, 1.0, 1.0] + [1.0] * n_ee
    return dict(
        n_ee=n_ee, fig_w=fig_w, fig_h=fig_h, left=left, right=right,
        h_ratios=h_ratios, has_spacer=has_spacer,
        forward_offset_em=forward_offset_em,
    )


def _render(methods, out_path):
    print(f'[fig1] loading sources for LL {MOTION} (cols={len(methods)})')
    sources = load_all(MOTION)
    f2s, f2r = _fig2_sources(sources)

    n_methods = len(methods)
    L = _layout_for(n_methods)
    n_ee = L['n_ee']
    has_spacer = L['has_spacer']

    sticks_idx = 0
    if has_spacer:
        spacer_idx = 1
        root_idx = 2
        head_idx = 3
        ee_idx = list(range(4, 4 + n_ee))
    else:
        spacer_idx = None
        root_idx = 1
        head_idx = 2
        ee_idx = list(range(3, 3 + n_ee))

    nr = len(L['h_ratios'])
    fig, axes = plt.subplots(
        nr, n_methods, figsize=(L['fig_w'], L['fig_h']),
        gridspec_kw={'height_ratios': L['h_ratios']},
        squeeze=False,
    )
    fig.subplots_adjust(hspace=0.10, wspace=0.08,
                        left=L['left'], right=L['right'],
                        top=0.96, bottom=0.05)

    if has_spacer:
        for mi in range(n_methods):
            axes[spacer_idx, mi].set_visible(False)

    for mi, m in enumerate(methods):
        res, mref = f2s[m], f2r[m]
        # -------- Sticks --------------------------------------------------
        ax = axes[sticks_idx, mi]
        ax.set_title(PANEL_TITLES[m], fontsize=6.5, color='black',
                     loc='left', pad=3)
        _sticks(ax, mref, C['REF'], 0.3, alpha=0.35, max_t=MAX_T)
        if res is not None:
            _sticks(ax, res, C[m], 0.5, alpha=0.55, max_t=MAX_T)
        else:
            ax.text(0.5, 0.5, 'N/A', ha='center', va='center',
                    transform=ax.transAxes, fontsize=9, color='#aaa')
        ax.set_ylim(-0.05, 1.45)
        # Lock meter:meter scaling. For DM-only the sticks subplot fills the
        # full column width — adjustable='datalim' keeps the box at its
        # gridspec allocation and expands x-data limits to match aspect.
        if n_methods == 1:
            ax.set_aspect('equal', adjustable='datalim')
        else:
            ax.set_aspect('equal', anchor='N')
        ax.axhline(y=0, color='gray', lw=0.2, ls='--')
        ax.grid(False)
        ax.tick_params(which='both', length=2.5, width=0.4, color='#909090',
                       labelsize=5)
        for sp in ax.spines.values():
            sp.set_color('#b0b0b0'); sp.set_linewidth(0.5)
        if mi == 0:
            ax.set_ylabel('Height (m)', fontsize=YL_FS)
        else:
            ax.tick_params(labelleft=False)

        # -------- Root linear speed --------------------------------------
        ax = axes[root_idx, mi]
        ref_root = _root_speed(mref, MAX_T)
        res_root = _root_speed(res, MAX_T)
        tr_t = ref_root[0] if ref_root is not None else None
        tr_y = ref_root[1] if ref_root is not None else None
        ts_t = res_root[0] if res_root is not None else None
        ts_y = res_root[1] if res_root is not None else None
        td, yref_d, yres_d = _smooth_pair(tr_t, tr_y, ts_t, ts_y)
        if td is not None:
            if yres_d is not None:
                ax.plot(td, yres_d, color=C[m], ls=LS[m], lw=LW[m], zorder=2)
                if yref_d is not None:
                    ax.fill_between(td, yref_d, yres_d, alpha=FILL_ALPHA,
                                    color=C[m], zorder=1)
            if yref_d is not None:
                ax.plot(td, yref_d, color=C['REF'], ls=LS['REF'],
                        lw=LW['REF'], zorder=3)
        ax.grid(True, color='#c0c0c0', alpha=0.6, linewidth=0.4, zorder=0)
        ax.tick_params(which='both', length=0, labelsize=5)
        for sp in ax.spines.values():
            sp.set_color('#b0b0b0'); sp.set_linewidth(0.5)
        if mi == 0:
            ax.set_ylabel('Root |v| (m/s)', fontsize=YL_FS)
        else:
            ax.tick_params(labelleft=False)
        ax.tick_params(labelbottom=False)
        ax.set_xlim(0, MAX_T)

        # -------- Head linear speed --------------------------------------
        ax = axes[head_idx, mi]
        ref_speed = _vel_xyz(mref, 'Head', MAX_T)
        res_speed = _vel_xyz(res, 'Head', MAX_T)
        tr_t = ref_speed[0] if ref_speed is not None else None
        tr_y = ref_speed[4] if ref_speed is not None else None
        ts_t = res_speed[0] if res_speed is not None else None
        ts_y = res_speed[4] if res_speed is not None else None
        td, yref_d, yres_d = _smooth_pair(tr_t, tr_y, ts_t, ts_y)
        if td is not None:
            if yres_d is not None:
                ax.plot(td, yres_d, color=C[m], ls=LS[m], lw=LW[m], zorder=2)
                if yref_d is not None:
                    ax.fill_between(td, yref_d, yres_d, alpha=FILL_ALPHA,
                                    color=C[m], zorder=1)
            if yref_d is not None:
                ax.plot(td, yref_d, color=C['REF'], ls=LS['REF'],
                        lw=LW['REF'], zorder=3)
        ax.grid(True, color='#c0c0c0', alpha=0.6, linewidth=0.4, zorder=0)
        ax.tick_params(which='both', length=0, labelsize=5)
        for sp in ax.spines.values():
            sp.set_color('#b0b0b0'); sp.set_linewidth(0.5)
        if mi == 0:
            ax.set_ylabel('Head |v| (m/s)', fontsize=YL_FS)
        else:
            ax.tick_params(labelleft=False)
        ax.tick_params(labelbottom=False)
        ax.set_xlim(0, MAX_T)

        # -------- EE relative velocity ----------------------------------
        for ei, (j, elbl) in enumerate(EES):
            ax = axes[ee_idx[ei], mi]
            limb_name = elbl.split(' (')[0]

            ref_rv = _rel_vel_speed(mref, j[1:], MAX_T)
            res_rv = _rel_vel_speed(res, j[1:], MAX_T)
            tr_t = ref_rv[0] if ref_rv is not None else None
            tr_y = ref_rv[1] if ref_rv is not None else None
            ts_t = res_rv[0] if res_rv is not None else None
            ts_y = res_rv[1] if res_rv is not None else None
            td, yref_d, yres_d = _smooth_pair(tr_t, tr_y, ts_t, ts_y)
            if td is not None:
                if yres_d is not None:
                    ax.plot(td, yres_d, color=C[m], ls=LS[m], lw=LW[m],
                            zorder=2)
                    if yref_d is not None:
                        ax.fill_between(td, yref_d, yres_d, alpha=FILL_ALPHA,
                                        color=C[m], zorder=1)
                if yref_d is not None:
                    ax.plot(td, yref_d, color=C['REF'], ls=LS['REF'],
                            lw=LW['REF'], zorder=3)

            ax.grid(True, color='#c0c0c0', alpha=0.6, linewidth=0.4, zorder=0)
            ax.tick_params(which='both', length=0, labelsize=5)
            for sp in ax.spines.values():
                sp.set_color('#b0b0b0'); sp.set_linewidth(0.5)
            if mi == 0:
                ax.set_ylabel(f'{limb_name}\nrel. |v| (m/s)', fontsize=YL_FS)
            else:
                ax.tick_params(labelleft=False)
            if ei == n_ee - 1:
                ax.tick_params(axis='x', labelsize=5)
            else:
                ax.tick_params(labelbottom=False)
            ax.set_xlim(0, MAX_T)

    # Unify Y limits per row (all velocities ≥ 0)
    ylim_row(axes[root_idx], pad=1.2, force_zero=True)
    ylim_row(axes[head_idx], pad=1.2, force_zero=True)
    for ri in ee_idx:
        ylim_row(axes[ri], pad=1.2, force_zero=True)

    # "Forward (m)" sits below the sticks row's bottom edge.
    sticks_pos = axes[sticks_idx, 0].get_position()
    one_em = 7 / 72 / fig.get_figheight()
    forward_y = sticks_pos.y0 - L['forward_offset_em'] * one_em
    fig_x_center = (sticks_pos.x0 + axes[sticks_idx, -1].get_position().x1) / 2
    fig.text(fig_x_center, forward_y, 'Forward (m)', fontsize=YL_FS,
             ha='center', va='center')

    last_ee_pos = axes[ee_idx[-1], 0].get_position()
    time_y = max(0.012, last_ee_pos.y0 - 3 * one_em)
    fig.text(fig_x_center, time_y, 'Time (s)', fontsize=YL_FS,
             ha='center', va='center')

    fig.align_ylabels([axes[ri, 0] for ri in
                       [sticks_idx, root_idx, head_idx] + ee_idx])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)
    print(f'[fig1] wrote {out_path.relative_to(PROJECT_ROOT)}')


def main() -> None:
    _render(METHODS, OUT_FULL)
    _render(['MJX_DM'], OUT_DM)


if __name__ == '__main__':
    main()
