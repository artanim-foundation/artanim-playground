"""Retargeting error = correlation between raw FBX bones (ground-truth mocap)
and the REF CSV that feeds each pipeline. Measures retarget fidelity *before*
any physics simulation is applied.

We compute retargeting for four retarget pipelines:
  * ``DReCon`` / ``DM`` — Unity humanoid rig REF CSV recorded during
    modular_agents playback (``validation/deepmimic/results/modular_agents_*``).
  * ``mink`` — MuJoCo REF CSV produced by ``mjcf_tools/fbx2mj_mink.py`` and
    materialised by ``validation/deepmimic/compare_ref.py`` (non-smooth
    variant, ``*_mink_REF.csv`` inside ``validation/deepmimic/results/{exp}/``).
    Taken from canonical DM-MM / DM-LL experiments.
  * ``mink_smooth`` — smoothed MuJoCo REF (``*_mink_smooth_REF.csv``) used by
    the AMP-LL and ADD-LL pipelines.

For each (method, skeleton, motion) we:
  1. Extract FBX → CSV at 125 Hz via Blender (cached in ``/tmp/fbx_ref_csv/``).
  2. Load paired REF CSV.
  3. Search for the best cyclic time lag via Pearson on Hips-relative
     end-effector distances (RightFoot, LeftFoot, LeftHand, RightHand).
  4. Compute {localrot, ee, vel} cross-correlations at that lag.
  5. Emit JSON with per-motion metrics + per-skeleton mean.

Output: ``validation/deepmimic/results/paper/retargeting_error.json``
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / 'validation' / 'deepmimic' / 'results'
OUT_JSON = RESULTS_DIR / 'paper' / 'retargeting_error.json'

FBX_CACHE = Path('/tmp/fbx_ref_csv')
FBX_CACHE.mkdir(parents=True, exist_ok=True)

BLENDER_SCRIPT = PROJECT_ROOT / 'validation' / 'extract_fbx_bones.py'

# Re-import the metric functions from the figure generator so we stay in sync.
import sys
sys.path.insert(0, str(PROJECT_ROOT))
from validation.generate_paper_figures import (  # noqa: E402
    _strip, local_rot_corr, ee_pos_corr, ang_vel_corr, get_dt, clean,
)
from validation.evaluate_animation_fidelity_unity import compute_afi  # noqa: E402
from validation.experiments_config import EXPERIMENTS, MOTIONS  # noqa: E402


# ---------------------------------------------------------------------------
def find_fbx(motion: str, skeleton: str) -> Path | None:
    anim_dir = PROJECT_ROOT / 'animations' / 'Runtime' / skeleton
    # Prefer newest (20251023_... over 20251001..._LL) — newer files are what
    # the newest Unity exports were built from.
    cands = sorted(anim_dir.glob(f'*WalkCycle{motion}_{skeleton}.fbx'), reverse=True)
    return cands[0] if cands else None


def ensure_fbx_csv(fbx: Path, skeleton: str, motion: str,
                    fps: float = 125.0) -> Path:
    """Run Blender extractor if cached CSV missing. Cache key includes mtime
    and sampling rate so we can compare against REFs at 125 Hz (Unity rig)
    and 31.25 Hz (MuJoCo ``ctrl_dt=0.032``) without re-extraction clashes."""
    mtime = int(fbx.stat().st_mtime)
    fps_tag = f'fps{int(round(fps * 100)):05d}'  # 12500 or 03125
    out = FBX_CACHE / f'{skeleton}_{motion}_{mtime}_{fps_tag}.csv'
    if out.exists():
        return out
    cmd = [
        'blender', '--background', '--factory-startup',
        '--python', str(BLENDER_SCRIPT), '--',
        str(fbx), str(out), f'--fps={fps}',
    ]
    print(f'  extracting {fbx.name} @ {fps:g} Hz → {out.name}')
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if r.returncode != 0 or not out.exists():
        print(r.stdout[-500:], r.stderr[-500:])
        raise RuntimeError(f'Blender extraction failed for {fbx}')
    return out


def _ref_fps(ref_csv: Path) -> float:
    """Read the time column delta to infer the sampling rate. Falls back to
    125 Hz if the file has fewer than two rows or no ``time`` column."""
    df = pd.read_csv(ref_csv, usecols=[0, 1, 2])
    if 'time' in df.columns and len(df) > 1:
        dt = float(df['time'].iloc[1] - df['time'].iloc[0])
        if dt > 1e-6:
            return 1.0 / dt
    return 125.0


# ---------------------------------------------------------------------------
def _find_ref_csv(mod_dir: Path, motion: str, skeleton: str) -> Path | None:
    # REF files have various naming quirks (DRe_Con, DReCon2, MM__DReCon).
    pat = f'*WalkCycle{motion}_{skeleton}_*_REF.csv'
    cands = [c for c in mod_dir.glob(pat) if 'Puppet' not in c.name]
    return cands[0] if cands else None


def _find_mink_ref(category: str, motion: str, *, smooth: bool) -> Path | None:
    """Resolve the ``*_mink[_smooth]_REF.csv`` that belongs to the canonical
    run for ``(category, motion)``. ``category`` must be a key of
    ``experiments_config.EXPERIMENTS`` (``DM-LL``, ``AMP-LL`` ...)."""
    if category not in EXPERIMENTS:
        return None
    exps = EXPERIMENTS[category]
    idx = MOTIONS.index(motion) if motion in MOTIONS else -1
    if idx < 0 or idx >= len(exps):
        return None
    if exps[idx] is None:
        return None
    exp_dir = RESULTS_DIR / exps[idx]
    tag = '_mink_smooth_REF.csv' if smooth else '_mink_REF.csv'
    cands = sorted(exp_dir.glob(f'*WalkCycle{motion}_*{tag}'))
    return cands[0] if cands else None


def _best_lag(ref: pd.DataFrame, fbx: pd.DataFrame, max_lag: int = 260) -> int:
    """Lag (in frames) of FBX vs REF that maximizes |ρ| on concatenated EE
    distances for RightFoot, LeftFoot, LeftHand, RightHand."""
    n = min(len(ref), len(fbx))
    if n < 50:
        return 0
    joints = ['_RightFoot', '_LeftFoot', '_LeftHand', '_RightHand']
    def sig(df):
        arr = []
        h = df[[f'_pos_Hips_{c}' for c in 'xyz']].values[:n]
        for j in joints:
            p = df[[f'_pos{j}_{c}' for c in 'xyz']].values[:n]
            arr.append(np.linalg.norm(p - h, axis=1))
        return np.concatenate(arr)
    r_all = sig(ref); f_all = sig(fbx)
    best = -1.0; best_lag = 0
    L = len(r_all) // len(joints)  # per-joint length
    # Never search a lag larger than the shortest usable window or the
    # per-joint slice collapses to zero length and corrcoef crashes.
    max_lag = int(min(max_lag, L - 10))
    if max_lag <= 0:
        return 0
    for lag in range(-max_lag, max_lag + 1, 1):
        if lag == 0:
            r_slice, f_slice = r_all, f_all
        else:
            # Apply lag per joint (not across the concatenation boundary).
            if lag > 0:
                r_slice = np.concatenate([r_all[i*L + lag : (i+1)*L] for i in range(len(joints))])
                f_slice = np.concatenate([f_all[i*L : (i+1)*L - lag] for i in range(len(joints))])
            else:
                r_slice = np.concatenate([r_all[i*L : (i+1)*L + lag] for i in range(len(joints))])
                f_slice = np.concatenate([f_all[i*L - lag : (i+1)*L] for i in range(len(joints))])
        if len(r_slice) < 50 or r_slice.std() < 1e-8 or f_slice.std() < 1e-8:
            continue
        c = abs(np.corrcoef(r_slice, f_slice)[0, 1])
        if c > best:
            best = c; best_lag = lag
    return best_lag


def _load_and_align(fbx_csv: Path, ref_csv: Path):
    fbx = _strip(pd.read_csv(fbx_csv))
    ref = _strip(pd.read_csv(ref_csv))
    lag = _best_lag(ref, fbx, max_lag=260)
    n = min(len(ref), len(fbx))
    if lag >= 0:
        ref_s = ref.iloc[lag:n].reset_index(drop=True)
        fbx_s = fbx.iloc[:len(ref_s)].reset_index(drop=True)
    else:
        ref_s = ref.iloc[:n+lag].reset_index(drop=True)
        fbx_s = fbx.iloc[-lag:n].reset_index(drop=True)
    m = min(len(ref_s), len(fbx_s))
    return ref_s.iloc[:m].reset_index(drop=True), fbx_s.iloc[:m].reset_index(drop=True), lag


# ---------------------------------------------------------------------------
def _corr_row(fbx_csv: Path, ref_csv: Path) -> dict:
    ref_df, fbx_df, lag = _load_and_align(fbx_csv, ref_csv)
    row = {
        'localrot':  abs(local_rot_corr(ref_df, fbx_df)),
        'ee':        abs(ee_pos_corr(ref_df, fbx_df)),
        'vel':       abs(ang_vel_corr(ref_df, fbx_df)),
        'lag_frames': int(lag),
        'n_frames':   int(len(ref_df)),
    }
    # Animation Fidelity Index (cosine similarity of 56D kinematic signal)
    try:
        dt = get_dt(ref_df)
        r = clean(ref_df) if 'counter_' in ref_df.columns else ref_df
        f = clean(fbx_df) if 'counter_' in fbx_df.columns else fbx_df
        n = min(len(r), len(f))
        afi = compute_afi(r.iloc[:n].reset_index(drop=True),
                          f.iloc[:n].reset_index(drop=True), dt)
        row.update(afi)
    except (ValueError, KeyError, IndexError) as e:
        print(f'    [AFI] failed: {e}')
        row.update({'afi': float('nan'), 'afi_vel': float('nan'),
                    'afi_acc': float('nan'), 'afi_ee': float('nan')})
    return row


def run():
    results = {}  # {method: {skeleton: {motion: {metric: v}}}}

    # ── Unity-rig retargeting (modular_agents DReCon / DM) ────────────────
    for method, dirname in [('DM', 'modular_agents_DM'),
                            ('DReCon', 'modular_agents_DReCon')]:
        results[method] = {}
        mod_dir = RESULTS_DIR / dirname
        for skel in ('LL', 'MM'):
            results[method][skel] = {}
            for motion in MOTIONS:
                fbx = find_fbx(motion, skel)
                if fbx is None:
                    print(f'{method}/{skel}/{motion}: no FBX found — skip')
                    continue
                ref = _find_ref_csv(mod_dir, motion, skel)
                if ref is None:
                    print(f'{method}/{skel}/{motion}: no REF CSV — skip')
                    continue
                print(f'{method}/{skel}/{motion}: fbx={fbx.name} ref={ref.name}')
                fbx_csv = ensure_fbx_csv(fbx, skel, motion, fps=_ref_fps(ref))
                row = _corr_row(fbx_csv, ref)
                results[method][skel][motion] = row
                print(f'   localrot={row["localrot"]:.3f} ee={row["ee"]:.3f} '
                      f'vel={row["vel"]:.3f} lag={row["lag_frames"]}')

    # ── Puppet (mjWeld) retargeting — FBX vs Puppet PHY trajectories ──────
    # The Puppet framework reconstructs the skeleton through mjWeld before
    # producing its physics rollout. We treat FBX↔PHY correlation as the
    # effective retarget fidelity for this pipeline. LL uses ``_Puppet_``
    # casing, MM uses ``_PUPPET_`` (both variants are matched).
    results['Puppet'] = {}
    puppet_dir = RESULTS_DIR / 'modularAgents_Puppet'
    for skel in ('LL', 'MM'):
        results['Puppet'][skel] = {}
        for motion in MOTIONS:
            fbx = find_fbx(motion, skel)
            if fbx is None:
                print(f'Puppet/{skel}/{motion}: no FBX found — skip')
                continue
            phy_cands = []
            for pat in (
                f'*WalkCycle{motion}_{skel}_Puppet_PHY.csv',
                f'*WalkCycle{motion}_{skel}Puppet_PHY.csv',
                f'*WalkCycle{motion}_{skel}_PUPPET_PHY.csv',
                f'*WalkCycle{motion}_{skel}PUPPET_PHY.csv',
            ):
                phy_cands = sorted(puppet_dir.glob(pat))
                if phy_cands:
                    break
            if not phy_cands:
                print(f'Puppet/{skel}/{motion}: no PHY CSV — skip')
                continue
            phy = phy_cands[0]
            print(f'Puppet/{skel}/{motion}: fbx={fbx.name} phy={phy.name}')
            fbx_csv = ensure_fbx_csv(fbx, skel, motion, fps=_ref_fps(phy))
            row = _corr_row(fbx_csv, phy)
            results['Puppet'][skel][motion] = row
            print(f'   localrot={row["localrot"]:.3f} ee={row["ee"]:.3f} '
                  f'vel={row["vel"]:.3f} lag={row["lag_frames"]}')

    # ── MuJoCo-rig retargeting (fbx2mj_mink → compare_ref.py REF CSVs) ────
    # ``mink`` uses DM-MM / DM-LL non-smooth REFs; ``mink_smooth`` uses
    # AMP-LL smoothed REFs (the variant AMP and ADD train against).
    for method, lookup in [
        ('mink', {'MM': ('DM-MM', False), 'LL': ('DM-LL', False)}),
        ('mink_smooth', {'LL': ('AMP-LL', True)}),
    ]:
        results[method] = {}
        for skel, (cat, smooth) in lookup.items():
            results[method][skel] = {}
            for motion in MOTIONS:
                fbx = find_fbx(motion, skel)
                if fbx is None:
                    print(f'{method}/{skel}/{motion}: no FBX found — skip')
                    continue
                ref = _find_mink_ref(cat, motion, smooth=smooth)
                if ref is None or not ref.exists():
                    print(f'{method}/{skel}/{motion}: no {cat} REF CSV — skip')
                    continue
                print(f'{method}/{skel}/{motion}: fbx={fbx.name} ref={ref.name}')
                fbx_csv = ensure_fbx_csv(fbx, skel, motion, fps=_ref_fps(ref))
                row = _corr_row(fbx_csv, ref)
                results[method][skel][motion] = row
                print(f'   localrot={row["localrot"]:.3f} ee={row["ee"]:.3f} '
                      f'vel={row["vel"]:.3f} lag={row["lag_frames"]}')

    # Aggregate means (across motions, NaN-safe).
    summary = {}
    for method in results:
        summary[method] = {}
        for skel in results[method]:
            rows = list(results[method][skel].values())
            if not rows:
                continue
            agg = {}
            for k in ('localrot', 'ee', 'vel',
                      'afi', 'afi_vel', 'afi_acc', 'afi_ee', 'afi_with_acc'):
                vals = [r[k] for r in rows if k in r and not np.isnan(r.get(k, float('nan')))]
                agg[f'{k}_mean'] = float(np.mean(vals)) if vals else float('nan')
                agg[f'{k}_std']  = float(np.std(vals))  if vals else float('nan')
            agg['n_motions'] = len(rows)
            summary[method][skel] = agg

    out = {'per_motion': results, 'summary': summary, 'metrics': {
        'localrot': 'Local rotation Euler cross-correlation (|ρ|) — legacy',
        'ee': 'End-effector distance-from-Hips cross-correlation (|ρ|) — legacy',
        'vel': 'Angular velocity cross-correlation (|ρ|) — legacy',
        'afi': 'Animation Fidelity Index — cosine similarity of 26D kinematic signal [celerity(22), EE-dist(4)] (non-negative, range [0, 1])',
        'afi_vel': 'AFI celerity component — |angular velocity| cosine similarity (22D, range [0, 1])',
        'afi_ee': 'AFI end-effector component — EE-to-root distance cosine similarity (4D, range [0, 1])',
        'afi_acc': 'AFI acceleration side metric — angular acceleration cosine similarity (22D, not in composite)',
    }}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, 'w') as fh:
        json.dump(out, fh, indent=2)
    print(f'\nwrote {OUT_JSON}')
    for m in summary:
        for s in summary[m]:
            a = summary[m][s]
            afi_str = f'  AFI={a["afi_mean"]:.3f}±{a["afi_std"]:.3f}' if not np.isnan(a.get('afi_mean', float('nan'))) else ''
            print(f'  {m}-{s}: localrot={a["localrot_mean"]:.3f}±{a["localrot_std"]:.3f}  '
                  f'ee={a["ee_mean"]:.3f}±{a["ee_std"]:.3f}  '
                  f'vel={a["vel_mean"]:.3f}±{a["vel_std"]:.3f}{afi_str}  (n={a["n_motions"]})')


if __name__ == '__main__':
    run()
