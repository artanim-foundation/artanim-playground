#!/usr/bin/env python3
"""Paired stats for table1 (joint-angle error), stored back into the single JSON.

Reads validation/web_results/comparison_metrics.json (the single source that now
holds every table1 cell's Unity joint_angle_err_deg), builds the 16-value
(skel x motion) vector per method, and runs paired t-tests for exactly the
method comparisons the paper prose discusses (previously reported with afi).

Writes a `table1_stats` block back into the JSON (reproducible from the same
file) and prints a paste-ready LaTeX comment block with mean differences +
p-values in the new metric (degrees, lower = better).

Usage:
    uv run validation/compute_table1_stats.py            # write + print
    uv run validation/compute_table1_stats.py --dry-run  # print only
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

from validation.experiments_config import MOTIONS  # noqa: E402

COMPARISON_JSON = PROJECT_ROOT / 'validation' / 'web_results' / 'comparison_metrics.json'
SKELS = ['LL', 'MM']

# Method -> JSON key prefix. Order of the 16 cells is (skel, motion) row-major.
METHODS = {
    'DReCon': 'drecon',
    'ModDM': 'moddm',
    'DM': 'dm',
    'AMP': 'amp',
    'ADD': 'add',
}

# (A, B) paired comparisons matching the prose, reported as B - A so a positive
# mean difference means A has the lower (better) joint-angle error.
COMPARISONS = [
    ('DM', 'ModDM', 'playground DM vs modular-agents DM (prose L548)'),
    ('DM', 'DReCon', 'playground DM vs modular-agents DReCon (prose L549)'),
    ('DM', 'AMP', 'playground DM vs AMP (prose L554)'),
    ('DM', 'ADD', 'playground DM vs ADD (prose L554)'),
    ('ADD', 'AMP', 'ADD vs AMP (prose L555)'),
    ('ADD', 'DM', 'ADD vs playground DM (prose L555)'),
]


def method_vector(results: dict, prefix: str) -> np.ndarray:
    vals = []
    for sk in SKELS:
        for mo in MOTIONS:
            c = results[f'{prefix}_{sk.lower()}_{mo.lower()}']
            vals.append(c['unity']['joint_angle_err_deg'])
    return np.array(vals)


def main():
    ap = argparse.ArgumentParser(description=(__doc__ or '').splitlines()[0])
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    with open(COMPARISON_JSON) as f:
        payload = json.load(f)
    results = payload['results']

    vecs = {m: method_vector(results, p) for m, p in METHODS.items()}
    means = {m: float(v.mean()) for m, v in vecs.items()}

    comparisons = {}
    lines = []
    lines.append('% ===== table1 joint-angle stats (deg, lower=better) — auto: compute_table1_stats.py')
    lines.append('% Paired t-test over the 16 (skeleton x motion) cells. Reproducible from')
    lines.append('% comparison_metrics.json -> table1_stats. NOTE: modular-DM avg is inflated by')
    lines.append('% the LL-Wounded divergence (127 deg); see also *_excl_moddm_wounded below.')
    lines.append(f"% column means (deg): " + ', '.join(f'{m} {means[m]:.2f}' for m in METHODS))
    for a, b, desc in COMPARISONS:
        va, vb = vecs[a], vecs[b]
        t, p = stats.ttest_rel(vb, va)  # B - A
        md = float((vb - va).mean())    # >0 => A lower error (better)
        comparisons[f'{a}_vs_{b}'] = {
            'description': desc,
            'mean_diff_deg_B_minus_A': md,
            'A_better_by_deg': md,
            't_stat': float(t), 'p_value': float(p), 'n_pairs': int(len(va)),
        }
        lines.append(f"%   {desc}: {a} lower by {md:.2f} deg, p={p:.4g}")

    # Robustness: DM vs ModDM with the LL-Wounded divergence removed.
    mask = np.array([not (sk == 'LL' and mo == 'Wounded')
                     for sk in SKELS for mo in MOTIONS])
    for a, b in [('DM', 'ModDM')]:
        va, vb = vecs[a][mask], vecs[b][mask]
        t, p = stats.ttest_rel(vb, va)
        md = float((vb - va).mean())
        comparisons[f'{a}_vs_{b}_excl_moddm_wounded'] = {
            'description': f'{a} vs {b}, excluding LL Wounded divergence',
            'mean_diff_deg_B_minus_A': md, 'A_better_by_deg': md,
            't_stat': float(t), 'p_value': float(p), 'n_pairs': int(len(va)),
            'moddm_mean_excl_deg': float(vb.mean()),
        }
        lines.append(f"%   [excl LL-Wounded] {a} vs {b}: {a} lower by {md:.2f} deg, "
                     f"p={p:.4g}; modDM mean {vb.mean():.2f} deg")
    lines.append('% =====')

    payload['table1_stats'] = {
        'generated_at': time.strftime('%Y-%m-%dT%H:%M:%S'),
        'metric': 'joint_angle_err_deg (Unity, lower=better)',
        'order': [f'{sk}_{mo}' for sk in SKELS for mo in MOTIONS],
        'column_means_deg': means,
        'comparisons': comparisons,
    }

    comment = '\n'.join(lines)
    print(comment)

    if not args.dry_run:
        with open(COMPARISON_JSON, 'w') as f:
            json.dump(payload, f, indent=2)
        print(f"\n% wrote table1_stats into {COMPARISON_JSON.relative_to(PROJECT_ROOT)}")


if __name__ == '__main__':
    main()
