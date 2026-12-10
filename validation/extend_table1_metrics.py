#!/usr/bin/env python3
"""Extend comparison_metrics.json with the remaining table1 cells.

comparison_metrics.json (produced by compute_web_vs_unity.py) already holds
web + Unity metrics for the two playground methods that also run in the WebXR
WASM demo: DM and ADD. The IEEEVR paper's first table (`table1:fid_scores`)
compares five columns:

    modular-agents DReCon | modular-agents DM | playground DM | AMP | ADD

Only DM and ADD have a web rollout. This script adds the Unity-only cells so the
JSON is the single source for every column:

  * playground AMP  (amp_{skel}_{motion})   — reuses find_csv_pair + compute_pair
    on the `_UNITY.csv`/`_REF.csv` rollouts under validation/deepmimic/results/.
  * modular DReCon  (drecon_{skel}_{motion})
  * modular DM      (moddm_{skel}_{motion})
    — both read the modular exports' PHY/REF CSVs, rename the `PHY_`/`REF_`
    column prefixes to the Artichar `_` prefix, then reuse the exact same
    metric formula via compute_pair_frames.

Every added cell has `web: null` (no WebXR rollout) and the same `unity` block
schema as the existing DM/ADD cells: ee_dist_err_mm + joint_angle_err_deg.

Usage:
    uv run validation/extend_table1_metrics.py            # write back in place
    uv run validation/extend_table1_metrics.py --dry-run  # print, don't write
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

from validation.compute_unity_add_from_csv import (  # noqa: E402
    RESULTS_DIR, compute_pair, compute_pair_frames, find_csv_pair,
)
from validation.experiments_config import EXPERIMENTS, MOTIONS  # noqa: E402

COMPARISON_JSON = PROJECT_ROOT / 'validation' / 'web_results' / 'comparison_metrics.json'
SKELS = ['MM', 'LL']
MAX_DURATION = 3.0

MODULAR = {
    'drecon': ('DReCon', RESULTS_DIR / 'modular_agents_DReCon'),
    'moddm': ('DM', RESULTS_DIR / 'modular_agents_DM'),
}


def _rename_prefix(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """Rename `PHY_`/`REF_` column prefixes to the Artichar `_` prefix so the
    frame is compatible with compute_pair_frames."""
    return df.rename(columns={
        c: '_' + c[len(prefix):] if c.startswith(prefix) else c
        for c in df.columns
    })


def _has_pose_cols(csv: Path, prefix: str) -> bool:
    """True if the CSV header carries a `{prefix}pos_Hips_x` column — filters
    out the truncated 3-column export (Angry LL DReCon PHY) whose clean name
    shadows the real data (which lives in the `DRe_Con` typo file)."""
    header = pd.read_csv(csv, nrows=0).columns
    return f'{prefix}pos_Hips_x' in header


def _find_modular(mdir: Path, method: str, skel: str, motion: str,
                  kind: str) -> Path | None:
    """Glob a modular PHY/REF CSV.

    Each modular dir holds exactly one method, so the method name is dropped
    from the glob — that tolerates every method-name typo in the corpus
    (`DRe_Con`, `MM__DReCon`). Candidates are validated to actually contain
    pose columns so the corrupt 3-column PHY is skipped in favour of the
    valid (typo-named) sibling. Newest-by-name wins on the rare duplicate.
    """
    prefix = f'{kind}_'  # 'PHY_' / 'REF_'
    pat = f'*WalkCycle{motion}_{skel}*_{kind}.csv'
    hits = sorted(f for f in mdir.glob(pat) if _has_pose_cols(f, prefix))
    return hits[-1] if hits else None


def add_amp_cells(results: dict) -> list[str]:
    added = []
    for skel in SKELS:
        exps = dict(zip(MOTIONS, EXPERIMENTS[f'AMP-{skel}']))
        for motion in MOTIONS:
            key = f'amp_{skel.lower()}_{motion.lower()}'
            exp_id = exps[motion]
            unity_csv, ref_csv = find_csv_pair(exp_id)
            if not unity_csv or not ref_csv:
                print(f"  {key:22s}  SKIP (no CSV pair in {exp_id})")
                continue
            m = compute_pair(unity_csv, ref_csv, MAX_DURATION)
            results[key] = {
                'web': None,
                'unity': {
                    **m,
                    'unity_csv': str(unity_csv.relative_to(PROJECT_ROOT)),
                    'ref_csv': str(ref_csv.relative_to(PROJECT_ROOT)),
                },
                'meta': {
                    'experiment_id': exp_id, 'method': 'AMP',
                    'skel': skel, 'motion': motion,
                    'web_available': False,
                },
            }
            added.append(key)
            print(f"  {key:22s}  ANG {m['joint_angle_err_deg']:6.2f}°   "
                  f"EE {m['ee_dist_err_mm']:6.2f}mm  ({m['num_frames']} fr)")
    return added


def add_modular_cells(results: dict) -> list[str]:
    added = []
    for prefix_key, (method, mdir) in MODULAR.items():
        for skel in SKELS:
            for motion in MOTIONS:
                key = f'{prefix_key}_{skel.lower()}_{motion.lower()}'
                phy = _find_modular(mdir, method, skel, motion, 'PHY')
                ref = _find_modular(mdir, method, skel, motion, 'REF')
                if not phy or not ref:
                    miss = 'PHY' if not phy else 'REF'
                    print(f"  {key:22s}  SKIP (missing {miss})")
                    continue
                res_df = _rename_prefix(pd.read_csv(phy), 'PHY_')
                ref_df = _rename_prefix(pd.read_csv(ref), 'REF_')
                m = compute_pair_frames(res_df, ref_df, MAX_DURATION)
                results[key] = {
                    'web': None,
                    'unity': {
                        **m,
                        'unity_csv': str(phy.relative_to(PROJECT_ROOT)),
                        'ref_csv': str(ref.relative_to(PROJECT_ROOT)),
                    },
                    'meta': {
                        'method': f'ModAgents {method}',
                        'skel': skel, 'motion': motion,
                        'web_available': False,
                    },
                }
                added.append(key)
                print(f"  {key:22s}  ANG {m['joint_angle_err_deg']:6.2f}°   "
                      f"EE {m['ee_dist_err_mm']:6.2f}mm  ({m['num_frames']} fr)")
    return added


def main():
    ap = argparse.ArgumentParser(description=(__doc__ or '').splitlines()[0])
    ap.add_argument('--dry-run', action='store_true',
                    help='Compute and print but do not write the JSON back.')
    args = ap.parse_args()

    with open(COMPARISON_JSON) as f:
        payload = json.load(f)
    results = payload['results']
    before = len(results)

    print("# playground AMP (Unity-only)")
    amp = add_amp_cells(results)
    print("\n# modular-agents DReCon + DM (Unity-only)")
    mod = add_modular_cells(results)

    added = amp + mod
    print(f"\nAdded {len(added)} cells ({before} -> {len(results)}).")

    payload.setdefault('extended', {})
    payload['extended'] = {
        'generated_at': time.strftime('%Y-%m-%dT%H:%M:%S'),
        'added_keys': sorted(added),
        'note': 'AMP + modular (DReCon/DM) Unity-only cells; web=None.',
    }

    if args.dry_run:
        print("\n[dry-run] not writing.")
        return
    with open(COMPARISON_JSON, 'w') as f:
        json.dump(payload, f, indent=2)
    print(f"\nWrote {COMPARISON_JSON.relative_to(PROJECT_ROOT)}")


if __name__ == '__main__':
    main()
