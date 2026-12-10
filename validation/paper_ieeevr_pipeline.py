#!/usr/bin/env python3
"""IEEEVR paper metric pipeline — one command rebuilds table1 + table2 + Fig 5.

The IEEEVR submission's joint-angle results (`table1:fid_scores`) read a single
source of truth:

    validation/web_results/comparison_metrics.json

The afi results (`table2:afi_scores` + Figure `fig4:fid_losses`) read a second
source — the world-space CSVs in validation/deepmimic/results/ — via
generate_paper_figures.py::_load_all_corr() (see step [3] below).

This orchestrator regenerates every derived artifact from those sources, in
order, so the paper's numbers and figures never drift apart:

    [0] (optional) rebuild the base JSON: DM/ADD web + Unity cells
        compute_web_vs_unity.py           (needs the WebXR bundle + Unity CSVs)
    [1] extend the JSON with the Unity-only columns (AMP + modular DReCon/DM)
        extend_table1_metrics.py          (32 -> 80 cells)
    [2] compute the paired-test stats block used in the prose
        compute_table1_stats.py           (writes results -> table1_stats)
    [3] regenerate the three embedded/linked figures
        generate_paper_figures.py --fig3-jang --fig3-phi --fig5-afi
        - fig3_anim_fidelity.pdf     : Table 1 per-method joint-angle violin
        - fig3_anim_fidelity_afi.pdf : Table 2 per-method afi violin
        - fig5_afi_stages_violin.pdf : Figure 5 vertical per-stage afi violins
        (afi ∈[0,1], higher=better — the paper's animation-fidelity metric.
        Physics stages only: modular baselines = Unity; playground = MJX ->
        MuJoCo C -> Unity. The joint-angle sibling figure is regenerated
        standalone with --fig5-jang; it is no longer the linked Figure 5.
        NB: the afi figures/Table 2 do NOT read comparison_metrics.json — afi
        is computed by generate_paper_figures.py::_load_all_corr() from the
        world-space CSVs in validation/deepmimic/results/, which hold only
        joint-angle + EE error. Only Table 1's numbers come from the JSON.)
    [4] emit the LaTeX body for table1 straight from the JSON, so the hand-kept
        table in the .tex can be diffed / refreshed (bold row-min, web parens
        for DM & ADD, dagger on the modular-DM LL-Wounded divergence, average).

Step 0 is opt-in (`--rebuild-base`) because it depends on browser-side inputs
that are not always present; steps 1-4 operate purely on the existing JSON.

Usage:
    uv run validation/paper_ieeevr_pipeline.py                 # steps 1-4
    uv run validation/paper_ieeevr_pipeline.py --rebuild-base  # steps 0-4
    uv run validation/paper_ieeevr_pipeline.py --dry-run       # print, no writes
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

from validation.experiments_config import MOTIONS  # noqa: E402

VALIDATION = PROJECT_ROOT / 'validation'
COMPARISON_JSON = VALIDATION / 'web_results' / 'comparison_metrics.json'
PAPER_FIGURES = PROJECT_ROOT / 'papers' / 'preprint' / 'figures'
TABLE_BODY_TEX = PAPER_FIGURES / 'table1_fid_scores_body.tex'
# Paper Figure 5 (fig4:fid_losses) is the vertical afi stage-loss violin. The
# joint-angle version (fig5_joint_angle_violin.pdf) is kept on disk as a sibling
# but is no longer the linked figure; regenerate it standalone with
# ``generate_paper_figures.py --fig5-jang`` if needed.
FIG5_PDF = PAPER_FIGURES / 'fig5_afi_stages_violin.pdf'
# Table 1 embedded per-method joint-angle violin (its per-panel means equal the
# Table 1 column averages).
FIG3_PDF = PAPER_FIGURES / 'fig3_anim_fidelity.pdf'
# Table 2 embedded per-method afi violin (afi twin of FIG3_PDF; its per-panel
# means equal the Table 2 column averages).
FIG3_AFI_PDF = PAPER_FIGURES / 'fig3_anim_fidelity_afi.pdf'

# Table column order: key prefix + whether the column also prints its WebXR
# (MuJoCo-WASM browser) value in parentheses. All False since the paper dropped
# the WebXR comparison; flip 'dm'/'add' back to True to restore the parentheses
# (those are the only two controllers that run in the browser demo).
COLUMNS = [
    ('drecon', False),  # modular-agents DReCon
    ('moddm', False),   # modular-agents DM
    ('dm', False),      # playground DM
    ('amp', False),     # playground AMP
    ('add', False),     # playground ADD
]
SKELS = ['LL', 'MM']


def run_step(title: str, argv: list[str]) -> None:
    print(f"\n{'='*72}\n[pipeline] {title}\n  $ {' '.join(argv)}\n{'='*72}",
          flush=True)
    r = subprocess.run(argv, cwd=str(PROJECT_ROOT))
    if r.returncode != 0:
        sys.exit(f"[pipeline] step failed ({title}) — aborting.")


def _cell(results: dict, prefix: str, sk: str, mo: str) -> dict:
    return results[f'{prefix}_{sk.lower()}_{mo.lower()}']


def _fmt(results: dict, prefix: str, has_web: bool, sk: str, mo: str,
         is_min: bool) -> str:
    """One table cell: '\\textbf{6.1} (8.0)' style, dagger on modDM LL-Wounded."""
    c = _cell(results, prefix, sk, mo)
    u = c['unity']['joint_angle_err_deg']
    txt = f"\\textbf{{{u:.1f}}}" if is_min else f"{u:.1f}"
    if prefix == 'moddm' and sk == 'LL' and mo == 'Wounded':
        txt += "$^{\\dagger}$"
    if has_web and c.get('web'):
        txt += f" ({c['web']['joint_angle_err_deg']:.1f})"
    return txt


def emit_table_body(results: dict) -> str:
    """Reproduce the exact table1 tabular body from the JSON (authoritative)."""
    lines = []
    for sk in SKELS:
        for i, mo in enumerate(MOTIONS):
            unity = [_cell(results, p, sk, mo)['unity']['joint_angle_err_deg']
                     for p, _ in COLUMNS]
            mn = min(unity)
            cells = [_fmt(results, p, w, sk, mo, u == mn)
                     for (p, w), u in zip(COLUMNS, unity)]
            head = f" {sk} & {mo}" if i == 0 else f" & {mo}"
            lines.append(f"{head:16s} & " + " & ".join(cells) + "  \\\\")
        lines.append("\\midrule")
    # Average (all 16) row — bold the min column, no web parens.
    means = []
    for p, _ in COLUMNS:
        vals = [_cell(results, p, sk, mo)['unity']['joint_angle_err_deg']
                for sk in SKELS for mo in MOTIONS]
        means.append(sum(vals) / len(vals))
    mn = min(means)
    avg_cells = [f"\\textbf{{{m:.1f}}}" if m == mn else f"{m:.1f}" for m in means]
    lines.append("\\multicolumn{2}{l}{\\textbf{Average (all)}} & "
                 + " & ".join(avg_cells) + " \\\\")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=(__doc__ or '').splitlines()[0])
    ap.add_argument('--rebuild-base', action='store_true',
                    help='Also run step 0 (compute_web_vs_unity) — needs the '
                         'WebXR bundle + Unity CSVs.')
    ap.add_argument('--dry-run', action='store_true',
                    help='Pass --dry-run to steps 1-2 (no JSON writes); still '
                         'regenerates the figure and prints the table body.')
    ap.add_argument('--show-web', action='store_true',
                    help='Deprecated no-op (the old per-method Figure 5 had a '
                         'WebXR overlay; the per-stage version does not).')
    ap.add_argument('--max-duration', type=float, default=3.0)
    args = ap.parse_args()

    py = [sys.executable]
    dry = ['--dry-run'] if args.dry_run else []

    if args.rebuild_base:
        run_step('0/4  rebuild base JSON (DM/ADD web + Unity)',
                 py + [str(VALIDATION / 'compute_web_vs_unity.py'),
                       '--max-duration', str(args.max_duration)])

    run_step('1/4  extend JSON with AMP + modular cells',
             py + [str(VALIDATION / 'extend_table1_metrics.py'), *dry])
    run_step('2/4  compute paired-test stats block',
             py + [str(VALIDATION / 'compute_table1_stats.py'), *dry])
    if args.show_web:
        print('[pipeline] note: --show-web has no effect on the per-stage '
              'Figure 5 (WebXR overlay was only in the old per-method version).')
    fig_argv = py + [str(VALIDATION / 'generate_paper_figures.py'),
                     '--fig3-jang', str(FIG3_PDF),
                     '--fig3-phi', str(FIG3_AFI_PDF),
                     '--fig5-afi', str(FIG5_PDF)]
    run_step('3/4  regenerate paper figures (Table 1 jang violin + Table 2 afi '
             'violin + Figure 5)', fig_argv)

    print(f"\n{'='*72}\n[pipeline] 4/4  emit table1 body from JSON\n{'='*72}",
          flush=True)
    with open(COMPARISON_JSON) as f:
        payload = json.load(f)
    body = emit_table_body(payload['results'])
    print(body)
    if not args.dry_run:
        TABLE_BODY_TEX.parent.mkdir(parents=True, exist_ok=True)
        header = ("% AUTO-GENERATED by validation/paper_ieeevr_pipeline.py from\n"
                  "% validation/web_results/comparison_metrics.json — do not hand-edit.\n"
                  "% Diff against the inline table1 body in the .tex to verify.\n")
        TABLE_BODY_TEX.write_text(header + body + "\n")
        print(f"\n[pipeline] wrote {TABLE_BODY_TEX.relative_to(PROJECT_ROOT)}")

    st = payload.get('table1_stats', {}).get('column_means_deg', {})
    print(f"\n[pipeline] done. Column means (deg): "
          + ", ".join(f"{k} {v:.2f}" for k, v in st.items()))
    print("[pipeline] source of truth: "
          + str(COMPARISON_JSON.relative_to(PROJECT_ROOT)))


if __name__ == '__main__':
    main()
