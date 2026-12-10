"""Canonical experiment IDs for validation figure scripts.

Single source of truth for best experiments across 6 categories:
DM-MM, DM-LL, AMP-MM, AMP-LL, ADD-MM, ADD-LL — 8 motions each.

Also includes Modular Agents experiment mappings and shared visual style
constants used across all figure generation scripts.

Imported by:
  - generate_comparison_plots.py
  - generate_cross_correlation_figures.py
  - generate_skeleton_heatmap.py
  - generate_biomechanics_figures.py
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
RESULTS_DIR = PROJECT_ROOT / 'validation' / 'deepmimic' / 'results'

MOTIONS = ['Neutral', 'Angry', 'Drag', 'Fashion', 'Happy', 'Relaxed', 'Sad', 'Wounded']
STYLE_NAMES = [f'WalkCycle{m}' for m in MOTIONS]

# ── Best experiments per category (ordered by MOTIONS) ──────────────────────

EXPERIMENTS = {
    # DM-MM: P6 stiffness-fix sweep (2026-04-20/21) — avg Unity imPos 0.957,
    # +4.8% vs pre-P6 baseline. Orbax intact → native MJX rollouts in
    # checkpoints/reference_metrics.json.
    'DM-MM': [
        'ArticharDeepMimicImitationFlatTerrain-20260420-224229-P6-DM-Neutral-100M',
        'ArticharDeepMimicImitationFlatTerrain-20260421-100624-P6-DM-Angry-100M-v2',
        'ArticharDeepMimicImitationFlatTerrain-20260421-001511-P6-DM-Drag-100M',
        'ArticharDeepMimicImitationFlatTerrain-20260421-010645-P6-DM-Fashion-100M',
        'ArticharDeepMimicImitationFlatTerrain-20260421-015826-P6-DM-Happy-100M',
        'ArticharDeepMimicImitationFlatTerrain-20260421-023926-P6-DM-Relaxed-100M',
        'ArticharDeepMimicImitationFlatTerrain-20260421-031549-P6-DM-Sad-100M',
        'ArticharDeepMimicImitationFlatTerrain-20260421-035221-P6-DM-Wounded-100M',
    ],
    # DM-LL: P6 stiffness-fix sweep completed 2026-04-28, all 8 motions trained
    # with P6 MJCFs at ctrl_dt=0.032 (apples-to-apples with DM-MM/AMP/ADD P6).
    'DM-LL': [
        'ArticharDeepMimicImitationFlatTerrain-20260428-133513-P6-DM-LL-Neutral-100M',
        'ArticharDeepMimicImitationFlatTerrain-20260428-141059-P6-DM-LL-Angry-100M',
        'ArticharDeepMimicImitationFlatTerrain-20260428-144622-P6-DM-LL-Drag-100M',
        'ArticharDeepMimicImitationFlatTerrain-20260428-152303-P6-DM-LL-Fashion-100M',
        'ArticharDeepMimicImitationFlatTerrain-20260428-155856-P6-DM-LL-Happy-100M',
        'ArticharDeepMimicImitationFlatTerrain-20260428-163343-P6-DM-LL-Relaxed-100M',
        'ArticharDeepMimicImitationFlatTerrain-20260428-170855-P6-DM-LL-Sad-100M',
        'ArticharDeepMimicImitationFlatTerrain-20260428-174612-P6-DM-LL-Wounded-100M',
    ],
    # AMP/ADD × MM/LL — P6 32-run sweep (2026-04-28). Apples-to-apples with DM P6:
    # same P6 stiffness MJCFs (`*_P6_fix_stiffness.xml`) and ctrl_dt=0.032.
    # Per user 2026-04-28: no cherry-picking, P6 numbers across the board.
    'AMP-MM': [
        '20260428-045532-P6-AMP-MM-Neutral',
        '20260428-052635-P6-AMP-MM-Angry',
        '20260428-055633-P6-AMP-MM-Drag',
        '20260428-062820-P6-AMP-MM-Fashion',
        '20260428-070003-P6-AMP-MM-Happy',
        '20260428-073040-P6-AMP-MM-Relaxed',
        '20260428-080227-P6-AMP-MM-Sad',
        '20260428-083505-P6-AMP-MM-Wounded',
    ],
    'AMP-LL': [
        '20260428-074501-P6-AMP-LL-Neutral',
        '20260428-081651-P6-AMP-LL-Angry',
        '20260428-032729-P6-AMP-LL-Drag',
        '20260428-035946-P6-AMP-LL-Fashion',
        '20260428-043101-P6-AMP-LL-Happy',
        '20260428-050116-P6-AMP-LL-Relaxed',
        '20260428-053134-P6-AMP-LL-Sad',
        '20260428-060426-P6-AMP-LL-Wounded',
    ],
    'ADD-MM': [
        '20260428-005516-P6-ADD-MM-Neutral',
        '20260428-011647-P6-ADD-MM-Angry',
        '20260428-014057-P6-ADD-MM-Drag',
        '20260428-021254-P6-ADD-MM-Fashion',
        '20260428-024511-P6-ADD-MM-Happy',
        '20260428-031639-P6-ADD-MM-Relaxed',
        '20260428-034902-P6-ADD-MM-Sad',
        '20260428-042138-P6-ADD-MM-Wounded',
    ],
    'ADD-LL': [
        '20260428-005516-P6-ADD-LL-Neutral',
        '20260428-011621-P6-ADD-LL-Angry',
        '20260428-013718-P6-ADD-LL-Drag',
        '20260428-020531-P6-ADD-LL-Fashion',
        '20260428-023648-P6-ADD-LL-Happy',
        '20260428-030141-P6-ADD-LL-Relaxed',
        '20260428-064010-P6-ADD-LL-Sad',
        '20260428-071247-P6-ADD-LL-Wounded',
    ],
}

# ── Lookup helpers ──────────────────────────────────────────────────────────

def experiments_by_motion() -> dict[str, dict[str, str | None]]:
    """Return {method: {motion: experiment_id_or_None}} for per-motion lookup."""
    return {
        method: dict(zip(MOTIONS, exps))
        for method, exps in EXPERIMENTS.items()
    }

def experiments_by_style() -> dict[str, dict[str, str | None]]:
    """Return {method: {WalkCycleMotion: experiment_id_or_None}} using full style names."""
    return {
        method: dict(zip(STYLE_NAMES, exps))
        for method, exps in EXPERIMENTS.items()
    }

# ── Modular Agents (Unity baseline) ────────────────────────────────────────

MODULAR_AGENTS = {
    'WalkCycleNeutral': {
        'ModAgents DM': (
            'modular_agents_DM',
            '20260319_WalkCycleNeutral_DM_MM_PHY.csv',
            '20260319_WalkCycleNeutral_DM_MM_REF.csv',
        ),
        'ModAgents DReCon': (
            'modular_agents_DReCon',
            '20260319_WalkCycleNeutral_DReCon_MM_PHY.csv',
            '20260319_WalkCycleNeutral_DReCon_MM_REF.csv',
        ),
    },
}

# ── Visual style constants ──────────────────────────────────────────────────

METHOD_COLORS = {
    'DM-MM': '#e74c3c',
    'DM-LL': '#e67e22',
    'AMP-MM': '#3498db',
    'AMP-LL': '#9b59b6',
    'ADD-MM': '#2ecc71',
    'ADD-LL': '#1abc9c',
}

COLORS = {
    'REF': '#999999',
    'DM-MM-CPU': '#e74c3c',   'DM-MM-Unity': '#c0392b',
    'DM-LL-CPU': '#e67e22',   'DM-LL-Unity': '#d35400',
    'AMP-MM-CPU': '#3498db',  'AMP-MM-Unity': '#2980b9',
    'AMP-LL-CPU': '#9b59b6',  'AMP-LL-Unity': '#8e44ad',
    'ADD-MM-CPU': '#2ecc71',  'ADD-MM-Unity': '#27ae60',
    'ADD-LL-CPU': '#1abc9c',  'ADD-LL-Unity': '#16a085',
    'ModAgents DM': '#27ae60', 'ModAgents DReCon': '#16a085',
}

LINESTYLES = {
    'REF': '-',
    'DM-MM-CPU': '-',   'DM-MM-Unity': '--',
    'DM-LL-CPU': '-',   'DM-LL-Unity': '--',
    'AMP-MM-CPU': '-',  'AMP-MM-Unity': '--',
    'AMP-LL-CPU': '-',  'AMP-LL-Unity': '--',
    'ADD-MM-CPU': '-',  'ADD-MM-Unity': '--',
    'ADD-LL-CPU': '-',  'ADD-LL-Unity': '--',
    'ModAgents DM': '-', 'ModAgents DReCon': '--',
}

ALPHAS = {
    'REF': 1.0,
    'DM-MM-CPU': 0.85,  'DM-MM-Unity': 0.7,
    'DM-LL-CPU': 0.85,  'DM-LL-Unity': 0.7,
    'AMP-MM-CPU': 0.85, 'AMP-MM-Unity': 0.7,
    'AMP-LL-CPU': 0.85, 'AMP-LL-Unity': 0.7,
    'ADD-MM-CPU': 0.85, 'ADD-MM-Unity': 0.7,
    'ADD-LL-CPU': 0.85, 'ADD-LL-Unity': 0.7,
    'ModAgents DM': 0.85, 'ModAgents DReCon': 0.7,
}

STAGE_COLORS = {
    'REF': '#999999',
    'MJX': '#e74c3c',
    'CPU': '#3498db',
    'Unity': '#9b59b6',
}

_METHOD_DISPLAY = {
    'DM': 'playground DM',
    'AMP': 'playground AMP',
    'ADD': 'playground ADD',
    'ModAgents DM': 'modular-agents DM',
    'ModAgents DReCon': 'modular-agents DReCon',
}


def display_name(key: str) -> str:
    """Convert internal key like 'DM-MM-CPU' to display label 'playground DM MM CPU'."""
    if key in ('REF',):
        return key
    for internal, display in _METHOD_DISPLAY.items():
        if key.startswith(internal):
            return key.replace(internal, display, 1)
    return key
