"""Paths shared by the tests."""
import os
from pathlib import Path

# utils.py asserts a single visible GPU (Warp); pin one before any jax import.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_EXP = ROOT / "tests/fixtures/sample_experiment"
MJCF = str(ROOT / "tests/fixtures/neutral_mm/20251001_WalkCycleNeutral_MM_mink_P6_fix_stiffness.xml")
REF_CSV = str(ROOT / "tests/fixtures/neutral_mm/20251001_WalkCycleNeutral_MM_mink.csv")
CTRL_DT = 0.024
