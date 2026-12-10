"""fbx2mj_mink.py reproduces the neutral MM fixture (needs the fbx extra)."""
import importlib.util
import pathlib
import subprocess
import sys

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(importlib.util.find_spec("bpy") is None, reason="needs the fbx extra")
ROOT = pathlib.Path(__file__).parents[1]
REF_CSV = ROOT / "tests/fixtures/neutral_mm/20251001_WalkCycleNeutral_MM_mink.csv"


def test_neutral_mm_matches_fixture(tmp_path):
  subprocess.run([sys.executable, "mjcf_tools/fbx2mj_mink.py",
                  "--fbx-tpose", "animations/Runtime/MM/20251029_T-Pose_MM.fbx",
                  "--fbx-animation", "animations/Runtime/MM/20251001_WalkCycleNeutral_MM.fbx",
                  "--output-dir", str(tmp_path)], check=True, cwd=ROOT)
  new_csv = next(tmp_path.glob("*Neutral*_mink.csv"))
  header = open(REF_CSV).readline().strip()
  assert open(new_csv).readline().strip() == header
  cols = header.split(",")
  x, y = cols.index("pos_freejoint_x"), cols.index("pos_freejoint_y")
  first_vel = cols.index("vel_freejoint_x")
  new = np.loadtxt(new_csv, delimiter=",", skiprows=1)
  ref = np.loadtxt(REF_CSV, delimiter=",", skiprows=1)
  assert new.shape == ref.shape
  np.testing.assert_allclose(new[0, [x, y]], 0.0, atol=0.05)
  # The fixture starts root y one walk cycle later; compare y relative to frame 0.
  new[:, y] -= new[0, y]
  ref[:, y] -= ref[0, y]
  np.testing.assert_allclose(new[:, :first_vel], ref[:, :first_vel], atol=0.02)
  # Finite-difference velocities amplify the small IK drift on distal joints.
  vel_err = np.abs(new[:, first_vel:] - ref[:, first_vel:])
  assert np.median(vel_err) < 0.02 and np.percentile(vel_err, 99) < 0.2
