"""The Artichar trainers parse their command line."""
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).parents[1]


def test_ppo_trainer_help():
  out = subprocess.run(
      [sys.executable, "learning/train_artichar_ppo.py", "--helpfull"],
      capture_output=True, text=True, cwd=ROOT,
  )
  # absl exits with 1 after printing --helpfull.
  assert out.returncode in (0, 1), out.stderr[-2000:]
  for flag in ("mjcf_file", "bidir_phase", "cmd_smoothing"):
    assert flag in out.stdout


def test_amp_trainer_help():
  out = subprocess.run(
      [sys.executable, "learning/train_artichar_amp.py", "--help"],
      capture_output=True, text=True, cwd=ROOT,
  )
  assert out.returncode == 0, out.stderr[-2000:]
  assert "walkcycle_neutral_mm_mink" in out.stdout
