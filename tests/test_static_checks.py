"""Static checks: no undefined names (ruff F821), no eager TF/ONNX import in utils.py."""
import ast
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PATHS = ["learning", "mujoco_playground/_src/locomotion/artichar",
         "mujoco_playground/_src/agents", "mjcf_tools", "utils.py", "validation"]


def test_no_undefined_names():
  ruff = ["ruff"] if shutil.which("ruff") else ["uvx", "ruff"] if shutil.which("uvx") else None
  if ruff is None:
    pytest.skip("ruff is not available")
  paths = [p for p in PATHS if (ROOT / p).exists()]
  out = subprocess.run([*ruff, "check", "--select", "F821", "--output-format", "concise", *paths],
                       cwd=ROOT, capture_output=True, text=True, check=False)
  assert out.returncode == 0, out.stdout + out.stderr


def test_utils_imports_export_stack_lazily():
  # Training does `from utils import *`; an eager TensorFlow import broke it
  # when TF and the locked protobuf disagreed.
  tree = ast.parse((ROOT / "utils.py").read_text())
  top = {a.name.split(".")[0] for n in tree.body if isinstance(n, ast.Import) for a in n.names}
  top |= {n.module.split(".")[0] for n in tree.body if isinstance(n, ast.ImportFrom) and n.module}
  assert not top & {"tensorflow", "tf2onnx", "onnx", "onnxruntime"}
