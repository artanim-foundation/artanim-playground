"""mujoco and mujoco-mjx must be a working pair: fix with `uv lock --upgrade-package mujoco --upgrade-package mujoco-mjx`."""
import os
import subprocess
import sys

from tests.conftest import MJCF

# Runs on CPU in a subprocess: a busy GPU makes MJX's Cholesky fail for unrelated reasons.
PROBE = f"""
import mujoco
from mujoco import mjx
m = mujoco.MjModel.from_xml_path({MJCF!r})
d = mjx.step(mjx.put_model(m), mjx.make_data(mjx.put_model(m)))
assert d.qpos.shape == (m.nq,)
print("MJX_OK")
"""


def test_mjx_steps_a_project_model():
  env = {**os.environ, "JAX_PLATFORMS": "cpu", "CUDA_VISIBLE_DEVICES": ""}
  out = subprocess.run([sys.executable, "-c", PROBE], capture_output=True, text=True,
                       env=env, timeout=600, check=False)
  assert "MJX_OK" in out.stdout, out.stderr[-2000:]
