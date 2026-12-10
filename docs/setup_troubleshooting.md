# Setup troubleshooting

**Use `uv sync`, not `uv pip install`.** `uv sync` installs the exact versions
pinned in `uv.lock`, which is what every `uv run ...` command in this repo
expects. `uv pip install -e ".[all]"` ignores the lockfile and re-resolves
from scratch, so it pulls newer releases (e.g. TensorFlow 2.21 instead of the
locked 2.19.1). Running `uv run` afterwards then re-syncs part of the tree back
to the lockfile and you end up with a mismatched environment. The classic
symptom is:

```
ImportError: cannot import name 'runtime_version' from 'google.protobuf'
```

which means a protoc-5-generated TensorFlow (≥2.20, needs `protobuf>=6.31`) is
sitting next to the locked `protobuf 3.20.3`. Fix: `uv sync --all-extras`
(add `--reinstall` if the environment is already mixed).

## `ImportError: cannot import name 'runtime_version' from 'google.protobuf'`

A TensorFlow ≥ 2.20 (whose generated `*_pb2.py` need `protobuf>=6.31`) is installed
next to the locked `protobuf 3.20.3`. Caused by installing with `uv pip install`
(re-resolves, ignores `uv.lock`) and then running `uv run` (re-syncs to `uv.lock`).

```bash
uv sync --all-extras --reinstall
```

TensorFlow is imported lazily, only by the ONNX export step, so this error no
longer blocks training from starting. Training runs and checkpoints are written;
only the final ONNX export needs a working TensorFlow.

## `mujoco` complains about wheels / a locked `.dev` version cannot be found**

This should no longer happen. `mujoco`, `mujoco-mjx` and `warp-lang` now come from
**PyPI releases** (matching upstream mujoco_playground), not from the nightly index
`https://py.mujoco.org` and not from git `rev = "main"`. PyPI releases are immutable,
so a lockfile keeps resolving indefinitely.

If you are on an old checkout that still uses the nightly index, that index
**garbage-collects old `.dev` builds** — once the pinned build is deleted the
lockfile stops resolving. Pull latest rather than trying to re-pin.

**Never hand-edit `uv.lock`.** Each package block carries a `version` *plus* the
wheel URLs and their sha256 hashes. Editing the version string alone leaves the
wheel URLs pointing at the old build, and uv rejects the mismatch — that is the
"complains about wheels" error. Only `uv lock` rewrites all three atomically:

```bash
uv lock --upgrade-package mujoco --upgrade-package mujoco-mjx
uv sync --all-extras
uv run python -m pytest tests/test_mujoco_mjx_compat.py -v   # verify the pairing
```

**Keep `mujoco` and `mujoco-mjx` on the same minor version.** Bumping one alone
gives an environment that resolves fine but breaks at import, e.g.
`AttributeError: ... 'mjtEnableBit' has no attribute 'mjENBL_MULTICCD'`. The
declared constraint is too loose to catch this, which is what
`tests/test_mujoco_mjx_compat.py` is for.

> Note: bumping `mujoco` across minor versions can shift physics behaviour. Re-run
> the validation pipeline before trusting results trained on a new `mujoco`.

## `RuntimeError: Unable to load cuDNN` / `jax.default_backend()` prints `cpu`

A large CUDA wheel (`nvidia-cudnn-cu12`, `nvidia-nccl-cu12`, `nvidia-nvshmem-cu12`)
can end up with its metadata installed but its files missing, so uv considers it
satisfied and does not repair it. Force a reinstall:

```bash
uv sync --all-extras \
  --reinstall-package nvidia-cudnn-cu12 \
  --reinstall-package nvidia-nccl-cu12 \
  --reinstall-package nvidia-nvshmem-cu12
```

Always confirm with `uv run python -c "import jax; print(jax.default_backend())"`
after a sync — it must print `gpu`.

