# Web viewer

Plays Artanim Playground policies live in the browser and in mixed reality (WebXR). MuJoCo runs
the physics in WebAssembly (`@mujoco/mujoco`, the version the policies were
trained with) and onnxruntime-web runs the policy. There is no server and no
build step: the files here are served as they are.

| File | Role |
|---|---|
| `index.html` | Page, control panel, CDN import map (three.js, MuJoCo, onnxruntime-web) |
| `train.html` | Train your own: writes the Hugging Face Jobs command for a clip |
| `app.js` | Scene, loop, panel, loading checkpoints, pushing the character, obstacles |
| `policy.js` | MuJoCo + ONNX controller, a port of `validation/eval_policy.py` |
| `props.js` | Boxes and balls to put on the character's path or throw at it |
| `skin.js` | Character mesh driven by the physics bodies, or the bodies themselves |
| `xr.js` | WebXR (immersive-ar, passthrough): a hand touching the character pauses it; pinch throws a ball |
| `sfx.js` | Synthesized impact sounds |
| `policies.json` | Policies offered in the panel, written by `build_manifest.py` |
| `assets/` | `MM.glb`, `LL.glb` (CC BY-NC 4.0), made by `tools/prepare_glb.mjs` |

## Run locally

Serve the repository root, so the viewer can read `checkpoints/`:

```bash
python -m http.server 8000
# open http://localhost:8000/web_viewer/
```

In a headset, **Enter XR** puts the character in your room. Left trigger:
next motion; right trigger: throw a box or ball; squeeze: other character (left) or
other method (right). WebXR needs HTTPS outside localhost. To try it on a headset on your network,
serve over HTTPS or forward the port (`adb reverse tcp:8000 tcp:8000` on a Quest).

## Play your own policy

The viewer plays imitation policies (DeepMimic, AMP, ADD) on any skeleton. It
draws the Artanim character for the MM and LL skeletons, the physics bodies
otherwise. A checkpoint is four files, as in `checkpoints/<name>/`:

```
<name>/
  <clip>.xml                     MJCF the policy was trained on
  <clip>.csv                     reference motion
  checkpoints/<run>.onnx
  checkpoints/<env>_metadata.json
```

- Open the folder with **Open a checkpoint**, or drop it on the page.
- Or upload it to a public Hugging Face model repo and open
  `web_viewer/index.html?model=<user>/<repo>`.
- Or add it to `checkpoints/` and run `python web_viewer/build_manifest.py`
  (names `dm_*` and `add_*` appear in the panel).

To train one on a Hugging Face GPU billed to your own account, see
[`docs/artichar/train_on_hugging_face.md`](../docs/artichar/train_on_hugging_face.md):
`learning/train_artichar_hf_job.sh` trains, evaluates, and pushes the folder to
your Hub (`package_run.py`). `notebooks/train_artichar_colab.ipynb` does the
same on Colab.

Other URL parameters: `?policy=<id>` opens a policy of `policies.json`,
`?view=bodies` starts on the physics bodies.

## Check against the CPU replay

`tests/parity.mjs` runs every policy of `policies.json` for 10 s with
`policy.js` in Node, and compares each step with the archived CPU replay of
`validation/eval_policy.py` (`checkpoints/*/checkpoints/eval_cpu_metrics.json`).

```bash
cd web_viewer && npm install && npm test
```

On 2026-10-22 (Linux), all 32 policies survived. The largest joint position
gap to the CPU replay over the 10 s was 8.4e-4 (`dm_ll_relaxed`), under the
1e-3 limit.

## Deploy to a Hugging Face Space

`deploy_space.py` publishes a static Space with the viewer and the files of
each policy in `policies.json`. It needs a Hugging Face token with write
access (`hf auth login`).

```bash
uv run --no-project --with huggingface_hub web_viewer/deploy_space.py --dry-run
uv run --no-project --with huggingface_hub web_viewer/deploy_space.py --private
```

Inside the Space page, the viewer runs in an iframe that may not allow WebXR.
The panel then offers a link to the full page, where XR works.

## Licences

Code: Apache-2.0. Character meshes, motion capture and policies: CC BY-NC 4.0,
Artanim Foundation (`assets/LICENSE.md`, `../checkpoints/LICENSE.md`).
