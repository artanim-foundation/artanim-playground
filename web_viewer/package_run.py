"""Package a training run as a checkpoint folder the web viewer plays.

The folder holds the newest ONNX policy of the run, its _metadata.json (with
paths rewritten to the folder), the MJCF, the reference CSV and a model card:
the layout of checkpoints/<name>/. 

    uv run --no-sync python web_viewer/package_run.py logs/<run> artanim_dm_mm_happy
"""

# """
# With --upload, it is pushed to a Hugging
# Face model repo (needs HF_TOKEN with write access) and the viewer link is
# printed.
# 
#     uv run --no-sync python web_viewer/package_run.py logs/<run> artanim_dm_mm_happy --upload
# """

import argparse
import json
import shutil
from pathlib import Path

REPO = 'https://github.com/artanim-foundation/artanim-playground'
#VIEWER = 'https://YOUR_HF_VIEWER.static.hf.space/web_viewer/index.html'


def package(run: Path, out: Path) -> Path:
    ckpt = run / 'checkpoints'
    onnx = sorted(ckpt.glob('*.onnx'))[-1]
    meta_file = next(ckpt.glob('*_metadata.json'))
    meta = json.loads(meta_file.read_text())
    mjcf, ref = Path(meta['mjcf_file']), Path(meta['ref_data'])

    shutil.rmtree(out, ignore_errors=True)
    (out / 'checkpoints').mkdir(parents=True)
    shutil.copy(mjcf, out)
    shutil.copy(ref, out)
    shutil.copy(onnx, out / 'checkpoints')
    meta['mjcf_file'] = f'{out.name}/{mjcf.name}'
    meta['ref_data'] = f'{out.name}/{ref.name}'
    (out / 'checkpoints' / meta_file.name).write_text(json.dumps(meta, indent=2))
    (out / 'README.md').write_text(f"""---
license: cc-by-nc-4.0
tags: [artanim-playground, mujoco, reinforcement-learning, character-animation]
---
# Artanim Playground policy: {run.name}

A physics-based character policy trained with [Artanim Playground]({REPO})
({meta['environment_name']}, reference motion `{ref.name}`).
Play it in the [web viewer]({VIEWER}): add `?model=<this repo>` to the URL.

Trained on Artanim Foundation motion capture: CC BY-NC 4.0.
""")
    return out


# def upload(out: Path) -> str:
#     from huggingface_hub import HfApi

#     api = HfApi()
#     repo_id = f"{api.whoami()['name']}/{out.name.replace('_', '-')}"
#     api.create_repo(repo_id, exist_ok=True)
#     api.upload_folder(repo_id=repo_id, folder_path=out, commit_message='Artanim Playground policy')
#     return repo_id


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('run', type=Path, help='training run directory (logs/<run>)')
    parser.add_argument('out', type=Path, help='checkpoint folder to write')
    #parser.add_argument('--upload', action='store_true', help='push to <your user>/<out> on Hugging Face')
    args = parser.parse_args()

    out = package(args.run, args.out)
    print(*sorted(str(p) for p in out.rglob('*') if p.is_file()), sep='\n')
    #if args.upload:
    #    repo_id = upload(out)
    #    print(f'https://huggingface.co/{repo_id}\n{VIEWER}?model={repo_id}')


if __name__ == '__main__':
    main()
