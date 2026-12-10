"""Publish the web viewer to a static Hugging Face Space.

The Space gets the viewer files and, for each policy of policies.json, its
ONNX, _metadata.json, MJCF and CSV, at the same paths as in this repository.
Files on the Space that are no longer in that list are deleted. The upload goes
through the Hub API, which stores the binary files with Xet.

    uv run --no-project --with huggingface_hub web_viewer/deploy_space.py --dry-run
    uv run --no-project --with huggingface_hub web_viewer/deploy_space.py --private
"""

import argparse
import json
import subprocess
from pathlib import Path

from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi

ROOT = Path(__file__).resolve().parent.parent
VIEWER_FILES = ['index.html', 'train.html', 'app.js', 'policy.js', 'props.js', 'sfx.js', 'llms.txt', 'skin.js', 'xr.js', 'policies.json',
                'assets/MM.glb', 'assets/LL.glb', 'assets/LICENSE.md']

# The notebook shared from Google Drive ("Anyone with the link"), opened in Colab.
COLAB = ''

SPACE_CARD = """---
title: Artanim Playground
emoji: 🕺
colorFrom: yellow
colorTo: gray
sdk: static
app_file: index.html
license: cc-by-nc-4.0
short_description: Physics-based characters live in the browser and in XR
pinned: false
---

# Artanim Playground web viewer

Physics-based characters trained with DeepMimic and ADD in
[Artanim Playground](https://github.com/artanim-foundation/artanim-playground),
simulated live in the browser: MuJoCo (WebAssembly) runs the physics and the
ONNX policy drives the character, 125 Hz physics and 31 Hz control. Push the
character with a click, throw boxes and balls at it, or bring it into your room
in mixed reality: touch it to pause it, pinch to throw a ball.

The same method, trained in MuJoCo Playground and run live with MuJoCo and
ONNX, powers [ARTICHAR](https://artanim.ch/artichar), Artanim's interactive
physics-based character in WebXR.

Play your own policy: open a checkpoint folder in the viewer, or add
`?model=<user>/<repo>` to the viewer URL for a public Hugging Face model repo.
[Train your own](https://{HOST}/web_viewer/train.html) with Hugging Face Jobs, on your own
account: the page writes the command for the clip you pick.

Source and documentation: `web_viewer/` in the repository. Code: Apache-2.0.
Characters, motion capture and policies: CC BY-NC 4.0, Artanim Foundation.
"""


# A static Space serves the folder of app_file as the site root. The root page
# sends visitors to the viewer, so web_viewer/ and checkpoints/ are both served.
ROOT_PAGE = b'<!doctype html><meta charset="utf-8"><title>Artanim Playground</title>' \
    b'<link rel="alternate" type="text/plain" href="llms.txt" title="llms.txt">' \
    b'<script>location.replace("web_viewer/index.html" + location.search)</script>' \
    b'<a href="web_viewer/index.html">Artanim Playground web viewer</a>'


def deployed_files():
    files = {f'web_viewer/{f}' for f in VIEWER_FILES}
    # train.html points at the training script and the Colab notebook.
    files.update(['checkpoints/LICENSE.md', 'learning/train_artichar_hf_job.sh', 'notebooks/train_artichar_colab.ipynb'])
    for p in json.loads((ROOT / 'web_viewer/policies.json').read_text())['policies']:
        meta = json.loads((ROOT / p['metadata']).read_text())
        files.update([p['onnx'], p['metadata'], meta['mjcf_file'], meta['ref_data']])
    return sorted(files)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--space', default='a1rb4Ck/artanim-playground')
    parser.add_argument('--colab', default=COLAB, help='Colab link of the notebook shared from Google Drive')
    parser.add_argument('--private', action='store_true', help='create the Space private (first deploy only)')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()

    files = deployed_files()
    size = sum((ROOT / f).stat().st_size for f in files)
    print(f'{len(files)} files, {size / 1e6:.0f} MB -> {args.space}')
    if args.dry_run:
        print('\n'.join(files))
        return

    api = HfApi()
    api.create_repo(args.space, repo_type='space', space_sdk='static', private=args.private, exist_ok=True)
    existing = set(api.list_repo_files(args.space, repo_type='space'))
    keep = set(files) | {'README.md', 'index.html', 'llms.txt', '.gitattributes'}
    rev = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
    host = args.space.replace('/', '-').replace('_', '-').replace('.', '-').lower() + '.static.hf.space'
    ops = [CommitOperationAdd('README.md', SPACE_CARD.replace('{HOST}', host).encode()), CommitOperationAdd('index.html', ROOT_PAGE)]
    ops += [CommitOperationAdd(f, str(ROOT / f)) for f in files if f not in ('web_viewer/train.html', 'web_viewer/llms.txt')]
    # llms.txt for agents, at the site root and next to the viewer, with this Space's URLs.
    llms = (ROOT / 'web_viewer/llms.txt').read_text().replace('{SITE}', f'https://{host}') \
        .replace('{SCRIPT}', f'https://huggingface.co/spaces/{args.space}/resolve/main/learning/train_artichar_hf_job.sh')
    ops += [CommitOperationAdd(p, llms.encode()) for p in ('llms.txt', 'web_viewer/llms.txt')]
    train = (ROOT / 'web_viewer/train.html').read_text().replace("SPACE = 'a1rb4Ck/artanim-playground'", f"SPACE = '{args.space}'") \
        .replace("COLAB = ''", f"COLAB = '{args.colab}'")
    ops.append(CommitOperationAdd('web_viewer/train.html', train.encode()))
    ops += [CommitOperationDelete(f) for f in sorted(existing - keep)]
    api.create_commit(args.space, repo_type='space', operations=ops, commit_message=f'Deploy web viewer ({rev or "local"})')
    print(f'https://huggingface.co/spaces/{args.space}')


if __name__ == '__main__':
    main()
