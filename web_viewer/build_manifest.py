"""Write web_viewer/policies.json, the list of checkpoints the viewer offers.

A static host cannot list directories, so the viewer reads this list. It only
holds paths and labels; everything else comes from each checkpoint's
_metadata.json. Run it after adding a checkpoint:

    python web_viewer/build_manifest.py
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
METHODS = {'dm': 'DeepMimic', 'add': 'ADD'}
# Display order of the viewer buttons follows the list order.
SKELETONS = ['MM', 'LL']
MOTIONS = ['Neutral', 'Angry', 'Happy', 'Relaxed', 'Wounded', 'Drag', 'Sad', 'Fashion']


def main():
    policies = []
    for run in sorted((ROOT / 'checkpoints').iterdir()):
        method, _, rest = run.name.partition('_')
        if method not in METHODS or not run.is_dir():
            continue
        skeleton, _, motion = rest.partition('_')
        ckpt = run / 'checkpoints'
        policies.append({
            'id': run.name,
            'method': METHODS[method],
            'skeleton': skeleton.upper(),
            'motion': motion.capitalize(),
            'onnx': str(next(ckpt.glob('*.onnx')).relative_to(ROOT)),
            'metadata': str(next(ckpt.glob('*_metadata.json')).relative_to(ROOT)),
        })

    def rank(xs, x):
        return xs.index(x) if x in xs else len(xs)

    policies.sort(key=lambda p: (rank(list(METHODS.values()), p['method']), rank(SKELETONS, p['skeleton']),
                                 rank(MOTIONS, p['motion']), p['id']))
    out = ROOT / 'web_viewer' / 'policies.json'
    out.write_text(json.dumps({'policies': policies}, indent=1) + '\n')
    print(f'{out.relative_to(ROOT)}: {len(policies)} policies')


if __name__ == '__main__':
    main()
