#!/usr/bin/env python3
"""Copy of an MJCF with stronger (or weaker) actuators on selected joints, and optional friction.

Per actuator whose joint name contains a GROUP pattern, with factor k:
    kp x k, kv x sqrt(k) (same damping ratio, i.e. equally "reactive"), force limits x k
Works on fbx2mj MJCF (<position kp kv forcerange>, joint actuatorfrcrange) and on the MuJoCo
Unity plugin export (<general gainprm biasprm forcerange>). The first matching group wins,
so list specific patterns first (e.g. "Foot_" before "Leg_").

Usage:
  uv run mjcf_tools/scale_actuators.py IN.xml OUT.xml --scale Foot_=3 UpLeg_=2 Leg_=2 [--friction 1.2]
"""

import argparse
import math

from lxml import etree


def fmt(values):
    return ' '.join(f'{v:g}' for v in values)


def floats(text):
    return [float(v) for v in text.split()]


def scale_actuators(src, dst, groups, friction=None):
    """Write the scaled copy; returns {pattern: number of actuators scaled}."""
    tree = etree.parse(src)
    root = tree.getroot()
    counts = {p: 0 for p, _ in groups}
    joints = {j.get('name'): j for j in root.iter('joint')}
    for act in root.iter('position', 'general'):
        joint = act.get('joint', '')
        if not joint:  # a <default> class actuator
            continue
        match = next(((p, k) for p, k in groups if p in joint), None)
        if match is None:
            continue
        pattern, k = match
        counts[pattern] += 1
        if act.tag == 'position':
            act.set('kp', f'{float(act.get("kp")) * k:g}')
            if act.get('kv'):
                act.set('kv', f'{float(act.get("kv")) * math.sqrt(k):g}')
        else:
            gain, bias = floats(act.get('gainprm')), floats(act.get('biasprm'))
            gain[0] *= k
            bias[1] *= k
            if len(bias) > 2:
                bias[2] *= math.sqrt(k)
            act.set('gainprm', fmt(gain))
            act.set('biasprm', fmt(bias))
        if act.get('forcerange'):
            act.set('forcerange', fmt(v * k for v in floats(act.get('forcerange'))))
        jel = joints.get(joint)
        if jel is not None and jel.get('actuatorfrcrange'):
            jel.set('actuatorfrcrange', fmt(v * k for v in floats(jel.get('actuatorfrcrange'))))

    # Sliding friction of every geom that can collide (contact class, stairs, floor).
    if friction is not None:
        for geom in root.iter('geom'):
            if geom.get('friction') or geom.get('class') == 'contact' or geom.get('name') == 'floor':
                rest = floats(geom.get('friction'))[1:] if geom.get('friction') else [0.005, 0.0001]
                geom.set('friction', fmt([friction] + rest))
        for d in root.iter('default'):
            for geom in d.findall('geom'):
                if geom.get('friction'):
                    geom.set('friction', fmt([friction] + floats(geom.get('friction'))[1:]))
    tree.write(dst)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('src')
    parser.add_argument('dst')
    parser.add_argument('--scale', nargs='*', default=[], help='PATTERN=FACTOR, e.g. Foot_=3 UpLeg_=2')
    parser.add_argument('--friction', type=float, help='sliding friction of colliding geoms')
    args = parser.parse_args()
    groups = [(s.split('=')[0], float(s.split('=')[1])) for s in args.scale]
    counts = scale_actuators(args.src, args.dst, groups, args.friction)
    print(f'{args.dst}: ' + ', '.join(f'{p} x{k:g} on {counts[p]} actuators' for p, k in groups)
          + (f', friction {args.friction}' if args.friction else ''))


if __name__ == '__main__':
    main()
