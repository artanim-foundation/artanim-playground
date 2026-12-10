"""Blender script: FBX → world-space bone CSV (Unity REF schema).

Invoke via:
  blender --background --factory-startup --python validation/extract_fbx_bones.py \
      -- <fbx_path> <out_csv_path> [--fps=31.25]

Output columns match the modular_agents REF CSV schema:
  counter_, time, phase, REF_pos_<Bone>_{x,y,z}, REF_rot_<Bone>_{x,y,z,w}

Bone name mapping (Unity humanoid ← FBX):
  Hips, Spine←Spine, Chest←Spine1, UpperChest←Spine2, Neck, Head,
  {L,R}Shoulder, {L,R}UpperArm←{L,R}Arm, {L,R}LowerArm←{L,R}ForeArm, {L,R}Hand,
  {L,R}UpperLeg←{L,R}UpLeg, {L,R}LowerLeg←{L,R}Leg, {L,R}Foot,
  {L,R}Toes←{L,R}ToeBase

Coordinate conversion (Blender Z-up RH → Unity Y-up LH):
  pos_unity  = (-bx,  bz,  by)
  quat_unity = (-qx,  qz,  qy, -qw)  (same transform on the imaginary axis)
"""
import argparse
import csv
import sys
from pathlib import Path

import bpy


UNITY_TO_FBX = {
    'Hips': 'Hips',
    'Spine': 'Spine',
    'Chest': 'Spine1',
    'UpperChest': 'Spine2',
    'Neck': 'Neck',
    'Head': 'Head',
    'LeftShoulder': 'LeftShoulder',
    'RightShoulder': 'RightShoulder',
    'LeftUpperArm': 'LeftArm',
    'RightUpperArm': 'RightArm',
    'LeftLowerArm': 'LeftForeArm',
    'RightLowerArm': 'RightForeArm',
    'LeftHand': 'LeftHand',
    'RightHand': 'RightHand',
    'LeftUpperLeg': 'LeftUpLeg',
    'RightUpperLeg': 'RightUpLeg',
    'LeftLowerLeg': 'LeftLeg',
    'RightLowerLeg': 'RightLeg',
    'LeftFoot': 'LeftFoot',
    'RightFoot': 'RightFoot',
    'LeftToes': 'LeftToeBase',
    'RightToes': 'RightToeBase',
}

UNITY_BONE_ORDER = [
    'Hips',
    'LeftUpperLeg', 'LeftLowerLeg', 'LeftFoot', 'LeftToes',
    'RightUpperLeg', 'RightLowerLeg', 'RightFoot', 'RightToes',
    'Spine', 'Chest', 'UpperChest',
    'LeftShoulder', 'LeftUpperArm', 'LeftLowerArm', 'LeftHand',
    'RightShoulder', 'RightUpperArm', 'RightLowerArm', 'RightHand',
    'Neck', 'Head',
]


def blender_to_unity_pos(v):
    # Blender Z-up RH → Unity Y-up LH
    return (-v.x, v.z, v.y)


def blender_to_unity_quat(q):
    # Same convention as position; negate w to preserve SO(3) (double-cover
    # redundancy makes this cosmetic — but keeps ρ consistent).
    return (-q.x, q.z, q.y, -q.w)


def find_armature():
    arms = [o for o in bpy.data.objects if o.type == 'ARMATURE']
    if not arms:
        raise RuntimeError('No armature in scene')
    return arms[0]


def bone_matrix_world(arm_obj, pose_bone):
    """Head position + rotation of pose bone in world space."""
    return arm_obj.matrix_world @ pose_bone.matrix


def extract(fbx_path: Path, out_csv: Path, target_fps: float):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=str(fbx_path))
    arm = find_armature()
    scn = bpy.context.scene

    # Prefix depends on armature name: "MM", "LL", etc.
    prefix = arm.name

    # Resolve pose bones for each Unity target name.
    pose = arm.pose.bones
    resolved = {}
    for unity_name, fbx_name in UNITY_TO_FBX.items():
        candidates = [f'{prefix}:{fbx_name}', fbx_name]
        for c in candidates:
            if c in pose:
                resolved[unity_name] = pose[c]
                break
        else:
            print(f'WARN missing bone for {unity_name} (tried {candidates})')

    src_fps = scn.render.fps / max(scn.render.fps_base, 1e-9)
    step = src_fps / target_fps
    # Prefer action frame range (FBX keyframes are often offset from scene 1..N).
    f0, f1 = scn.frame_start, scn.frame_end
    if arm.animation_data and arm.animation_data.action:
        fr = arm.animation_data.action.frame_range
        f0, f1 = float(fr[0]), float(fr[1])
    print(f'sampling frames [{f0}, {f1}] src_fps={src_fps} target_fps={target_fps}')
    # Sample floating-point frame indices; apply sub-frame via frame_set.
    frames = []
    i = 0
    while True:
        t = f0 + i * step
        if t > f1:
            break
        fi = int(t)
        sub = t - fi
        frames.append((fi, sub))
        i += 1

    header = ['counter_', 'time', 'phase']
    for bone in UNITY_BONE_ORDER:
        header += [f'REF_pos_{bone}_{a}' for a in 'xyz']
        header += [f'REF_rot_{bone}_{a}' for a in 'xyzw']

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    dt = 1.0 / target_fps
    with open(out_csv, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(header)
        n = len(frames)
        for k, (frame, sub) in enumerate(frames):
            scn.frame_set(frame, subframe=sub)
            bpy.context.view_layer.update()
            row = [k, k * dt, k / max(n - 1, 1)]
            for bone in UNITY_BONE_ORDER:
                pb = resolved.get(bone)
                if pb is None:
                    row += [0.0] * 7
                    continue
                mat = bone_matrix_world(arm, pb)
                pos = mat.to_translation()
                quat = mat.to_quaternion()
                up = blender_to_unity_pos(pos)
                uq = blender_to_unity_quat(quat)
                row += [up[0], up[1], up[2], uq[0], uq[1], uq[2], uq[3]]
            w.writerow(row)
    print(f'wrote {out_csv} ({len(frames)} frames @ {target_fps}fps)')


def main():
    argv = sys.argv
    if '--' in argv:
        argv = argv[argv.index('--') + 1:]
    else:
        argv = []
    ap = argparse.ArgumentParser()
    ap.add_argument('fbx', type=Path)
    ap.add_argument('out_csv', type=Path)
    ap.add_argument('--fps', type=float, default=31.25)
    args = ap.parse_args(argv)
    extract(args.fbx, args.out_csv, args.fps)


if __name__ == '__main__':
    main()
