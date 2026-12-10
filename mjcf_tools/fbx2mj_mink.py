import os
import re
import platform
import math
import argparse
from datetime import datetime
import glob
import logging
import mediapy as media
import numpy as np
import pandas as pd
import time
import tqdm
from lxml import etree

if platform.system() == 'Linux':
    os.environ['MUJOCO_GL'] = 'egl'


import bpy
import mathutils
import mink
import mujoco
import mujoco.viewer

# Foot and toe contact boxes of --toe-joint rigs, along the bone (fractions of the bone length):
# foot box from FOOT_HEEL behind the ankle to the toe joint; toe box from the toe joint to
# TOE_LENGTH of the ToeBase bone (a leaf bone in the Artanim FBX: Blender gives it the parent's
# length, the real ball-to-tip toe is about half). Half widths in meters.
FOOT_HEEL = 0.25
TOE_LENGTH = 0.5
FOOT_HALF_WIDTH = 0.05
TOE_HALF_WIDTH = 0.0375


def joint_to_qpos_index(model, joint_name):
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    if model.jnt_type[joint_id] == mujoco.mjtJoint.mjJNT_FREE:
        qpos_range = 7  # global position and orientation (quat) 
    elif model.jnt_type[joint_id] == mujoco.mjtJoint.mjJNT_BALL:
        qpos_range = 4  # orientation (quat) relative to parent
    else:  #  mujoco.mjtJoint.mjJNT_HINGE or mujoco.mjtJoint.mjJNT_SLIDE
        qpos_range = 1  # sliding distance along body-fixed axis or rotation angle (rad) around body-fixed axis
    joint_qposadr = model.jnt_qposadr[joint_id]  # start addr in 'qpos' for joint's data
    return (joint_qposadr, joint_qposadr + qpos_range)

def joint_to_qvel_index(model, joint_name):
    """Get the index range in qvel for a given joint.

    Args:
        model: mujoco.MjModel, the Mujoco model
        joint_name: str, name of the joint

    Returns:
        tuple: (start_index, end_index) for the joint's velocity in qvel
    """
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    if model.jnt_type[joint_id] == mujoco.mjtJoint.mjJNT_FREE:
        qvel_range = 6  # 3 for linear velocity, 3 for angular velocity
    elif model.jnt_type[joint_id] == mujoco.mjtJoint.mjJNT_BALL:
        qvel_range = 3  # 3 for angular velocity
    else:  # mujoco.mjtJoint.mjJNT_HINGE or mujoco.mjtJoint.mjJNT_SLIDE
        qvel_range = 1  # 1 for single-axis velocity
    joint_dofadr = model.jnt_dofadr[joint_id]  # start addr in 'qvel' for joint's data
    return (joint_dofadr, joint_dofadr + qvel_range)


def props_geoms_xml(props_files):
    """MJCF lines for the static props (stairs, ...) of `props_files`, to put in worldbody.

    A props file is any MJCF whose worldbody holds plain geoms in the FBX/Blender world frame,
    e.g. a stairs.xml with one box per tread. Its planes
    are skipped (the scene has its own floor) and the other geoms get class="contact" so they
    collide with feet and hands like the floor does. Props are world-fixed, so the motion
    must be kept in world coordinates too (--props implies --world-frame).
    """
    lines = []
    for path in props_files:
        worldbody = etree.parse(path).getroot().find('worldbody')
        lines.append(f'    <!-- Props from {path} -->')
        for geom in worldbody.findall('geom'):
            if geom.get('type') == 'plane':
                continue
            geom.set('class', geom.get('class', 'contact'))
            lines.append('    ' + etree.tostring(geom, encoding='unicode').strip())
    return lines


def create_mujoco_xml(
    armature_obj, mjcf_path,
    keep_joint_names, exclude_joint_names,
    target_body_names, exclude_target_body_names,
    timestep=0.002, props=None, toe_joint=False):
    """Creates a Mujoco XML model.

    Args:
        armature_obj: bpy.types.Object, the armature object
        mjcf_path: str, path to save the XML file
        keep_joint_names: list, joint name patterns to include in the XML
        exclude_joint_names: list, joint name patterns to exclude from the XML
        target_body_names: list, bone name patterns to include as mink targets
        exclude_target_body_names: list, bone name patterns to exclude from mink targets
        timestep: float, simulation timestep
        props: list of MJCF files whose static worldbody geoms (e.g. stairs) are added
            to the scene, see props_geoms_xml()
        toe_joint: toe hinge + colliding toe box (FOOT_HEEL, TOE_LENGTH, ...). Off: rigid,
            non-colliding toe as in the walk datasets
    """

    # Set Blender to edit mode for the armature
    bpy.ops.object.mode_set(mode='OBJECT')  # First ensure we're in object mode
    bpy.ops.object.select_all(action='DESELECT')  # Deselect all objects
    armature_obj.select_set(True)  # Select the armature
    bpy.context.view_layer.objects.active = armature_obj  # Make it active
    bpy.ops.object.mode_set(mode='EDIT')  # Switch to edit mode

    # Start building the XML
    mjcf = [
        f'<!-- MJCF created on {datetime.now().strftime("%Y-%m-%d %H:%M:%S")} -->',
        f'<!-- Created by {os.path.basename(__file__)} -->',
        f'<!-- Input FBX: {mjcf_path.replace("_mink.xml", ".fbx")} -->',
        '<!-- Converted to hinge joints from FBX ball joints. -->',
        '<!-- Actuator hints from HumEnv https://github.com/facebookresearch/humenv/blob/main/humenv/assets/robot.xml `robot_july5_mpd_kp3_kd2.xml` -->',
        '<!-- Defined collisions are: floor-foot, floor-hands -->',
        f'<mujoco model="{armature_obj.name}">',
        '  <compiler angle="degree" autolimits="true"/>',
        f'  <option timestep="{timestep:.4f}" iterations="5" ls_iterations="8" integrator="implicitfast" solver="Newton" cone="elliptic">',
        '      <flag eulerdamp="disable"/>',
        '  </option>',
        '  <size memory="100M" />',
        '  <custom>',
        '    <numeric name="max_contact_points" data="8"/>',
        '    <numeric name="max_geom_pairs" data="4"/>',
        '  </custom>',
        '  <statistic center="0 0 0.7" extent="1.2" meansize="0.04"/>',
        '  <visual>',
        '    <headlight diffuse=".8 .8 .8" ambient=".2 .2 .2" specular="1 1 1"/>',
        '    <rgba force="1 0 0 1"/>',
        '    <global azimuth="140" elevation="-20" offwidth="1280" offheight="960"/>',
        # '    <map force="0.01"/>  <!-- default: force="0.005" -->',
        '    <scale framelength="2" forcewidth="0.3" contactwidth="0.5" contactheight="0.2"/>',
        '    <quality shadowsize="8192"/>',
        '  </visual>',
        '  <asset>',
        '   <texture type="skybox" builtin="gradient" rgb1="1 1 1" rgb2="1 1 1" width="800" height="800"/>  <!-- Playground -->',
        '   <texture name="body" type="cube" builtin="flat" mark="cross" width="128" height="128" rgb1="0.8 0.6 0.4" rgb2="0.8 0.6 0.4" markrgb="1 1 1" random="0.01" />',
        '   <material name="body" texture="body" texuniform="true" rgba="0.2 0.5 1.0 1" />  <!-- controller blue -->',
        '   <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="1 1 1" rgb2="1 1 1" markrgb="0 0 0" width="300" height="300"/>',
        '   <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5" reflectance="0"/>',
        '  </asset>',
        '  <default>',
        # Mujoco default geom solref="0.015 1" solimp="0.9 0.95 0.001 0.5 2" friction="1. 0.005 0.0001"
        # HumEnv geom: condim="1" friction="0.7 0.005 0.0001" solimp=".99 .99 .003" margin="0.001"
        '    <geom type="capsule" condim="1" contype="0" conaffinity="0" material="body"/>',
        # '    <geom type="capsule" condim="1" contype="0" conaffinity="0" material="body"/>',
        # HumEnv joint: damping="2" stiffness="2" armature="0.01" limited="true" solimplimit="0 .99 .01"
        '    <joint damping="2" stiffness="2" armature="0.01" limited="true"/>',
        # No kp/kv in the default: every actuator sets both explicitly. A default kv made the
        # MuJoCo Unity plugin lose kv: mj_saveLastXML omits a trailing biasprm element equal to
        # the default ("0 -180" for kv=2) and the plugin reads the missing element as 0.
        '    <position inheritrange="1"/>',
        '    <site type="sphere" size="0.01" rgba="1 0 0 .25"/>',
        '    <default class="contact">',
        # HumEnv SMPL_contact: condim="3" friction="1. 0.005 0.0001" solref="0.015 1" solimp="0.98 0.98 0.001" priority="1"
        # mjlab G1 contact: condim="3" friction="0.6" solimp="0.9 0.95 0.023" priority="1"
        '      <geom condim="3" contype="1" conaffinity="1" solimp="0.9 0.95 0.023" friction="0.9 0.005 0.0001" priority="1"/>',
        '    </default>',
        '  </default>',
        '  <worldbody>',
    ]
    actuators_xml = []

    global root_name, lhip_name, rhip_name, lleg_name, rleg_name, lfoot_name, rfoot_name, lhand_name, rhand_name
    def add_bone(bone, indent_level=0):
        global root_name, lhip_name, rhip_name, lleg_name, rleg_name, lfoot_name, rfoot_name, lhand_name, rhand_name
        """Recursively adds bones to the Mujoco XML model.
        
        Args:
            bone: bpy.types.Bone, the bone to add
            indent_level: int, indentation level for XML formatting
        """
        indent = '  ' * indent_level
        xml = []

        # Docs on bone:
        # - bone.matrix: the matrix of the bone relative to parent
        # - bone.matrix_local: the matrix of the bone relative to armature
        # - bone.head: the position of the start of the bone relative to parent
        # - bone.head_local: the position of the start of the bone relative to armature
        # - bone.tail: the position of the end of the bone relative to parent
        # - .tail_local: the position of the end of the bone relative to armature
        bone_name = bone.name.replace(':', '.')  # Unity mjcf importer does not support ':' in bone names
        # bone_direction = bone.tail - bone.head
        bone_direction = bone.tail_local - bone.head_local
        bone_length = (armature_obj.matrix_world @ bone_direction / 2).length

        # Get bone position relative to parent in world coordinates
        if bone.parent is None:  # OK!
            body_pos, body_quat, scale = (armature_obj.matrix_world @ bone.matrix_local).decompose()  # bone's matrix_local in world space
            logging.debug(f'{indent}Root bone {bone.name} at {body_pos}')
            assert body_pos[2] > 0.5, f'Root bone {bone.name} has small z<0.5 position: {body_pos}'
            assert body_pos[2] < 1.5, f'Root bone {bone.name} has big z>1.5 position: {body_pos}'
            body_pos[0] = 0.0  # x
            body_pos[1] = 0.0  # y
            root_name = bone_name

            mjcf.extend([
                f'    <light name="headlight" mode="trackcom" target="{root_name}" diffuse=".3 .3 .3" specular="0.3 0.3 0.3" pos="0 0 6" directional="true" castshadow="false"/>',
                '    <light name="spotlight" mode="trackcom" diffuse=".5 .5 .5" specular="0.3 0.3 0.3" pos="6 6 4" dir="-1 -1 -0.4" cutoff="30"/>',
                '    <light name="backlight" mode="trackcom" diffuse=".3 .3 .3" specular="0.3 0.3 0.3" pos="0 -6 1" dir="0 1 0" directional="true" castshadow="false"/>',
                '    <camera name="global" pos="2.5 4 1.4" xyaxes="-0.35 0.8 0 -0.5 0 2" fovy="70"/>',
                '    <camera name="front" pos="0 3 2.2" xyaxes="-1 0 0 0 -1 2" />  <!-- scripted tracking of root -->',
                '    <camera name="side" pos="3 0 2.2" xyaxes="0 1 0 -1 0 2" />  <!-- CMU -->',
                f'    <camera name="track" mode="trackcom" target="{root_name}" pos="2 0.7 1" xyaxes="-0.2 0.8 0 -0.5 0 2" fovy="75"/>',
                '    <geom name="floor" size="100 100 0.01" type="plane" class="contact" material="groundplane"/>',
            ])
        else:
            # Get the bone's matrix_local with matrix_world scaling and transform
            # https://blender.stackexchange.com/a/100542
            matrix_local = bone.parent.matrix_local.inverted() @ bone.matrix_local  #  substract parent's matrix_local in world space
            body_pos = armature_obj.matrix_world.to_scale() * matrix_local.to_translation()  # apply the matrix_world scaling to the translation
            # body_pos = ( armature_obj.matrix_world.to_quaternion().inverted().normalized().to_matrix().to_4x4() @ (armature_obj.matrix_world @ matrix_local) ).to_translation()
            body_quat = matrix_local.to_quaternion().normalized()

        xml.append(f'{indent}<body name="{bone_name}" '
            f'pos="{body_pos[0]:.4f} {body_pos[1]:.4f} {body_pos[2]:.4f}" '
            f'quat="{body_quat.w:.4f} {body_quat.x:.4f} {body_quat.y:.4f} {body_quat.z:.4f}" '
        '>')
        if bone.parent is None:
            # Root bone gets a free joint and sphere geom
            xml.append(f'{indent}  <freejoint name="freejoint"/>')
            # Get root body quaternion and invert it for the site
            site_root_quat = body_quat.inverted()
            xml.append(f'{indent}  <site name="root" quat="{site_root_quat.w:.4f} {site_root_quat.x:.4f} {site_root_quat.y:.4f} {site_root_quat.z:.4f}"/>')
            xml.append(f'{indent}  <geom name="{root_name}" size="0.08 0.08" euler="0 90 0" rgba="0.5 0.5 0.5 1"/>')
        else:
            # Add joints for non-root bones
            if any(x in bone.name.lower() for x in keep_joint_names) and not any(x in bone.name.lower() for x in exclude_joint_names):
                #TODO: analyze animation ROM and set joint limits accordingly
                if any(x in bone.name.lower() for x in ['leg', 'femur']) and not 'up' in bone.name.lower():
                    xml.append(f'{indent}  <joint name="{bone_name}_x" axis="1 0 0" range="-170 5" actuatorfrcrange="-360 360" damping="8"/>')  # HumEnv (forcerange=360, damping="8")
                    if 'left' in bone.name.lower():
                        lhip_name = bone_name
                    elif 'right' in bone.name.lower():
                        rhip_name = bone_name
                elif any(x in bone.name.lower() for x in ['leg', 'femur']):
                    xml.append(f'{indent}  <joint name="{bone_name}_x" axis="1 0 0" range="-23 160" actuatorfrcrange="-360 360" stiffness="10" damping="15"/>')  # HumEnv (forcerange=360, stiffness="10", damping="15")
                    xml.append(f'{indent}  <joint name="{bone_name}_y" axis="0 1 0" range="-29 90" actuatorfrcrange="-360 360" stiffness="10" damping="15"/>')  # HumEnv (forcerange=360, stiffness="10", damping="10")
                    xml.append(f'{indent}  <joint name="{bone_name}_z" axis="0 0 1" range="-70 70" actuatorfrcrange="-360 360" stiffness="10" damping="15"/>')  # HumEnv (forcerange=360, stiffness="10", damping="10")
                    if 'left' in bone.name.lower():
                        lleg_name = bone_name
                    elif 'right' in bone.name.lower():
                        rleg_name = bone_name
                elif 'foot' in bone.name.lower():
                    xml.append(f'{indent}  <joint name="{bone_name}_x" axis="1 0 0" range="-60 60" actuatorfrcrange="-180 180" stiffness="10" damping="6"/>')  # HumEnv (forcerange=180, stiffness="10", damping="6")
                    xml.append(f'{indent}  <joint name="{bone_name}_z" axis="0 0 1" range="-5 5" actuatorfrcrange="-180 180" stiffness="10" damping="6"/>')
                    if 'left' in bone.name.lower():
                        lfoot_name = bone_name
                    elif 'right' in bone.name.lower():
                        rfoot_name = bone_name
                elif 'toe' in bone.name.lower() and toe_joint:
                    # Toe flexion (MTP) is driven in the Artanim mocap (stairs 18-22 deg, walks up
                    # to 45 deg, other axes < 4 deg): one hinge. Without it the rigid toe digs into
                    # the tread at toe-off (the heel lifts, the toe cannot stay flat), or, without
                    # toe contact, the foot cannot push through the toes (stairs momentum deficit).
                    xml.append(f'{indent}  <joint name="{bone_name}_x" axis="1 0 0" range="-40 70" actuatorfrcrange="-144 144" stiffness="10" damping="2"/>')  # HumEnv toe (forcerange=144)
                elif any(x in bone.name.lower() for x in ['spine', 'back', 'thorax', 'chest']):
                    xml.append(f'{indent}  <joint name="{bone_name}_x" axis="1 0 0" range="-60 26" actuatorfrcrange="-360 360" stiffness="50" damping="15"/>')  # HumEnv (forcerange=360, stiffness="50", damping="15")
                    xml.append(f'{indent}  <joint name="{bone_name}_y" axis="0 1 0" range="-60 60" actuatorfrcrange="-360 360" stiffness="100" damping="20"/>')  # HumEnv (forcerange=360, stiffness="100", damping="20")
                    xml.append(f'{indent}  <joint name="{bone_name}_z" axis="0 0 1" range="-35 35" actuatorfrcrange="-360 360" stiffness="100" damping="20"/>')
                elif 'neck' in bone.name.lower():
                    xml.append(f'{indent}  <joint name="{bone_name}_x" axis="1 0 0" range="-60 30" actuatorfrcrange="-72 72" stiffness="50" damping="10"/>')  # HumEnv (forcerange=72, stiffness="50", damping="10")
                    xml.append(f'{indent}  <joint name="{bone_name}_y" axis="0 1 0" range="-40 40" actuatorfrcrange="-72 72" stiffness="50" damping="10"/>')
                    xml.append(f'{indent}  <joint name="{bone_name}_z" axis="0 0 1" range="-40 40" actuatorfrcrange="-72 72" stiffness="50" damping="10"/>')
                elif 'head' in bone.name.lower():
                    xml.append(f'{indent}  <joint name="{bone_name}_x" axis="1 0 0" range="-60 30" actuatorfrcrange="-48 48" stiffness="50" damping="2"/>')  # HumEnv (forcerange=48, stiffness="50", damping="2")
                    xml.append(f'{indent}  <joint name="{bone_name}_y" axis="0 1 0" range="-40 40" actuatorfrcrange="-48 48" stiffness="50" damping="2"/>')
                    xml.append(f'{indent}  <joint name="{bone_name}_z" axis="0 0 1" range="-40 40" actuatorfrcrange="-48 48" stiffness="50" damping="2"/>')
                elif any(x in bone.name.lower() for x in ['shoulder', 'clavicle']):
                    xml.append(f'{indent}  <joint name="{bone_name}_x" axis="1 0 0" range="-29 17" actuatorfrcrange="-360 360" stiffness="50" damping="20"/>')  # HumEnv (forcerange=240, stiffness="50", damping="20")
                    xml.append(f'{indent}  <joint name="{bone_name}_z" axis="0 0 1" range="-40 32" actuatorfrcrange="-360 360" stiffness="200" damping="20"/>')
                elif any(x in bone.name.lower() for x in ['forearm', 'radius']):
                    xml.append(f'{indent}  <joint name="{bone_name}_x" axis="1 0 0" range="-180 180" actuatorfrcrange="-144 144" damping="5"/>')  # HumEnv (forcerange=144, damping="5")
                    xml.append(f'{indent}  <joint name="{bone_name}_z" axis="0 0 1" range="-5 101" actuatorfrcrange="-144 144" damping="5"/>')
                elif 'arm' in bone.name.lower():  # but not forearm previously done
                    xml.append(f'{indent}  <joint name="{bone_name}_x" axis="1 0 0" range="-80 110" actuatorfrcrange="-96 96" stiffness="10" damping="6"/>')  # HumEnv (forcerange=96, stiffness="10", damping="6")
                    xml.append(f'{indent}  <joint name="{bone_name}_y" axis="0 1 0" range="-100 100" actuatorfrcrange="-96 96" stiffness="10" damping="6"/>')
                    xml.append(f'{indent}  <joint name="{bone_name}_z" axis="0 0 1" range="-85 100" actuatorfrcrange="-96 96" stiffness="10" damping="6"/>')
                elif any(x in bone.name.lower() for x in ['wrist', 'hand']):
                    xml.append(f'{indent}  <joint name="{bone_name}_x" axis="1 0 0" range="-18 18" actuatorfrcrange="-72 72" stiffness="100" damping="12"/>')  # HumEnv (forcerange=72)
                    xml.append(f'{indent}  <joint name="{bone_name}_y" axis="0 1 0" range="-23 180" actuatorfrcrange="-72 72" stiffness="100" damping="12"/>')
                    xml.append(f'{indent}  <joint name="{bone_name}_z" axis="0 0 1" range="-23 23" actuatorfrcrange="-72 72" stiffness="100" damping="12"/>')
                # else:  # head, toe, wrist
                #     xml.append(f'{indent}  <joint name="{bone_name}_x" axis="1 0 0" range="-90 90" actuatorfrcrange="-144 144" stiffness="100" damping="12"/>')  # HumEnv (forcerange=72, stiffness="50", damping="10")
                #     xml.append(f'{indent}  <joint name="{bone_name}_y" axis="0 1 0" range="-90 90" actuatorfrcrange="-144 144" stiffness="100" damping="12"/>')
                #     xml.append(f'{indent}  <joint name="{bone_name}_z" axis="0 0 1" range="-90 90" actuatorfrcrange="-144 144" stiffness="100" damping="12"/>')
                logging.debug(f'{indent}  Add hinge joints {bone_name}')
            else:
                logging.debug(f'{indent}  Skip joint {bone_name}')

            # Define bone widths based on human anatomy
            if 'hip' in bone.name.lower():
                geom_radius = 0.08  # Wider for pelvis/hips
            elif 'upleg' in bone.name.lower() or 'upperleg' in bone.name.lower():
                geom_radius = 0.07  # Medium for limbs
            elif any(x in bone.name.lower() for x in ['leg', 'femur']):
                geom_radius = 0.05  # Medium for limbs
            elif any(x in bone.name.lower() for x in ['foot', 'toe']):
                geom_radius = 0.05
            elif 'upperchest' in bone.name.lower():
                geom_radius = 0.09  # Medium for spine/neck
            elif any(x in bone.name.lower() for x in ['chest', 'spine2']):
                geom_radius = 0.11  # Medium for spine/neck
            elif any(x in bone.name.lower() for x in ['spine', 'lowerback']):
                geom_radius = 0.09  # Medium for spine/neck
            elif 'neck' in bone.name.lower():
                geom_radius = 0.04  # Medium for spine/neck
            elif 'head' in bone.name.lower():
                geom_radius = 0.07  # sphere
            elif any(x in bone.name.lower() for x in ['shoulder', 'clavicle']):
                geom_radius = 0.06  # Medium for shoulders
            elif any(x in bone.name.lower() for x in ['forearm', 'lowerarm']):
                geom_radius = 0.035  # Medium for limbs
            elif any(x in bone.name.lower() for x in ['arm', 'upperarm']):
                geom_radius = 0.05  # Medium for limbs
            elif 'hand' in bone.name.lower():
                geom_radius = 0.015  # Medium for limbs
            elif any(x in bone.name.lower() for x in ['finger', 'middle', 'pinky', 'ring', 'index', 'thumb']):
                geom_radius = 0.005  # Smallest for digits
            else:
                logging.warning(f'{indent}  Unknown bone size: {bone.name}')
                geom_radius = 0.04  # Default width

            # Add geom (visual representation)
            geom_quat = mathutils.Quaternion((1, 0, 0), math.radians(90))  # 90-degree around the x-axis
            if 'spine' in bone.name.lower() or 'chest' in bone.name.lower() in bone.name.lower():
                xml.append(f'{indent}  <geom name="{bone_name}" type="sphere" size="{geom_radius:.4f}"/>')
            elif 'foot' in bone.name.lower() or 'toe' in bone.name.lower():  # 'Hand' in bone.name
                # Foot box: heel (FOOT_HEEL behind the ankle) to the toe joint; toe box: toe joint
                # to the toe tip (TOE_LENGTH of the auto-length leaf bone). Both collide (class contact):
                # with the toe hinge the foot rolls over the toes like the mocap does.
                # bone_length is HALF the bone here.
                is_toe = 'toe' in bone.name.lower()
                if not toe_joint:  # walk datasets: box to the bone tip, toe rigid and non-colliding
                    box_length = bone_length * 1.5 if not is_toe else 0.5 * bone_length
                    box_center = bone_length
                    box_width = geom_radius * 0.75 if is_toe else geom_radius
                elif is_toe:
                    box_length = TOE_LENGTH * bone_length  # half-length
                    box_center = TOE_LENGTH * bone_length  # along the bone, from the toe joint
                    box_width = TOE_HALF_WIDTH
                else:
                    box_length = (1 + FOOT_HEEL) * bone_length
                    box_center = (1 - FOOT_HEEL) * bone_length
                    box_width = FOOT_HALF_WIDTH
                contact = 'class="contact"' if toe_joint or not is_toe else ''

                # Compute the world orientation of the bone to make the foot box flat on the floor
                body_pos, body_quat, scale = (armature_obj.matrix_world @ bone.matrix_local).decompose()
                # We want the box to be flat on the floor (z-up world frame)
                # The box's local z-axis should point forward (along bone), y-axis should point up (world z)
                # Compute the inverse of the body orientation to cancel it out, then apply floor-aligned rotation
                body_quat_inv = body_quat.inverted()
                # Rotation to align box: local y -> world z (up), local z -> forward along bone projected to floor
                floor_align_quat = mathutils.Quaternion((1, 0, 0), math.radians(90))  # Rotate to make y-axis point along bone
                # Combine: first apply geom_quat (90 deg around x), then body_quat_inv to cancel body rotation
                # The final quat should orient the box flat relative to the body frame
                foot_box_quat = body_quat_inv @ floor_align_quat
                # Normalize the quaternion
                foot_box_quat.normalize()

                # Compute box_height so the foot box just touches the floor (z=0) minus a small offset
                # The box center is at body_pos + (0, bone_length, 0) in local frame
                # Transform to world frame to get the z position of the box center
                local_box_center = mathutils.Vector((0, box_center, 0))
                world_box_center = body_pos + body_quat @ local_box_center
                floor_z = 0.0  # Assuming floor is at z=0
                floor_offset = 0.005  # Small offset to avoid contact
                # The box half-height should be such that box_center_z - box_half_height = floor_z + floor_offset
                # Min 0.025 for feet: thinner boxes cause sim-to-sim transfer instability
                # (LL character had 0.0166 which failed in Unity; 0.030 works fine)
                box_half_height = max(world_box_center.z - floor_z - floor_offset, 0.005)
                min_foot_height = 0.025
                box_height = max(box_half_height, min_foot_height) if 'foot' in bone.name.lower() else 0.015
                if is_toe and toe_joint:  # sole on the floor at rest like the foot box, thinner
                    box_height = min(max(box_half_height, 0.01), 0.03)

                xml.append(
                    f'{indent}  <geom type="box" name="{bone_name}" '
                    f'size="{box_width:.4f} {box_height:.4f} {box_length:.4f}" '
                    f'pos="0 {box_center:.4f} 0" '
                    f'quat="{foot_box_quat.w:.4f} {foot_box_quat.x:.4f} {foot_box_quat.y:.4f} {foot_box_quat.z:.4f}" '
                    f'{contact}'
                    # f'rgba="0.3 1.0 0.6 0.8"'
                    '/>'
                )
                # if 'foot' in bone.name.lower():
                # TODO: site_quat is bugged, it should keep the existing rotation of the body and just orient axis like the root.
                # Compute inverse quaternion to align site with world frame
                # body_pos, body_quat, scale = (armature_obj.matrix_world @ bone.matrix_local).decompose()
                # site_quat = body_quat.inverted()
                if 'left' in bone.name.lower() and not 'toe' in bone.name.lower():
                    xml.append(f'{indent}  <site name="lfoot"/>')  #  quat="{site_quat.w:.4f} {site_quat.x:.4f} {site_quat.y:.4f} {site_quat.z:.4f}"
                elif 'right' in bone.name.lower() and not 'toe' in bone.name.lower():
                    xml.append(f'{indent}  <site name="rfoot"/>')
            else:
                contact = 'class="contact"' if 'hand' in bone.name.lower() and not any(x in bone.name.lower() for x in ['middle', 'ring', 'pinky', 'index', 'thumb']) else ''
                xml.append(
                    f'{indent}  <geom name="{bone_name}" '
                    f'size="{geom_radius:.4f} {bone_length:.4f}" '
                    # f'pos="{geom_pos[0]:.4f} {geom_pos[1]:.4f} {geom_pos[2]:.4f}" '
                    f'pos="0 {bone_length:.4f} 0" '
                    f'quat="{geom_quat.w:.4f} {geom_quat.x:.4f} {geom_quat.y:.4f} {geom_quat.z:.4f}" '
                    f'{contact}'
                    '/>'
                )
                if 'hand' in bone.name.lower() and not any(x in bone.name.lower() for x in ['middle', 'ring', 'pinky', 'index', 'thumb']):
                    # TODO: site_quat is bugged, it should keep the existing rotation of the body and just orient axis like the root.
                    # Compute inverse quaternion to align site with world frame
                    # body_pos, body_quat, scale = (armature_obj.matrix_world @ bone.matrix_local).decompose()
                    # site_quat = body_quat.inverted()
                    if 'left' in bone.name.lower():
                        xml.append(f'{indent}  <site name="lhand"/>')  #  quat="{site_quat.w:.4f} {site_quat.x:.4f} {site_quat.y:.4f} {site_quat.z:.4f}"
                        lhand_name = bone_name
                    elif 'right' in bone.name.lower():
                        xml.append(f'{indent}  <site name="rhand"/>')  #  quat="{site_quat.w:.4f} {site_quat.x:.4f} {site_quat.y:.4f} {site_quat.z:.4f}"
                        rhand_name = bone_name

            # Add actuators for this bone's joints
            if any(x in bone.name.lower() for x in keep_joint_names) and not any(x in bone.name.lower() for x in exclude_joint_names):
                # For hinge joints, directly reference each joint
                if ('leg' in bone.name.lower() and not 'up' in bone.name.lower()):
                    actuators_xml.append(f'    <position name="{bone_name}_x" joint="{bone_name}_x" kp="180" kv="2"/>')  # HumEnv (forcerange=360, kp=180, kv=2)
                elif 'leg' in bone.name.lower() or 'femur' in bone.name.lower():
                    actuators_xml.append(f'    <position name="{bone_name}_x" joint="{bone_name}_x" kp="180" kv="2"/>')  # HumEnv (forcerange=360, kp=180, kv=2)
                    actuators_xml.append(f'    <position name="{bone_name}_y" joint="{bone_name}_y" kp="180" kv="2"/>')
                    actuators_xml.append(f'    <position name="{bone_name}_z" joint="{bone_name}_z" kp="180" kv="2"/>')
                elif 'foot' in bone.name.lower():
                    actuators_xml.append(f'    <position name="{bone_name}_x" joint="{bone_name}_x" kp="90" kv="2"/>')
                    actuators_xml.append(f'    <position name="{bone_name}_z" joint="{bone_name}_z" kp="90" kv="2"/>')
                elif 'toe' in bone.name.lower() and toe_joint:
                    actuators_xml.append(f'    <position name="{bone_name}_x" joint="{bone_name}_x" kp="72" kv="0.8"/>')  # HumEnv (forcerange=144, kp=72, kv=0.8)
                elif any(x in bone.name.lower() for x in ['spine', 'back', 'thorax', 'chest']):
                    actuators_xml.append(f'    <position name="{bone_name}_x" joint="{bone_name}_x" kp="240" kv="4"/>')  # HumEnv (forcerange=360, kp=240, kv=4)
                    actuators_xml.append(f'    <position name="{bone_name}_y" joint="{bone_name}_y" kp="240" kv="4"/>')
                    actuators_xml.append(f'    <position name="{bone_name}_z" joint="{bone_name}_z" kp="240" kv="4"/>')
                elif 'neck' in bone.name.lower():
                    actuators_xml.append(f'    <position name="{bone_name}_x" joint="{bone_name}_x" kp="36" kv="0.8"/>')  # HumEnv (forcerange=72, kp=36, kv=0.8)
                    actuators_xml.append(f'    <position name="{bone_name}_y" joint="{bone_name}_y" kp="36" kv="0.8"/>')
                    actuators_xml.append(f'    <position name="{bone_name}_z" joint="{bone_name}_z" kp="36" kv="0.8"/>')
                elif 'head' in bone.name.lower():
                    actuators_xml.append(f'    <position name="{bone_name}_x" joint="{bone_name}_x" kp="24" kv="0.8"/>')  # HumEnv (forcerange=72, kp=24, kv=0.8)
                    actuators_xml.append(f'    <position name="{bone_name}_y" joint="{bone_name}_y" kp="24" kv="0.8"/>')
                    actuators_xml.append(f'    <position name="{bone_name}_z" joint="{bone_name}_z" kp="24" kv="0.8"/>')
                elif any(x in bone.name.lower() for x in ['shoulder', 'clavicle']):
                    actuators_xml.append(f'    <position name="{bone_name}_x" joint="{bone_name}_x" kp="240" kv="4"/>')  # HumEnv (forcerange=240, kp=120, kv=1.6)
                    actuators_xml.append(f'    <position name="{bone_name}_z" joint="{bone_name}_z" kp="240" kv="4"/>')
                elif 'forearm' in bone.name.lower() or 'radius' in bone.name.lower():
                    actuators_xml.append(f'    <position name="{bone_name}_x" joint="{bone_name}_x" kp="72" kv="0.8"/>')  # HumEnv (forcerange=144, kp=72, kv=0.8)
                    actuators_xml.append(f'    <position name="{bone_name}_z" joint="{bone_name}_z" kp="72" kv="0.8"/>')
                elif 'arm' in bone.name.lower():  # but not forearm previously done
                    actuators_xml.append(f'    <position name="{bone_name}_x" joint="{bone_name}_x" kp="48" kv="1.6"/>')  # HumEnv (forcerange=96, kp=48, kv=1.6)
                    actuators_xml.append(f'    <position name="{bone_name}_y" joint="{bone_name}_y" kp="48" kv="1.6"/>')
                    actuators_xml.append(f'    <position name="{bone_name}_z" joint="{bone_name}_z" kp="48" kv="1.6"/>')
                elif any(x in bone.name.lower() for x in ['wrist', 'hand']):
                    actuators_xml.append(f'    <position name="{bone_name}_x" joint="{bone_name}_x" kp="12" kv="0.8"/>')  # HumEnv (forcerange=72, kp=12, kv=0.8)
                    actuators_xml.append(f'    <position name="{bone_name}_y" joint="{bone_name}_y" kp="12" kv="0.8"/>')
                    actuators_xml.append(f'    <position name="{bone_name}_z" joint="{bone_name}_z" kp="12" kv="0.8"/>')

        # Add child bones (excluding end bones)
        for child in bone.children:
            if not any(x in child.name for x in ['_end', 'End', 'Eye']):
                xml.extend(add_bone(child, indent_level + 1))

        xml.append(f'{indent}</body>')
        return xml

    # Add all bones starting from root
    armature_obj.rotation_mode = 'QUATERNION'
    root_bone = armature_obj.data.bones[0]  # First bone is root
    mjcf.extend(add_bone(root_bone, indent_level=2))

    # Add mink target bones
    for bone in armature_obj.data.bones:
        if any(x in bone.name.lower() for x in target_body_names) and not any(x in bone.name.lower() for x in exclude_target_body_names):
            bone_name = bone.name.replace(':', '.')
            mjcf.append(f'    <body name="{bone_name}_target" mocap="true">')
            mjcf.append(f'      <geom name="{bone_name}_target" type="box" size="0.02 0.02 0.02" rgba="1 0 0 0.8"/>')
            mjcf.append('    </body>')
            logging.debug('Add mocap target', f"{bone_name}_target")

    # Static props (stairs, ...) next to the floor, colliding like it (class "contact")
    mjcf.extend(props_geoms_xml(props or []))

    # Close worldbody
    mjcf.append('  </worldbody>')

    # mjcf.append('  <contact>')
    # # Add foot contacts
    # for bone in armature_obj.data.bones:
    #     if 'foot' in bone.name.lower():
    #         foot_name = bone.name.replace(':', '.')
    #         if 'left' in foot_name.lower():
    #             foot_left = foot_name
    #             mjcf.append(f'    <pair geom1="{foot_left}" geom2="floor" name="{foot_left}_floor" />')
    #         elif 'right' in foot_name.lower():
    #             foot_right = foot_name
    #             mjcf.append(f'    <pair geom1="{foot_right}" geom2="floor" name="{foot_right}_floor" />')
    # if foot_left and foot_right:
    #     mjcf.append(f'    <pair geom1="{foot_left}" geom2="{foot_right}" name="{foot_left}_{foot_right}" />')
    # # Add hand-floor contact pairs
    # for bone in armature_obj.data.bones:
    #     if 'hand' in bone.name.lower() and not any(x in bone.name.lower() for x in ['middle', 'ring', 'pinky', 'index', 'thumb']):
    #         hand_name = bone.name.replace(':', '.')
    #         mjcf.append(f'    <pair geom1="{hand_name}" geom2="floor" name="{hand_name}_floor" />')
    # mjcf.append('  </contact>')

    # Add actuators for each joint, with the joint's actuatorfrcrange copied onto the
    # actuator as forcerange (identical clamp: one actuator per joint, gear 1). The MuJoCo
    # Unity plugin has no joint actuatorfrcrange field and drops it, but keeps forcerange.
    frcrange = dict(re.findall(r'<joint name="([^"]+)"[^>]*actuatorfrcrange="([^"]+)"', '\n'.join(mjcf)))
    for i, line in enumerate(actuators_xml):
        joint = re.search(r'joint="([^"]+)"', line).group(1)
        if joint in frcrange:
            actuators_xml[i] = line.replace('/>', f' forcerange="{frcrange[joint]}"/>', 1)
    mjcf.append('  <actuator>')
    mjcf.extend(actuators_xml)
    mjcf.append('  </actuator>')

    # Add sensors
    mjcf.append('  <sensor>')
    mjcf.append('    <gyro site="root" name="gyro"/>')
    # mjcf.append('    <velocimeter site="root" name="local_linvel"/>')
    mjcf.append('    <accelerometer site="root" name="accelerometer"/>')
    mjcf.append('    <framezaxis objtype="site" objname="root" name="upvector"/>')
    mjcf.append('    <framexaxis objtype="site" objname="root" name="forwardvector"/>')
    mjcf.append('    <framelinvel objtype="site" objname="root" name="global_linvel"/>')
    mjcf.append('    <frameangvel objtype="site" objname="root" name="global_angvel"/>')
    mjcf.append('    <framepos objtype="site" objname="root" name="position"/>')
    mjcf.append('    <framequat objtype="site" objname="root" name="orientation"/>')
    mjcf.append('    <framelinvel objtype="site" objname="lfoot" name="lfoot_global_linvel"/>')
    mjcf.append('    <framelinvel objtype="site" objname="rfoot" name="rfoot_global_linvel"/>')
    mjcf.append('    <framexaxis objtype="site" objname="lfoot" name="lfoot_upvector"/>')
    mjcf.append('    <framexaxis objtype="site" objname="rfoot" name="rfoot_upvector"/>')
    mjcf.append('    <framepos objtype="site" objname="lfoot" name="lfoot_pos"/>')
    mjcf.append('    <framepos objtype="site" objname="rfoot" name="rfoot_pos"/>')
    mjcf.append('    <force name="lfoot_force" site="lfoot"/>')
    mjcf.append('    <force name="rfoot_force" site="rfoot"/>')

    mjcf.append(f'    <contact name="right_foot_left_foot_found" geom1="{rfoot_name}" geom2="{lfoot_name}" reduce="mindist" num="1" data="found"/>')
    mjcf.append(f'    <contact name="left_foot_right_shin_found" geom1="{lfoot_name}" geom2="{rleg_name}" reduce="mindist" num="1" data="found"/>')
    mjcf.append(f'    <contact name="right_foot_left_shin_found" geom1="{rfoot_name}" geom2="{lleg_name}" reduce="mindist" num="1" data="found"/>')
    mjcf.append(f'    <contact name="left_hand_left_thigh_found" geom1="{lhand_name}" geom2="{lhip_name}" reduce="mindist" num="1" data="found"/>')
    mjcf.append(f'    <contact name="right_hand_right_thigh_found" geom1="{rhand_name}" geom2="{rhip_name}" reduce="mindist" num="1" data="found"/>')
    # "Ground" = every geom of the world body: the floor AND static props (stairs). On a
    # flat scene that is the floor only, i.e. the same as geom2="floor".
    mjcf.append(f'    <contact name="lfoot_floor_found" geom1="{lfoot_name}" body2="world" reduce="mindist" num="1" data="found"/>')
    mjcf.append(f'    <contact name="rfoot_floor_found" geom1="{rfoot_name}" body2="world" reduce="mindist" num="1" data="found"/>')
    mjcf.append(f'    <contact name="lhand_floor_found" geom1="{lhand_name}" body2="world" reduce="mindist" num="1" data="found"/>')  # TODO: add hands contacts termination
    mjcf.append(f'    <contact name="rhand_floor_found" geom1="{rhand_name}" body2="world" reduce="mindist" num="1" data="found"/>')
    mjcf.append('  </sensor>')

    # Close XML
    mjcf.append('</mujoco>')

    # Write to file
    with open(mjcf_path, 'w') as f:
        f.write('\n'.join(mjcf))
    logging.info(f'Mujoco MJCF XML created: {mjcf_path}')

    return mjcf_path


def animation_to_qpos_with_mink(
        xml_path, armature_obj, target_body_names, exclude_target_body_names,
        timestep, start_frame, end_frame, viewer=False, world_frame=False):
    """Use Mink to solve IK for each frame and update keyframes.

    world_frame: keep the mocap world coordinates (no first-frame recentering).
    Needed when the motion must line up with props captured in the same volume
    (e.g. stairs). The default recentering subtracts the first-frame root xy and
    right-multiplies the inverse root yaw onto target *rotations only*; target
    positions are not rotated, so IK targets disagree when the initial heading is
    far from 0 deg (fine for the walk cycles, ~8 deg; broken for the stair takes,
    ~173 deg). Kept as-is by default so existing datasets regenerate identically.

    Args:
        xml_path: str, path to the Mujoco XML file
        armature_obj: bpy.types.Object, the armature object
        target_body_names: list, bone name patterns to include as mink targets
        exclude_target_body_names: list, bone name patterns to exclude from mink targets
        timestep: float, simulation timestep
        viewer: bool, if True open a Mujoco viewer to visualize the animation live
    """
    assert end_frame - start_frame > 0, f'End frame {end_frame} is less than start frame {start_frame}'

    # Set pose mode and rotation mode to QUATERNION for all bones
    bpy.ops.object.mode_set(mode='POSE')
    for pbone in armature_obj.pose.bones:
        pbone.rotation_mode = 'QUATERNION'
    bpy.context.view_layer.update()

    # Load Mujoco model
    model = mujoco.MjModel.from_xml_path(xml_path)
    # spec = mujoco.MjSpec().from_file(xml_path)
    # model = spec.compile()
    data = mujoco.MjData(model)
    prev_qpos = None

    # Set up Mink configuration
    configuration = mink.Configuration(model)
    model = configuration.model
    data = configuration.data

    # IK settings
    solver = "daqp"
    ctrl_dt = timestep
    ctrl_freq = 1.0 / ctrl_dt
    pos_threshold = 5e-3
    ori_threshold = 1e-2
    # The task thresholds are never met on real rigs (FBX skeleton vs MJCF hinge chain leaves a
    # ~5 cm residual), so every frame runs the full iteration budget. World-frame clips (props)
    # solve to the IK optimum instead (step below step_tol); the walk datasets keep the 50
    # iterations they were made with (converged: 6 mm, 1 rad/s velocity spikes apart).
    max_iters = 1000 if world_frame else 50
    step_tol = 1e-5 if world_frame else 0.0  # rad (or m) per iteration: converged

    # Create tasks
    tasks = []

    # Add tasks for target bones
    target_tasks, target_bones, target_mids = [], [], []
    for bone in armature_obj.data.bones:
        if any(x in bone.name.lower() for x in target_body_names) and not any(x in bone.name.lower() for x in exclude_target_body_names):
            bone_name = bone.name.replace(':', '.')
            task = mink.FrameTask(
                frame_name=bone_name,
                frame_type="body",  # "geom", "site"
                position_cost=5.0 if any(x in bone.name.lower() for x in ['root', 'hip', 'head', 'hand', 'foot', 'toe']) else 0.1,
                orientation_cost=5.0 if any(x in bone.name.lower() for x in ['head']) else 0.5,  # Include orientation since we have proper quaternions from FBX
                lm_damping=1.0,
            )
            target_tasks.append(task)
            target_bones.append(bone_name)
            target_mids.append(model.body(bone_name + '_target').mocapid[0])  # mocap IDs
    tasks.extend(target_tasks)

    # Add kinetic energy regularization
    kinetic_energy_task = mink.KineticEnergyRegularizationTask(cost=1e-5)
    kinetic_energy_task.set_dt(ctrl_dt)
    tasks.append(kinetic_energy_task)

    # TODO: Enable collision avoidance between:
    # - ['L_Foot', 'L_Foot_ch', 'L_Toe'], ['floor']
    # - ['R_Foot', 'R_Foot_ch', 'R_Toe'], ['floor']
    # https://github.com/kevinzakka/mink/blob/main/examples/arm_aloha.py
    # collision_pairs = list()
    # for foot in ["L_Ankle", "R_Ankle"]:
    #     foot_geoms = mink.get_subtree_geom_ids(model, model.body(foot).id)
    #     foot_geoms = [model.geom(geom_id).name for geom_id in foot_geoms]
    #     collision_pairs.append((foot_geoms, ["floor"]))
    # logging.debug('collision_pairs', collision_pairs)
    # collision_avoidance_limit = mink.CollisionAvoidanceLimit(
    #     model=model,
    #     geom_pairs=collision_pairs,  # type: ignore
    #     gain=0.1,  # default: 0.85
    #     minimum_distance_from_collisions=0.005,  # G1: 0.05, Aloha: 0.05, default: 0.005
    #     collision_detection_distance=0.01,  # G1: 0.1, Aloha: 0.1, default: 0.01
    # )
    # logging.debug('collision_avoidance_limit.geom_id_pairs', collision_avoidance_limit.geom_id_pairs)

    # Set up limits
    joint_velocity_limits = {model.joint(joint_id).name: 2 * np.pi for joint_id in range(1, model.njnt)}
    limits = [
        mink.ConfigurationLimit(model=model),  # min_distance_from_limits=-0.02
        mink.VelocityLimit(model, joint_velocity_limits),
    ]

    paused = False
    reset_requested = False
    def key_callback(keycode):
        if chr(keycode) == ' ':
            logging.info("space pause")
            nonlocal paused
            paused = not paused
        if chr(keycode) == 'R':
            logging.info("r reset")
            nonlocal reset_requested
            reset_requested = True
        else:
            logging.info("other key", keycode, chr(keycode))

    renderer = mujoco.Renderer(model, height=640, width=480)
    scene_option=mujoco.MjvOption()
    scene_option.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
    scene_option.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = True
    scene_option.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = True
    # scene_option.frame = mujoco.mjtFrame.mjFRAME_BODY
    scene_option.flags[mujoco.mjtVisFlag.mjVIS_JOINT] = True

    if viewer:
        viewer = mujoco.viewer.launch_passive(
            model=model, data=data,
            show_left_ui=True, show_right_ui=True,
            key_callback=key_callback,
            scene_option=scene_option,
        )

    # Initialize root configuration from start frame
    bpy.context.scene.frame_set(start_frame)
    root_pbone = armature_obj.pose.bones[0]
    root_loc, root_rot, _ = (armature_obj.matrix_world @ root_pbone.matrix).decompose()
    data.qpos[0:3] = root_loc  # x, y, z position
    data.qpos[3:7] = [root_rot.w, root_rot.x, root_rot.y, root_rot.z]  # quaternion

    # Process each frame
    keyframes, frames = [], []
    first_frame, root_offset = 0, None
    for frame_id in tqdm.tqdm(range(start_frame, end_frame + 4), desc="Processing frames"):
        # Set frame in Blender
        if first_frame > 4:
            bpy.context.scene.frame_set(frame_id - 4)
            frame_time = start_frame * timestep
        else:  # repeat the first 5 frames as target for mink
            bpy.context.scene.frame_set(start_frame)
            frame_time = start_frame * timestep
            first_frame += 1

        # Docs on pose bones:
        # - pbone.head: the position of the start of the bone relative to parent
        # - pbone.tail: the position of the end of the bone relative to armature
        # - pbone.rotation_quaternion: the rotation of the bone relative to parent
        # - pbone.matrix: the matrix of the pose bone after constraints and drivers are applied, in the armature object space
        # - pbone.matrix_basis: the matrix of the pose bone relative to the parent and own rest bone. Equivalent to pbone.rotation_quaternion and pbone.location
        # - pbone.matrix_channel: the matrix of the pose bone’s location/rotation/scale channels (including animation and drivers) and the effect of bone constraints
        # https://blenderartists.org/t/getting-the-actual-rotation-value-for-a-pose-bone-when-bone-rotation-is-altered-by-a-constraint/1375748/4
        # https://blender.stackexchange.com/a/244825
        # Get target bones pos and quat from pose bones
        for target_bone, target_mid in zip(target_bones, target_mids):
            pbone = armature_obj.pose.bones[target_bone.replace('.', ':')]
            bone_name = pbone.name.replace(':', '.')
            # Get bone position relative to parent in world coordinates
            if pbone.parent is None:  # Root bone
                loc, rot, scale = (armature_obj.matrix_world @ pbone.matrix).decompose()  # pbone's matrix in world space
                if world_frame:
                    root_offset = mathutils.Vector((0.0, 0.0, 0.0)), mathutils.Quaternion()
                elif first_frame <= 4:  # repeat the first 5 frames as target for mink
                    loc_offset, rot_offset = loc.copy(), rot.copy()
                    loc_offset[2] = 0.0  # no z offset  # TODO: compute z offset for feet contact with floor
                    # Remove only the z-axis (vertical) rotation component
                    rot_offset_euler = rot_offset.to_euler('XYZ')
                    rot_offset_euler.x = 0.0  # Zero out x and y rotation
                    rot_offset_euler.y = 0.0
                    rot_offset = mathutils.Euler(rot_offset_euler, 'XYZ').to_quaternion()
                    rot_offset = rot_offset.inverted()
                    root_offset = loc_offset, rot_offset
                loc, rot = loc - root_offset[0], rot @ root_offset[1]
                data.mocap_pos[target_mid] = loc
                data.mocap_quat[target_mid] = rot
            else:
                # Get the bone's matrix_local with matrix_world scaling and transform
                # https://blender.stackexchange.com/a/100542
                # https://gist.github.com/walkoncross/c86122ecd28e0187280def8640da5638
                # pbone.matrix = pbone.parent.matrix * pbone.parent.bone.matrix_local.inverted() * pbone.bone.matrix_local * pbone.matrix_basis
                # pbone.matrix = pbone.matrix_channel * pbone.bone.matrix_local
                # matrix_local = pbone.matrix @ pbone.matrix_channel.inverted()
                world_pos = (armature_obj.matrix_world @ pbone.matrix).to_translation()
                bone_rot = pbone.matrix.to_quaternion().normalized()
                world_rot = armature_obj.matrix_world.to_quaternion() @ bone_rot

                # matrix_local = pbone.parent.bone.matrix_local.inverted() @ pbone.matrix  #  substract parent's matrix_local in world space
                # body_pos = armature_obj.matrix_world.to_scale() * matrix_local.to_translation()  # apply the matrix_world scaling to the translation
                # body_pos = ( armature_obj.matrix_world.to_quaternion().inverted().normalized().to_matrix().to_4x4() @ (armature_obj.matrix_world @ matrix_local) ).to_translation()
                # body_quat = matrix_local.to_quaternion().normalized()

                # For non-root bones, get world position and use pose bone rotation
                # world_pos = armature_obj.matrix_world @ pbone.head
                # bone_rot = pbone.rotation_quaternion.normalized()
                # Convert local rotation to world space
                # world_rot = armature_obj.matrix_world.to_quaternion() @ bone_rot
                data.mocap_pos[target_mid] = world_pos - root_offset[0]
                data.mocap_quat[target_mid] = world_rot @ root_offset[1]

        # Update task targets with full SE3 poses
        for task, task_mid in zip(target_tasks, target_mids):
            task.set_target(mink.SE3.from_mocap_id(data, task_mid))

        # Solve IK
        for iter in range(max_iters):
            vel = mink.solve_ik(
                configuration, tasks, ctrl_dt, solver,
                damping=1e-3,
                limits=limits,
            )
            configuration.integrate_inplace(vel, ctrl_dt)
            if np.abs(vel).max() * ctrl_dt < step_tol:  # IK optimum reached (residual stays)
                break

            # Check convergence
            pos_achieved = True
            ori_achieved = True
            for task in tasks[:-1]:  # Exclude kinetic energy task
                err = task.compute_error(configuration)
                pos_achieved &= bool(np.linalg.norm(err[:3]) <= pos_threshold)
                ori_achieved &= bool(np.linalg.norm(err[3:]) <= ori_threshold)
                if pos_achieved and ori_achieved:
                    logging.debug(f'{frame_id} {task.frame_name} converged in {iter} iter with error {err}')
            if pos_achieved and ori_achieved:
                break
        logging.debug(f'{frame_id}/{end_frame}')  # print frame_id without newline

        if first_frame > 4:
            if viewer:
                while paused:
                    time.sleep(0.1)

            # Update visualization
            mujoco.mj_camlight(model, data)
            mujoco.mj_fwdPosition(model, data)
            mujoco.mj_sensorPos(model, data)
            # mujoco.mj_fwdVelocity(model, data)  # T
            # mujoco.mj_forward(model, data)  # This computes qvel from qpos
            # mujoco.mj_step(model, data)  # This computes qvel from qpos
            # _qvel = data.qvel.copy()

            # Compute velocity considering quaternion differences properly
            _qvel = np.zeros_like(data.qvel)
            if prev_qpos is not None:
                qpos_diff = data.qpos.copy() - prev_qpos
                # Process each joint to handle quaternions properly
                for joint_id in range(model.njnt):
                    joint_name = model.joint(joint_id).name
                    qpos_start, qpos_end = joint_to_qpos_index(model, joint_name)
                    qvel_start, qvel_end = joint_to_qvel_index(model, joint_name)
                    if model.jnt_type[joint_id] == mujoco.mjtJoint.mjJNT_FREE:
                        # Handle translation (first 3 elements)
                        _qvel[qvel_start:qvel_start+3] = qpos_diff[qpos_start:qpos_start+3] / ctrl_dt
                        # Handle quaternion (last 4 elements) - use mujoco.mju_subQuat
                        old_quat = prev_qpos[qpos_start+3:qpos_start+7]
                        new_quat = data.qpos[qpos_start+3:qpos_start+7]
                        quat_diff = np.zeros(3)
                        mujoco.mju_subQuat(quat_diff, new_quat, old_quat)
                        _qvel[qvel_start+3:qvel_start+6] = quat_diff / ctrl_dt

                    elif model.jnt_type[joint_id] == mujoco.mjtJoint.mjJNT_BALL:
                        # Handle ball joint quaternion
                        old_quat = prev_qpos[qpos_start:qpos_end]
                        new_quat = data.qpos[qpos_start:qpos_end]
                        quat_diff = np.zeros(3)
                        mujoco.mju_subQuat(quat_diff, new_quat, old_quat)
                        _qvel[qvel_start:qvel_end] = quat_diff / ctrl_dt

                    else:  # HINGE or SLIDE joints
                        _qvel[qvel_start:qvel_end] = qpos_diff[qpos_start:qpos_end] / ctrl_dt

            # print('frame_id', frame_id)
            # print('data.qvel', data.qvel)
            # print('_qvel', _qvel)
            # print('data.qvel - _qvel', data.qvel - _qvel)
            prev_qpos = data.qpos.copy()

            # Visualize root velocity as an arrow using perturb force
            root_velocity = _qvel[0:3]  # Get root linear velocity
            root_angular_velocity = _qvel[3:6]  # Get root angular velocity
            root_position = data.qpos.copy()[0:3]  # Get root position

            rgba_linear = np.array([0.2, 0.6, 0.2, 0.3])
            radius = 0.02
            scl = 1.0
            arrow_from = root_position + np.array([0.0, 0.2, 0.2])  # offset arrow from root
            arrow_to = arrow_from + root_velocity * scl
            angular_speed = np.linalg.norm(root_angular_velocity)
            if viewer:
                viewer.user_scn.ngeom = 0

                # Linear velocity arrow
                viewer.user_scn.ngeom += 1
                viewer.user_scn.geoms[viewer.user_scn.ngeom - 1].category = mujoco.mjtCatBit.mjCAT_DECOR
                mujoco.mjv_initGeom(
                    geom=viewer.user_scn.geoms[viewer.user_scn.ngeom - 1],
                    type=mujoco.mjtGeom.mjGEOM_ARROW.value,
                    size=np.zeros(3),
                    pos=np.zeros(3),
                    mat=np.zeros(9),
                    rgba=np.asarray(rgba_linear).astype(np.float32),
                )
                mujoco.mjv_connector(
                    geom=viewer.user_scn.geoms[viewer.user_scn.ngeom - 1],
                    type=mujoco.mjtGeom.mjGEOM_ARROW.value,
                    width=radius,
                    from_=arrow_from,
                    to=arrow_to,
                )

                # Angular velocity arrow
                if angular_speed > 1e-6:  # Only draw if there's meaningful rotation
                    viewer.user_scn.ngeom += 1
                    viewer.user_scn.geoms[viewer.user_scn.ngeom - 1].category = mujoco.mjtCatBit.mjCAT_DECOR
                    rgba_angular = np.array([0.6, 0.2, 0.2, 0.3])  # Red for angular velocity
                    # Normalize the angular velocity vector to get rotation axis
                    rotation_axis = root_angular_velocity / angular_speed
                    # Arrow length proportional to angular speed
                    angular_scl = 0.5  # Scale factor for angular velocity visualization
                    angular_arrow_from = root_position + np.array([0.0, 0.2, 0.2])  # offset arrow from root
                    angular_arrow_to = angular_arrow_from + rotation_axis * angular_speed * angular_scl
                    mujoco.mjv_initGeom(
                        geom=viewer.user_scn.geoms[viewer.user_scn.ngeom - 1],
                        type=mujoco.mjtGeom.mjGEOM_ARROW.value,
                        size=np.zeros(3),
                        pos=np.zeros(3),
                        mat=np.zeros(9),
                        rgba=np.asarray(rgba_angular).astype(np.float32),
                    )
                    mujoco.mjv_connector(
                        geom=viewer.user_scn.geoms[viewer.user_scn.ngeom - 1],
                        type=mujoco.mjtGeom.mjGEOM_ARROW.value,
                        width=radius,
                        from_=angular_arrow_from,
                        to=angular_arrow_to,
                    )
            renderer.update_scene(data, camera="track", scene_option=scene_option)
            # Linear velocity arrow in renderer
            renderer.scene.ngeom += 1
            renderer.scene.geoms[renderer.scene.ngeom - 1].category = mujoco.mjtCatBit.mjCAT_DECOR
            mujoco.mjv_initGeom(
                geom=renderer.scene.geoms[renderer.scene.ngeom - 1],
                type=mujoco.mjtGeom.mjGEOM_ARROW.value,
                size=np.zeros(3),
                pos=np.zeros(3),
                mat=np.zeros(9),
                rgba=np.asarray(rgba_linear).astype(np.float32),
            )
            mujoco.mjv_connector(
                geom=renderer.scene.geoms[renderer.scene.ngeom - 1],
                type=mujoco.mjtGeom.mjGEOM_ARROW.value,
                width=radius,
                from_=arrow_from,
                to=arrow_to,
            )

            # Angular velocity arrow in renderer
            if angular_speed > 1e-6:
                renderer.scene.ngeom += 1
                renderer.scene.geoms[renderer.scene.ngeom - 1].category = mujoco.mjtCatBit.mjCAT_DECOR
                rgba_angular = np.array([0.6, 0.2, 0.2, 0.3])  # Red for angular velocity
                # Normalize the angular velocity vector to get rotation axis
                rotation_axis = root_angular_velocity / angular_speed
                # Arrow length proportional to angular speed
                angular_scl = 0.5  # Scale factor for angular velocity visualization
                angular_arrow_from = root_position + np.array([0.0, 0.2, 0.2])  # offset arrow from root
                angular_arrow_to = angular_arrow_from + rotation_axis * angular_speed * angular_scl
                mujoco.mjv_initGeom(
                    geom=renderer.scene.geoms[renderer.scene.ngeom - 1],
                    type=mujoco.mjtGeom.mjGEOM_ARROW.value,
                    size=np.zeros(3),
                    pos=np.zeros(3),
                    mat=np.zeros(9),
                    rgba=np.asarray(rgba_angular).astype(np.float32),
                )
                mujoco.mjv_connector(
                    geom=renderer.scene.geoms[renderer.scene.ngeom - 1],
                    type=mujoco.mjtGeom.mjGEOM_ARROW.value,
                    width=radius,
                    from_=angular_arrow_from,
                    to=angular_arrow_to,
                )

            if viewer:
                viewer.sync()

            img = renderer.render()
            frames.append(img)

            # Store the resulting configuration
            keyframes.append((frame_id-4, data.qpos.copy(), _qvel, data.mocap_pos.copy(), data.mocap_quat.copy()))  # data.qpos == configuration.q

    # Set first keyframe qvel that is zero to second keyframe qvel
    keyframes[0] = (keyframes[0][0], keyframes[0][1], keyframes[1][2].copy(), keyframes[0][3], keyframes[0][4])

    # Analyze animation ROM and set joint limits accordingly
    # joint_qpos_values = {i: [] for i in range(model.nq)}
    # for i in range(model.nq):  # Include model's initial qpos0 as a reference frame
    #     joint_qpos_values[i].append(model.qpos0[i])
    # for frame_id, qpos, qvel, mocap_pos, mocap_quat in keyframes:
    #     for i in range(model.nq):
    #         joint_qpos_values[i].append(qpos[i])
    # joint_roms = {}
    # for i in range(model.njnt):
    #     joint_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
    #     if joint_name:
    #         start_idx, end_idx = joint_to_qpos_index(model, joint_name)
    #         for qpos_idx in range(start_idx, end_idx):  # For each qpos dimension of this joint
    #             values = joint_qpos_values[qpos_idx]
    #             if len(values) > 0:
    #                 min_val = np.min(values)
    #                 max_val = np.max(values)
    #                 margin = 0.5 * (max_val - min_val) if max_val > min_val else 20  # Add 50% margin to the observed range
    #                 joint_roms[joint_name] = (math.degrees(min_val - margin), math.degrees(max_val + margin))

    # tree = lxml.etree.parse(xml_path)
    # root = tree.getroot()
    # for joint_elem in root.iter('joint'):
    #     joint_name = joint_elem.get('name')
    #     if joint_name in joint_roms:
    #         min_val, max_val = joint_roms[joint_name]
    #         old_range = joint_elem.get('range').split(' ')
    #         if float(old_range[0]) > min_val:  # Keep old range if it's wider
    #             min_val = float(old_range[0])
    #         if float(old_range[1]) < max_val:  # Keep old range if it's wider
    #             max_val = float(old_range[1])
    #         joint_elem.set('range', f'{min_val:.6f} {max_val:.6f}')
    #         logging.debug(f'ROM joint {joint_name} [{old_range[0]}, {old_range[1]}]->[{min_val:.3f}, {max_val:.3f}]')
    # tree.write(xml_path, encoding='utf-8', xml_declaration=True)
    # logging.debug(f'Updated joint limits in {xml_path}')

    # Set T-pose qpos for all joints
    tpose_qpos = model.qpos0.copy()
    # tpose_qpos[3:7] = keyframes[0][1][3:7]  # set root rotation to the first frame

    # Set A-pose qpos for shoulder joints
    apose_qpos = tpose_qpos.copy()
    for i in range(model.njnt):
        joint_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
        if 'z' in joint_name.lower() and (('arm' in joint_name.lower() and 'fore' not in joint_name.lower()) or 'humerus' in joint_name.lower()):
            start_idx = joint_to_qpos_index(model, joint_name)[0]
            if 'left' in joint_name.lower():
                apose_qpos[start_idx] = 1.3
            elif 'right' in joint_name.lower():
                apose_qpos[start_idx] = -1.3

    # Update XML with new keyframes
    with open(xml_path, 'r') as f:
        xml_lines = f.readlines()

    # Add keyframe section before </mujoco>
    new_keyframes = ['  <keyframe>\n']

    first_frame_id = keyframes[0][0]
    for frame_id, qpos, qvel, mocap_pos, mocap_quat in keyframes:
        _frame_id = frame_id - first_frame_id
        frame_time = _frame_id * timestep
        qpos_str = ' '.join([f'{q:.4f}' for q in qpos])
        qvel_str = ' '.join([f'{q:.4f}' for q in qvel])
        ctrl_str = ' '.join([f'{q:.4f}' for q in qpos[7:]])
        mpos_str = ' '.join([f'{q:.4f}' for q in mocap_pos.flatten()])
        mquat_str = ' '.join([f'{q:.4f}' for q in mocap_quat.flatten()])
        new_keyframes.append(f'    <key name="frame_{_frame_id}" time="{frame_time:.4f}" qpos="{qpos_str}" qvel="{qvel_str}" ctrl="{ctrl_str}" mpos="{mpos_str}" mquat="{mquat_str}"/>\n')

    # Loop animation
    final_frame_id = keyframes[-1][0] - first_frame_id
    final_qpos = keyframes[-1][1].copy()
    for frame_id, qpos, qvel, mocap_pos, mocap_quat in keyframes:
        # Copy: `keyframes` is written to the CSV below; offsetting in place used to
        # shift every CSV row by +final y (and the last row by 2x).
        qpos, mocap_pos = qpos.copy(), mocap_pos.copy()
        # print(f'frame_id: {frame_id}, final_frame_id: {final_frame_id}')
        _frame_id = frame_id - first_frame_id + 1
        # print(f'_frame_id = frame_id - first_frame_id + 1: {_frame_id}')
        _frame_id = _frame_id + final_frame_id
        # print(f'_frame_id = _frame_id + final_frame_id: {_frame_id}')
        qpos[1] += final_qpos[1]  # y-axis translation offset
        mocap_pos[:, 1] += final_qpos[1]  # y-axis translation offset
        frame_time = _frame_id * timestep
        qpos_str = ' '.join([f'{q:.4f}' for q in qpos])
        qvel_str = ' '.join([f'{q:.4f}' for q in qvel])
        ctrl_str = ' '.join([f'{q:.4f}' for q in qpos[7:]])
        mpos_str = ' '.join([f'{q:.4f}' for q in mocap_pos.flatten()])
        mquat_str = ' '.join([f'{q:.4f}' for q in mocap_quat.flatten()])
        new_keyframes.append(f'    <key name="frame_{_frame_id}" time="{frame_time:.4f}" qpos="{qpos_str}" qvel="{qvel_str}" ctrl="{ctrl_str}" mpos="{mpos_str}" mquat="{mquat_str}"/>\n')

    # Add T-pose keyframe with zero qpos and ctrl
    qpos_str = ' '.join([f'{q:.4f}' for q in tpose_qpos])
    ctrl_str = ' '.join([f'{q:.4f}' for q in tpose_qpos[7:]])
    new_keyframes.append(f'    <key name="T-pose" qpos="{qpos_str}" ctrl="{ctrl_str}"/>\n')

    # Add A-pose keyframe with qpos and ctrl for shoulder
    qpos_str = ' '.join([f'{q:.4f}' for q in apose_qpos])
    ctrl_str = ' '.join([f'{q:.4f}' for q in apose_qpos[7:]])
    new_keyframes.append(f'    <key name="A-pose" qpos="{qpos_str}" ctrl="{ctrl_str}"/>\n')

    # Insert keyframe section before </mujoco>
    new_keyframes.append('  </keyframe>\n')
    for i in range(len(xml_lines)-1, -1, -1):
        if '</mujoco>' in xml_lines[i]:
            xml_lines[i:i] = new_keyframes
            break

    # Write updated XML
    with open(xml_path, 'w') as f:
        f.writelines(xml_lines)
    logging.debug(f'Added keyframes to {xml_path}')

    # Save keyframes to CSV file using pandas
    csv_path = os.path.splitext(xml_path)[0] + '.csv'
    total_frames = len(keyframes)

    # Prepare data dictionary
    data = {
        'frame': [frame_id for frame_id, _, _, _, _ in keyframes],
        'time': [frame_id * timestep for frame_id, _, _, _, _ in keyframes],
        'phase': [idx / (total_frames - 1) if total_frames > 1 else 0 for idx in range(total_frames)]
    }
    # Add qpos and qvel columns
    # Create a mapping of joint indices to joint names
    qpos_joint_names, qvel_joint_names = {}, {}
    for i in range(model.njnt):
        joint_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
        if joint_name:
            start_idx, end_idx = joint_to_qpos_index(model, joint_name)
            if end_idx-start_idx > 6:  # freejoint
                for j, name in zip(range(start_idx, end_idx), ['x', 'y', 'z', 'rw', 'rx', 'ry', 'rz']):
                    qpos_joint_names[j] = f"pos_{joint_name}_{name}"
                    data[qpos_joint_names[j]] = [keyframe[1][j] for keyframe in keyframes]
            else:
                qpos_joint_names[start_idx] = f"pos_{joint_name}"
                data[qpos_joint_names[start_idx]] = [keyframe[1][start_idx] for keyframe in keyframes]
    for i in range(model.njnt):
        joint_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
        if joint_name:
            start_idx, end_idx = joint_to_qvel_index(model, joint_name)
            if end_idx-start_idx > 5:  # freejoint
                for j, name in zip(range(start_idx, end_idx), ['x', 'y', 'z', 'rx', 'ry', 'rz']):
                    qvel_joint_names[j] = f"vel_{joint_name}_{name}"
                    data[qvel_joint_names[j]] = [keyframe[2][j] for keyframe in keyframes]
            else:
                qvel_joint_names[start_idx] = f"vel_{joint_name}"
                data[qvel_joint_names[start_idx]] = [keyframe[2][start_idx] for keyframe in keyframes]

    # Create DataFrame and save to CSV
    df = pd.DataFrame(data)
    df.to_csv(csv_path, index=False, float_format='%.6f')
    logging.info(f'Saved keyframes to CSV using pandas: {csv_path}')

    # Render and save video
    output_dir = os.path.dirname(csv_path)
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    mp4_path = os.path.splitext(csv_path)[0] + '.mp4'
    fps_video = round(1.0 / timestep)
    media.write_video(mp4_path, frames, fps=fps_video, qp=26)  # crf=26
    logging.info(f'Saved video to {mp4_path} at {fps_video} fps')

    # Save as GIF
    # gif_path = os.path.splitext(csv_path)[0] + '.gif'
    # dt = fps_video // 30  # 30 fps for GIF
    # media.write_video(gif_path, frames[::dt], fps=fps_video/dt, codec='gif')


def fbx_to_qpos(
        fbx_animation_path, mjcf_path,
        keep_joint_names, exclude_joint_names,
        target_body_names, exclude_target_body_names,
        fbx_tpose_path=None,
        global_scale=1.0,
        viewer=False,
        fix_stiffness=True,
        world_frame=False,
        props=None,
        toe_joint=False,
    ):
    """Loads an FBX file and converts it to Mujoco XML with Mink IK.

    Args:
        fbx_animation_path: str, path to the FBX file
        mjcf_path: str, path to save the XML file
        keep_joint_names: list, joint name patterns to include in the XML
        exclude_joint_names: list, joint name patterns to exclude from the XML
        target_body_names: list, bone name patterns to include as mink targets
        exclude_target_body_names: list, bone name patterns to exclude from mink targets
        fbx_tpose_path: str, path to the FBX T-pose file
        global_scale: float, scale factor for the model
        viewer: bool, if True open a Mujoco viewer to visualize the animation live
        fix_stiffness: bool, if True apply P6 stiffness fix after XML generation
        world_frame: bool, keep mocap world coordinates (see animation_to_qpos_with_mink)
        props: list of props MJCF files (e.g. stairs) added to the scene, see props_geoms_xml()
        toe_joint: toe hinge + colliding toe box (see create_mujoco_xml)
    """
    # Clear existing scene
    bpy.ops.object.mode_set(mode='OBJECT')  # First ensure we're in object mode
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=False)
    bpy.ops.outliner.orphans_purge()

    if fbx_tpose_path:
        assert os.path.exists(fbx_tpose_path), f'File not found: {fbx_tpose_path}'
        logging.info(f'Loading T-pose {fbx_tpose_path} with global_scale {global_scale}')
        fbx_path = fbx_tpose_path
    else:
        assert os.path.exists(fbx_animation_path), f'File not found: {fbx_animation_path}'
        fbx_path = fbx_animation_path

    bpy.ops.import_scene.fbx(
        filepath=fbx_path,
        use_anim=True,
        global_scale=global_scale,
        use_prepost_rot=True,  # Use Pre/Post Rotation
        automatic_bone_orientation=True,  # Automatic bone orientation
        # primary_bone_axis='Z',
        # secondary_bone_axis='X'
    )

    # Get armature
    assert len(bpy.data.armatures) > 0, 'No armature found'
    assert len(bpy.data.armatures) == 1, 'Found more than one armature'
    # if len(bpy.data.armatures) > 1:
    #     logging.warning('WARNING: Found more than one armature, using the second one')
    armature_obj = bpy.data.objects[bpy.data.armatures[0].name]
    tpose_armature_name = armature_obj.name
    logging.info(f'Found T-pose armature: {tpose_armature_name}')

    # Compute armature height from bounding box
    bpy.context.view_layer.objects.active = armature_obj
    bpy.ops.object.mode_set(mode='OBJECT')
    bbox_corners = [armature_obj.matrix_world @ mathutils.Vector(corner) for corner in armature_obj.bound_box]
    min_z = min(corner.z for corner in bbox_corners)
    max_z = max(corner.z for corner in bbox_corners)
    armature_height = max_z - min_z
    logging.debug(f'Armature height: {armature_height:.3f} meters (with global_scale: {global_scale})')
    assert armature_height > 0.6, f'Armature height is too small: {armature_height:.3f} meters (with global_scale: {global_scale})'
    assert armature_height < 2.1, f'Armature height is too big: {armature_height:.3f} meters (with global_scale: {global_scale})'

    fps = bpy.context.scene.render.fps
    timestep = round(1.0 / fps, 3)
    fps_interpolated = round(1 / timestep)
    logging.info(f'FBX original fps: {fps}, interpolated fps: {fps_interpolated}, timestep: {timestep:.4f}')

    # Create Mujoco XML with mocap bodies
    xml_path = create_mujoco_xml(
        armature_obj, mjcf_path,
        keep_joint_names, exclude_joint_names,
        target_body_names, exclude_target_body_names,
        timestep, props=props, toe_joint=toe_joint,
    )

    # Apply P6 stiffness fix: cap passive stiffness at 0.1*kp for joints where
    # stiffness > 0.5*kp. Without this, passive springs dominate actuators and
    # the RL policy has minimal control. This is the single biggest quality fix
    # (+4.8% imPos across all envs).
    if fix_stiffness:
        try:
            from mjcf_tools.mjcf_identification import apply_fix_stiffness
        except ImportError:
            from mjcf_identification import apply_fix_stiffness
        _, n_fixed = apply_fix_stiffness(xml_path)
        logging.info(f'P6 stiffness fix: {n_fixed} joints fixed in {xml_path}')

    if fbx_tpose_path:
        logging.debug('Loading animation', fbx_animation_path, 'with global_scale', global_scale)
        # Clear existing scene
        bpy.ops.object.mode_set(mode='OBJECT')  # First ensure we're in object mode
        bpy.ops.object.select_all(action='SELECT')
        bpy.ops.object.delete(use_global=False)
        bpy.ops.outliner.orphans_purge()
        bpy.ops.import_scene.fbx(
            filepath=fbx_animation_path,
            use_anim=True,
            global_scale=global_scale,
            use_prepost_rot=True,  # Use Pre/Post Rotation
            automatic_bone_orientation=True,  # Automatic bone orientation
            # primary_bone_axis='Z',
            # secondary_bone_axis='X'
        )
        armature_obj = bpy.data.objects[bpy.data.armatures[0].name]
        assert armature_obj.name == tpose_armature_name, f'Animation armature name {armature_obj.name} does not match T-pose armature name {tpose_armature_name}'
        logging.info(f'Found animation armature: {armature_obj.name}')

    if armature_obj.animation_data:
        logging.debug('Found animation data, converting FBX animation to qpos')
        # Find animation start frame and end frame
        if armature_obj.animation_data.action:
            action = armature_obj.animation_data.action
            frame_range = action.frame_range
            logging.info(f'Found animation action: {action.name} from frame {frame_range[0]} to {frame_range[1]}')
        else:
            logging.warning(f'No animation action found in {fbx_animation_path}')
            return

        # Check for keyframes in the action to find the actual animation start
        start_frame, end_frame = None, None
        if action and action.fcurves:
            keyframe_frames = set()
            for fcurve in action.fcurves:
                for keyframe in fcurve.keyframe_points:
                    keyframe_frames.add(int(keyframe.co[0]))
            if keyframe_frames:
                start_frame = min(keyframe_frames)
                end_frame = max(keyframe_frames)
                assert start_frame == int(frame_range[0]) and end_frame == int(frame_range[1]), f'Keyframes {start_frame} to {end_frame} do not match action frame range {frame_range[0]} to {frame_range[1]}'
                logging.debug(f'Found keyframes from frame {start_frame} to {end_frame}')
            else:
                logging.warning(f'No keyframes found in {action.name}')

        if start_frame is None or end_frame is None:
            logging.warning(f'No keyframes found, using action frame range: {frame_range[0]} to {frame_range[1]}')
            root_bone_location = armature_obj.pose.bones[0].location.copy()
            start_frame = int(frame_range[0])
            end_frame = int(frame_range[1])
            for frame_id in range(start_frame, end_frame):
                bpy.context.scene.frame_set(frame_id)  # Set frame in Blender
                if (armature_obj.pose.bones[0].location - root_bone_location).length > 1e-3:
                    start_frame = frame_id
                    logging.debug(f'Found start frame: {start_frame}')
                    break
            for frame_id in range(start_frame, end_frame):
                bpy.context.scene.frame_set(frame_id)  # Set frame in Blender
                if (armature_obj.pose.bones[0].location - root_bone_location).length == 0.0:
                    end_frame = frame_id
                    logging.debug(f'Found end frame: {end_frame}')
                    break
                root_bone_location = armature_obj.pose.bones[0].location.copy()
            logging.debug(f'Found root animation with start_frame: {start_frame}, end_frame: {end_frame}')
            assert end_frame - start_frame > 0, f'End frame {end_frame} - start frame {start_frame} = {end_frame - start_frame} <= 0'
        assert end_frame - start_frame > 10, f'End frame {end_frame} - start frame {start_frame} = {end_frame - start_frame} <= 10'

        # Analyze animation ROM and set joint limits accordingly
        # TODO:: fix ROM analysis with Blender joint ranges, probably missing a world space transform
        rom_dict = {}
        for frame_id in tqdm.tqdm(range(start_frame, end_frame), desc="Analyzing ROM"):
            bpy.context.scene.frame_set(frame_id)
            for pbone in armature_obj.pose.bones:  # Iterate through all pose bones to track their rotation ranges
                bone_name = pbone.name.replace(':', '.')
                # Skip bones without joints or excluded bones
                if not any(x in bone_name.lower() for x in keep_joint_names) or any(x in bone_name.lower() for x in exclude_joint_names):
                    continue
                euler = pbone.rotation_quaternion.to_euler('XYZ')  # Get euler angles for this frame

                scale_factor = 1.0  # 3.0
                if bone_name not in rom_dict:  # Initialize ROM tracking for this bone if not exists
                    rom_dict[bone_name] = {
                        'x': [math.degrees(euler.x) * scale_factor, math.degrees(euler.x) * scale_factor],
                        'y': [math.degrees(euler.y) * scale_factor, math.degrees(euler.y) * scale_factor],
                        'z': [math.degrees(euler.z) * scale_factor, math.degrees(euler.z) * scale_factor]
                    }
                else:
                    # Update min/max for each axis
                    rom_dict[bone_name]['x'][0] = min(rom_dict[bone_name]['x'][0], math.degrees(euler.x) * scale_factor)
                    rom_dict[bone_name]['x'][1] = max(rom_dict[bone_name]['x'][1], math.degrees(euler.x) * scale_factor)
                    rom_dict[bone_name]['y'][0] = min(rom_dict[bone_name]['y'][0], math.degrees(euler.y) * scale_factor)
                    rom_dict[bone_name]['y'][1] = max(rom_dict[bone_name]['y'][1], math.degrees(euler.y) * scale_factor)
                    rom_dict[bone_name]['z'][0] = min(rom_dict[bone_name]['z'][0], math.degrees(euler.z) * scale_factor)
                    rom_dict[bone_name]['z'][1] = max(rom_dict[bone_name]['z'][1], math.degrees(euler.z) * scale_factor)

        # Print ROM analysis results
        logging.debug("FBX ROM analysis in degrees (scaled by", scale_factor, "):")
        for bone_name, ranges in rom_dict.items():
            logging.debug(f"{bone_name}: X[{ranges['x'][0]:.1f},{ranges['x'][1]:.1f}] "
                    f"Y[{ranges['y'][0]:.1f},{ranges['y'][1]:.1f}] "
                    f"Z[{ranges['z'][0]:.1f},{ranges['z'][1]:.1f}]")
        # Update joint ranges in XML based on ROM analysis  # TODO: WIP blender joint ranges
        # with open(xml_path, 'r') as f:
        #     xml_content = f.read()
        # tree = lxml.etree.parse(xml_path)
        # root = lxml.etree.fromstring(xml_content)
        # joints_updated = 0
        # for joint in root.iter('joint'):
        #     joint_name = joint.get('name')
        #     if joint_name:
        #         # Extract the base bone name and axis from joint name
        #         # Joint names typically follow pattern: "bone_name_x", "bone_name_y", "bone_name_z"
        #         base_name = None
        #         axis_key = None
        #         if joint_name.endswith('_x'):
        #             base_name = joint_name[:-2]
        #             axis_key = 'x'
        #         elif joint_name.endswith('_y'):
        #             base_name = joint_name[:-2]
        #             axis_key = 'y'
        #         elif joint_name.endswith('_z'):
        #             base_name = joint_name[:-2]
        #             axis_key = 'z'
        #         # Check if we have ROM data for this bone
        #         if base_name and axis_key and base_name in rom_dict:
        #             # Get ROM range for this axis
        #             min_deg, max_deg = rom_dict[base_name][axis_key]
        #             margin = (max_deg - min_deg) * 0.1  # Add 10% margin to the range
        #             min_deg -= margin
        #             max_deg += margin
        #             joint.set('range', f'{min_deg:.4f} {max_deg:.4f}')
        #             joints_updated += 1
        # tree = lxml.etree.ElementTree(root)
        # lxml.etree.indent(tree, space='  ')
        # tree.write(xml_path, encoding='utf-8', xml_declaration=True)
        # logging.debug(f'Updated {joints_updated} joint ranges in {xml_path} based on ROM analysis')

        # Store original animation settings
        original_frame_rate = bpy.context.scene.render.fps

        # Create time remap keyframes to resample the animation
        if fps_interpolated != original_frame_rate:
            # For good interpolation, set all keyframes to Bezier interpolation
            for obj in bpy.data.objects:
                if obj.animation_data and obj.animation_data.action:
                    for fcurve in obj.animation_data.action.fcurves:
                        for keyframe in fcurve.keyframe_points:
                            keyframe.interpolation = 'BEZIER'
                        fcurve.update()
            bpy.context.view_layer.update()

            # Use Blender's time stretching to resample animation
            # Set the frame mapping to stretch from original frames to new frame count
            bpy.context.scene.render.frame_map_old = original_frame_rate
            bpy.context.scene.render.frame_map_new = fps_interpolated

            # Update scene frame settings
            # World-frame clips: ceil, not int. int() puts the first resampled frame before the
            # first mocap key (MM stairs: 517 -> mocap 496.3 < 497), a held pose, so CSV row 0 -> 1
            # moves 0.3 frame (0.1 m/s vs 0.8, K3 check). The walk datasets keep int() (a cyclic
            # clip, regenerated identically). frame_end: int() = floor stays inside the key range.
            first = start_frame * (fps_interpolated / original_frame_rate)
            bpy.context.scene.frame_start = math.ceil(first) if world_frame else int(first)
            bpy.context.scene.frame_end = int(end_frame * (fps_interpolated / original_frame_rate))
            bpy.context.scene.render.fps = fps_interpolated

            logging.info(f'Interpolated animation from {original_frame_rate}fps -> {fps_interpolated}fps')
            logging.info(f'Duration: {((end_frame - start_frame)/original_frame_rate):.3f}s -> {((bpy.context.scene.frame_end - bpy.context.scene.frame_start)/fps_interpolated):.3f}s')
            logging.info(f'start_frame: {start_frame}->{bpy.context.scene.frame_start}, end_frame: {end_frame}->{bpy.context.scene.frame_end}')

        time_start = time.time()
        animation_to_qpos_with_mink(
            xml_path, armature_obj,
            target_body_names, exclude_target_body_names,
            timestep, bpy.context.scene.frame_start, bpy.context.scene.frame_end,
            viewer=viewer, world_frame=world_frame,
        )
        logging.info(f'animation_to_qpos_with_mink done in {time.time() - time_start:.2f} seconds')


def create_cli_parser():
    """Create command line argument parser."""
    parser = argparse.ArgumentParser(
        description='Convert FBX animations to Mujoco XML with Mink IK',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Use default 3 hinge joints per bone with default file list
  python fbx2mj_mink.py

  # Process specific FBX animation file and custom scale
  python fbx2mj_mink.py --fbx-animation path/to/file.fbx --global-scale 0.056

  # Process specific T-pose FBX and animation file
  python fbx2mj_mink.py --fbx-tpose path/to/tpose.fbx --fbx-animation path/to/animation.fbx --global-scale 0.056

  # Process multiple FBX animation files
  python fbx2mj_mink.py --fbx-animation file1.fbx file2.fbx file3.fbx

  # Process all FBX animation files in a directory using glob
  python fbx2mj_mink.py --fbx-animation "datasets/**/*.fbx"

  # Process CMU animation files with specific scale
  python fbx2mj_mink.py --fbx-animation "datasets/cmu/*.fbx" --global-scale 0.056

Scale Handling:
  --global-scale:    Explicit scale factor (e.g., 0.056 for CMU data)
  Auto-detection:    Extracts scale from filename (e.g., "file_scale0.056.fbx")
  Default:           Uses 1.0 if no scale specified
        """
    )
    parser.add_argument(
        '--fbx-tpose',
        type=str,
        help='FBX T-pose file to process. If not provided, processes the default file list.'
    )
    parser.add_argument(
        '--fbx-animation',
        type=str,
        nargs='*',
        help='FBX file(s) to process. Can be a single file, multiple files, or glob patterns (e.g., "*.fbx" or "path/**/*.fbx"). If not provided, processes the default file list.'
    )
    parser.add_argument(
        '--global-scale',
        type=float,
        help='Global scale factor for the model. If not provided, attempts to extract from filename (e.g., "file_scale0.056.fbx") or defaults to 1.0.'
    )
    parser.add_argument(
        '--viewer',
        action='store_true',
        help='Open a Mujoco viewer to visualize the animation live.'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        help='Output directory for generated files (XML, CSV, MP4). Default: data/LL for an LL T-pose, else data/MM.'
    )
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Verbose logging.'
    )
    parser.add_argument(
        '--world-frame',
        action='store_true',
        help='Keep mocap world coordinates (no first-frame recentering), e.g. to line up with captured props like stairs.'
    )
    parser.add_argument(
        '--props',
        type=str,
        nargs='*',
        help='Props MJCF file(s) whose geoms are added to the scene. Implies --world-frame.'
    )
    parser.add_argument(
        '--toe-joint',
        action='store_true',
        help='Toe hinge + colliding toe box. Off: rigid non-colliding toe, as the walk datasets.'
    )
    parser.add_argument(
        '--no-fix-stiffness',
        action='store_true',
        help='Skip P6 stiffness fix post-processing (not recommended).'
    )
    return parser


if __name__ == "__main__":
    parser = create_cli_parser()
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Default file list: Artanim MM from animations
    mm_src = "animations/Runtime/MM"
    default_tpose_fbx = f"{mm_src}/20251029_T-Pose_MM.fbx"  # the only 20251029 T-pose in animations/Runtime/MM
    default_animation_fbx = [
        f"{mm_src}/20251001_WalkCycleNeutral_MM.fbx",
        f"{mm_src}/20251007_WalkCycleAngry_MM.fbx",
        f"{mm_src}/20251007_WalkCycleDrag_MM.fbx",
        f"{mm_src}/20251007_WalkCycleFashion_MM.fbx",
        f"{mm_src}/20251007_WalkCycleSad_MM.fbx",
        f"{mm_src}/20251023_WalkCycleHappy_MM.fbx",
        f"{mm_src}/20251023_WalkCycleRelaxed_MM.fbx",
        f"{mm_src}/20251023_WalkCycleWounded_MM.fbx",
    ]

    ## Other datasets (use via CLI --fbx-tpose / --fbx-animation):
    #
    # CMU AMP:
    #   python fbx2mj_mink.py --fbx-animation path/to/cmu/*.fbx --output-dir data/cmu
    #
    # Artanim LL (writes to data/LL, picked from the T-pose name):
    #   python fbx2mj_mink.py --fbx-tpose animations/Runtime/LL/20251022_T-Pose_LL.fbx \
    #     --fbx-animation "animations/Runtime/LL/2025*_WalkCycle*_LL.fbx"

    def expand_file_patterns(file_patterns):
        """Expand glob patterns and validate files."""
        expanded_files = []
        for pattern in file_patterns:
            if '*' in pattern or '?' in pattern:
                # Use glob to expand pattern
                matches = glob.glob(pattern, recursive=True)
                if matches:
                    expanded_files.extend(matches)
                else:
                    logging.warning(f"No files found matching pattern: {pattern}")
            else:
                # Regular file path
                expanded_files.append(pattern)
        return expanded_files

    def get_global_scale(fbx_path, cli_scale):
        """Get global scale from CLI arg, filename, or default."""
        if cli_scale is not None:
            return cli_scale
        elif 'scale' in fbx_path:
            try:
                return float(fbx_path.split('scale')[-1].split('.fbx')[0])
            except ValueError:
                logging.warning(f"Could not parse scale from filename: {fbx_path}")
                return 1.0
        else:
            return 1.0

    # Determine which files to process
    fbx_tpose_file = None
    if args.fbx_tpose:
        fbx_tpose_file = args.fbx_tpose
    elif default_tpose_fbx is not None:
        fbx_tpose_file = default_tpose_fbx
    if args.fbx_animation:
        fbx_animation_files = expand_file_patterns(args.fbx_animation)
    else:
        fbx_animation_files = default_animation_fbx

    # Default output: data/LL for an LL T-pose, data/MM otherwise (the trainers' motion paths)
    rig = 'LL' if fbx_tpose_file and fbx_tpose_file.endswith('_LL.fbx') else 'MM'
    output_dir = args.output_dir if args.output_dir else f'data/{rig}'
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    if fbx_tpose_file:
        logging.info(f"Using T-pose file: {fbx_tpose_file}")
    else:
        logging.warning("No T-pose file provided, will use animation file as T-pose")

    if args.global_scale is not None:
        logging.info(f"Using global scale: {args.global_scale}")

    for fbx_animation_path in fbx_animation_files:
        if not os.path.exists(fbx_animation_path):
            logging.warning(f"File not found: {fbx_animation_path}")
            continue

        fbx_basename = os.path.basename(fbx_animation_path).replace('.fbx', '_mink.xml')
        if output_dir:
            mjcf_path = os.path.join(output_dir, fbx_basename)
        else:
            mjcf_path = fbx_animation_path.replace('.fbx', '_mink.xml')
        global_scale = get_global_scale(fbx_animation_path, args.global_scale)

        logging.info(f"Processing animation: {fbx_animation_path} (scale: {global_scale})")
        fbx_to_qpos(
            fbx_animation_path, mjcf_path,
            keep_joint_names=['hip', 'head', 'spine', 'chest', 'thorax', 'neck', 'clavicle', 'shoulder', 'arm', 'hand', 'leg', 'foot', 'toe'],
            exclude_joint_names =[
                'end', 'eye',
                'finger', 'middle', 'pinky', 'ring', 'index', 'thumb',
            ],
            target_body_names=['hip', 'head', 'spine', 'chest', 'thorax', 'neck', 'clavicle', 'shoulder', 'arm', 'hand', 'leg', 'foot', 'toe'],  # 'hand'
            exclude_target_body_names=[
                'end', 'eye',
                'finger', 'middle', 'pinky', 'ring', 'index', 'thumb'
            ],
            fbx_tpose_path=fbx_tpose_file,
            global_scale = global_scale,
            viewer=args.viewer,
            fix_stiffness=not args.no_fix_stiffness,
            world_frame=args.world_frame or bool(args.props),  # props are world-fixed
            props=args.props,
            toe_joint=args.toe_joint,
        )
