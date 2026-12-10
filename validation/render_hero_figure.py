#!/usr/bin/env python3
"""Hero figure: skinned LL character progression under ONNX-driven control.

Renders 7 opaque snapshots of the deployed policy trajectory at 0.5s intervals
(0s, 0.5s, ..., 3s) along the walking direction, plus the same 7 snapshots of
the reference FBX motion as transparent ghosts.  Camera is a 3/4 front
perspective at ~2m height, sunset-warm sun light, white sky dome that
matches a white paper background.

Run:
  blender --background --python validation/render_hero_figure.py -- \
    --cpu  validation/deepmimic/results/<EXP>/Happy_CPU.csv \
    --ref  validation/deepmimic/results/<EXP>/Happy_REF.csv \
    -o paper/SIGGRAPH-techpaper-submission/figures/hero.jpg
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import sys
from pathlib import Path

import bpy
import mathutils

# Reuse bone mapping and coord conversions from the sagittal renderer.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_sagittal_skinned import (  # noqa: E402
    CSV_TO_BONE, BONE_TO_CSV, FBX_TPOSE, MJ_REST_POSE,
    _read_csv, _get_col, _get_csv_pos, _get_csv_quat,
    _bfs_bone_order, _load_mj_rest_quats, _compute_bone_offsets,
    _apply_pose, _has_valid_textures,
)

SNAPSHOT_TIMES = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
CTRL_DT = 0.032

LL_MODELS_DIR = Path(__file__).resolve().parent.parent / 'animations' / 'Runtime' / 'Models' / 'LL'


def _clear_scene():
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=True)
    for coll in (bpy.data.meshes, bpy.data.armatures,
                 bpy.data.materials, bpy.data.images, bpy.data.lights,
                 bpy.data.cameras, bpy.data.worlds):
        for block in list(coll):
            if block.users == 0:
                coll.remove(block)


def _import_character() -> tuple[bpy.types.Object, list[bpy.types.Object]]:
    """Import T-pose FBX and zero the armature transform.

    Uses the same flags as ``mjcf_tools/fbx2mj_mink.py`` — without them, Blender
    5.x picks a different bone basis and the rest orientations no longer match
    the MJCF. Then we zero the armature object's rotation/translation so that
    ``pb.bone.matrix_local`` IS the world-space rest orientation and matches
    the MJCF xquats exactly (verified: all 22 bones agree within 0.03°).

    With identity ``arm.matrix_world``, the offset formula
    ``target = csv @ inv(mj_rest) @ blender_rest`` simplifies (since
    blender_rest == mj_rest) to ``target = csv`` — the CSV quaternion is
    applied directly, no spurious 180°/90° flips.
    """
    bpy.ops.import_scene.fbx(
        filepath=str(FBX_TPOSE),
        use_prepost_rot=True,
        automatic_bone_orientation=True,
    )
    # Only the just-imported objects are selected — using bpy.data.objects
    # would also pick up every previously imported snapshot, which then makes
    # _assign_material cascade across all prior imports (and turn every CPU
    # PBR mesh into a ghost). Filter to selection to scope per-import.
    armature = None
    meshes = []
    for obj in bpy.context.selected_objects:
        if obj.type == 'ARMATURE':
            armature = obj
        elif obj.type == 'MESH':
            meshes.append(obj)
    if armature is None:
        raise RuntimeError('No armature found in FBX import (selection empty?)')
    # Zero the armature transform. FBX's forward-axis convention normally
    # injects a 180° Z flip into ``armature.matrix_world`` which then corrupts
    # the offset computation for every bone.
    armature.rotation_mode = 'QUATERNION'
    armature.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
    armature.rotation_euler = (0.0, 0.0, 0.0)
    armature.location = (0.0, 0.0, 0.0)
    armature.scale = (1.0, 1.0, 1.0)
    bpy.context.view_layer.update()
    return armature, meshes


def _make_solid_material(name: str = 'Solid') -> bpy.types.Material:
    """Fallback clay material if LL PBR textures cannot be located."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    bsdf = nt.nodes.new('ShaderNodeBsdfPrincipled')
    bsdf.inputs['Base Color'].default_value = (0.62, 0.58, 0.54, 1.0)
    bsdf.inputs['Roughness'].default_value = 0.55
    bsdf.inputs['Metallic'].default_value = 0.0
    bsdf.inputs['Subsurface Weight'].default_value = 0.12
    bsdf.inputs['Subsurface Radius'].default_value = (1.0, 0.25, 0.15)
    nt.links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])
    return mat


def _find_mat_id(material_name: str) -> str | None:
    """Return 'MAT01' / 'MAT02' / 'MAT03' if the FBX material slot matches one
    of the LL texture sets. Case-insensitive."""
    name_l = material_name.lower()
    for token in ('mat01', 'mat02', 'mat03'):
        if token in name_l:
            return token.upper()
    return None


def _build_ll_pbr_material(mat_id: str) -> bpy.types.Material:
    """Principled BSDF wired to LL's A/AO/M/N PNG set for the given MAT id."""
    name = f'LL_{mat_id}_PBR'
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    bsdf = nt.nodes.new('ShaderNodeBsdfPrincipled')
    nt.links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])

    def _load(filename: str, non_color: bool = False) -> bpy.types.ShaderNodeTexImage | None:
        path = LL_MODELS_DIR / filename
        if not path.exists():
            return None
        img = bpy.data.images.load(str(path), check_existing=True)
        if non_color:
            img.colorspace_settings.name = 'Non-Color'
        node = nt.nodes.new('ShaderNodeTexImage')
        node.image = img
        return node

    albedo = _load(f'Female_{mat_id}_A.png')
    ao     = _load(f'Female_{mat_id}_AO.png', non_color=True)
    metal  = _load(f'Female_{mat_id}_M.png',  non_color=True)
    normal = _load(f'Female_{mat_id}_N.png',  non_color=True)

    if albedo is not None:
        if ao is not None:
            mix = nt.nodes.new('ShaderNodeMix')
            mix.data_type = 'RGBA'
            mix.blend_type = 'MULTIPLY'
            mix.inputs['Factor'].default_value = 0.7
            nt.links.new(albedo.outputs['Color'], mix.inputs[6])   # A color
            nt.links.new(ao.outputs['Color'], mix.inputs[7])       # B color
            nt.links.new(mix.outputs[2], bsdf.inputs['Base Color'])  # Result RGBA
        else:
            nt.links.new(albedo.outputs['Color'], bsdf.inputs['Base Color'])

    if metal is not None:
        # LL's _M.png is a packed roughness/metallic map — use green channel as
        # roughness. Floor the roughness with a Map Range so the smoothest
        # texels still scatter (otherwise skin/clothes get a mirror-like
        # specular hit under the warm key light and burn out the highlights).
        sep = nt.nodes.new('ShaderNodeSeparateColor')
        nt.links.new(metal.outputs['Color'], sep.inputs['Color'])
        rough_floor = nt.nodes.new('ShaderNodeMapRange')
        rough_floor.inputs['From Min'].default_value = 0.0
        rough_floor.inputs['From Max'].default_value = 1.0
        rough_floor.inputs['To Min'].default_value = 0.55  # was 0 — kills specular blow-out
        rough_floor.inputs['To Max'].default_value = 1.0
        nt.links.new(sep.outputs['Green'], rough_floor.inputs['Value'])
        nt.links.new(rough_floor.outputs['Result'], bsdf.inputs['Roughness'])
        nt.links.new(sep.outputs['Red'], bsdf.inputs['Metallic'])
    else:
        bsdf.inputs['Roughness'].default_value = 0.7
        bsdf.inputs['Metallic'].default_value = 0.0

    # Knock down the dielectric specular intensity. Default is 0.5 (≈ IOR 1.5);
    # with the warm sun key light the LL skin/cloth maps were getting blown-out
    # cheek/forehead/sleeve highlights.
    if 'Specular IOR Level' in bsdf.inputs:
        bsdf.inputs['Specular IOR Level'].default_value = 0.25

    if normal is not None:
        nm = nt.nodes.new('ShaderNodeNormalMap')
        nm.inputs['Strength'].default_value = 0.8
        nt.links.new(normal.outputs['Color'], nm.inputs['Color'])
        nt.links.new(nm.outputs['Normal'], bsdf.inputs['Normal'])

    # Subtle subsurface for skin (MAT01 is typically the body/face slot).
    if mat_id == 'MAT01':
        bsdf.inputs['Subsurface Weight'].default_value = 0.12
        bsdf.inputs['Subsurface Radius'].default_value = (1.0, 0.25, 0.15)
    return mat


def _apply_ll_pbr(meshes: list[bpy.types.Object], fallback: bpy.types.Material):
    """Replace each mesh's material slot with an LL PBR material when the slot
    name matches MAT01/02/03, otherwise assign the clay fallback."""
    for mesh_obj in meshes:
        slots = list(mesh_obj.material_slots)
        if not slots:
            mesh_obj.data.materials.clear()
            mesh_obj.data.materials.append(fallback)
            continue
        for idx, slot in enumerate(slots):
            old_name = slot.material.name if slot.material else ''
            mat_id = _find_mat_id(old_name)
            if mat_id is not None:
                mesh_obj.material_slots[idx].material = _build_ll_pbr_material(mat_id)
            else:
                mesh_obj.material_slots[idx].material = fallback


def _make_ghost_material(name: str = 'Ghost', alpha: float = 0.10) -> bpy.types.Material:
    """Very transparent uniform-alpha ghost. Silhouette lines come from
    Freestyle (configured in _setup_render on the ghost collection)."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    if hasattr(mat, 'blend_method'):
        mat.blend_method = 'BLEND'
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    bsdf = nt.nodes.new('ShaderNodeBsdfPrincipled')
    bsdf.inputs['Base Color'].default_value = (0.35, 0.45, 0.65, 1.0)
    bsdf.inputs['Roughness'].default_value = 0.6
    bsdf.inputs['Metallic'].default_value = 0.0
    bsdf.inputs['Alpha'].default_value = alpha
    nt.links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])
    return mat


def _assign_material(meshes: list[bpy.types.Object], mat: bpy.types.Material):
    for m in meshes:
        m.data.materials.clear()
        m.data.materials.append(mat)


def _setup_world_white_sky():
    """Split sky via Light Path: camera rays see pitch-white, other rays keep
    the gentler warm-white lighting so floor shadows and contacts stay visible.
    """
    scene = bpy.context.scene
    world = bpy.data.worlds.new('WhiteSky')
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputWorld')

    bg_cam = nt.nodes.new('ShaderNodeBackground')
    bg_cam.inputs['Color'].default_value = (1.0, 1.0, 1.0, 1.0)
    bg_cam.inputs['Strength'].default_value = 1.0

    bg_light = nt.nodes.new('ShaderNodeBackground')
    bg_light.inputs['Color'].default_value = (1.0, 1.0, 1.0, 1.0)
    bg_light.inputs['Strength'].default_value = 0.9

    lp = nt.nodes.new('ShaderNodeLightPath')
    mix = nt.nodes.new('ShaderNodeMixShader')
    nt.links.new(lp.outputs['Is Camera Ray'], mix.inputs['Fac'])
    nt.links.new(bg_light.outputs['Background'], mix.inputs[1])
    nt.links.new(bg_cam.outputs['Background'], mix.inputs[2])
    nt.links.new(mix.outputs['Shader'], out.inputs['Surface'])


def _setup_sunset_sun(cam_pos: mathutils.Vector, target: mathutils.Vector):
    """Warm low-angle sun aligned with camera direction (front-lit procession)."""
    cam_dir = (target - cam_pos).copy()
    cam_dir.normalize()
    # Sun fires from behind the camera, toward the target, tilted down.
    # Rotation matrix axis from -Z direction: to_track_quat with 'Z' axis puts
    # light's -Z direction along cam_dir.
    light = bpy.data.lights.new('Sunset', 'SUN')
    light.energy = 1.8
    # Mildly warm casual sunlight (not sunset orange) so the scene reads
    # "outdoor day" without yellow cast. Energy reduced from 2.2 so the floor
    # grid and ground shadows remain visible on white paper.
    light.color = (1.0, 0.92, 0.82)
    light.angle = math.radians(2.5)
    obj = bpy.data.objects.new('Sunset', light)
    bpy.context.collection.objects.link(obj)
    # Place sun's aim direction in world: rotate so that Z-minus points along
    # cam_dir tilted down 30° from horizontal.
    # Sun fires from a bit to the camera side, tilted down for warm rim light
    aim = cam_dir.copy()
    # Skew 25° toward camera's +side to emphasize rim/directional warmth
    aim.x += 0.3
    aim.z = -0.55
    aim.normalize()
    obj.rotation_euler = (aim * -1).to_track_quat('Z', 'Y').to_euler()

    # Cool fill from the opposite side to carve silhouettes a little
    fill_l = bpy.data.lights.new('FillCool', 'SUN')
    fill_l.energy = 0.35
    fill_l.color = (0.86, 0.90, 0.97)
    fill_l.angle = math.radians(8.0)
    fill = bpy.data.objects.new('FillCool', fill_l)
    bpy.context.collection.objects.link(fill)
    aim_fill = -cam_dir.copy()
    aim_fill.z = -0.4
    aim_fill.normalize()
    fill.rotation_euler = (aim_fill * -1).to_track_quat('Z', 'Y').to_euler()


def _setup_floor(walk_length: float, center: mathutils.Vector | None = None):
    """Infinite-grid floor: a very large plane with a procedural grid line
    pattern whose opacity fades radially so the plane edge is never visible.

    Grid: every 0.5m thin line, every 1.0m slightly thicker line. Base color
    near-white, so the figure blends with the paper background away from the
    character; the grid only reads near the contact zone.
    """
    cx = float(center.x) if center is not None else 0.0
    cy = float(center.y) if center is not None else walk_length / 2
    bpy.ops.mesh.primitive_plane_add(size=400, location=(cx, cy, 0))
    floor = bpy.context.active_object
    floor.name = 'InfiniteGridFloor'

    mat = bpy.data.materials.new('InfiniteGrid')
    mat.use_nodes = True
    if hasattr(mat, 'blend_method'):
        mat.blend_method = 'BLEND'
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')

    # Shading: off-white base, darker lines at 0.5m (fine) and 1.0m (bold).
    tex_coord = nt.nodes.new('ShaderNodeTexCoord')
    # World space grid so it stays anchored as characters walk across it.
    # Fine grid frequency: 0.5m spacing → multiply coords by 2.
    mult_fine = nt.nodes.new('ShaderNodeVectorMath')
    mult_fine.operation = 'MULTIPLY'
    mult_fine.inputs[1].default_value = (2.0, 2.0, 2.0)
    nt.links.new(tex_coord.outputs['Object'], mult_fine.inputs[0])
    frac_fine = nt.nodes.new('ShaderNodeVectorMath')
    frac_fine.operation = 'FRACTION'
    nt.links.new(mult_fine.outputs['Vector'], frac_fine.inputs[0])
    sub_fine = nt.nodes.new('ShaderNodeVectorMath')
    sub_fine.operation = 'SUBTRACT'
    sub_fine.inputs[1].default_value = (0.5, 0.5, 0.0)
    nt.links.new(frac_fine.outputs['Vector'], sub_fine.inputs[0])
    abs_fine = nt.nodes.new('ShaderNodeVectorMath')
    abs_fine.operation = 'ABSOLUTE'
    nt.links.new(sub_fine.outputs['Vector'], abs_fine.inputs[0])
    sep_fine = nt.nodes.new('ShaderNodeSeparateXYZ')
    nt.links.new(abs_fine.outputs['Vector'], sep_fine.inputs[0])
    min_fine = nt.nodes.new('ShaderNodeMath')
    min_fine.operation = 'MINIMUM'
    nt.links.new(sep_fine.outputs['X'], min_fine.inputs[0])
    nt.links.new(sep_fine.outputs['Y'], min_fine.inputs[1])
    # mask_fine: 1.0 on line, 0.0 elsewhere. Line half-width ~0.015 in fraction
    # (after x2) → ~0.0075m wide physical line.
    step_fine = nt.nodes.new('ShaderNodeMath')
    step_fine.operation = 'LESS_THAN'
    step_fine.inputs[1].default_value = 0.015
    nt.links.new(min_fine.outputs['Value'], step_fine.inputs[0])

    # Bold grid at 1.0m.
    frac_bold = nt.nodes.new('ShaderNodeVectorMath')
    frac_bold.operation = 'FRACTION'
    nt.links.new(tex_coord.outputs['Object'], frac_bold.inputs[0])
    sub_bold = nt.nodes.new('ShaderNodeVectorMath')
    sub_bold.operation = 'SUBTRACT'
    sub_bold.inputs[1].default_value = (0.5, 0.5, 0.0)
    nt.links.new(frac_bold.outputs['Vector'], sub_bold.inputs[0])
    abs_bold = nt.nodes.new('ShaderNodeVectorMath')
    abs_bold.operation = 'ABSOLUTE'
    nt.links.new(sub_bold.outputs['Vector'], abs_bold.inputs[0])
    sep_bold = nt.nodes.new('ShaderNodeSeparateXYZ')
    nt.links.new(abs_bold.outputs['Vector'], sep_bold.inputs[0])
    min_bold = nt.nodes.new('ShaderNodeMath')
    min_bold.operation = 'MINIMUM'
    nt.links.new(sep_bold.outputs['X'], min_bold.inputs[0])
    nt.links.new(sep_bold.outputs['Y'], min_bold.inputs[1])
    step_bold = nt.nodes.new('ShaderNodeMath')
    step_bold.operation = 'LESS_THAN'
    step_bold.inputs[1].default_value = 0.012
    nt.links.new(min_bold.outputs['Value'], step_bold.inputs[0])

    # Combine fine (0.25 strength) + bold (0.9 strength) into a single line mask.
    fine_scaled = nt.nodes.new('ShaderNodeMath')
    fine_scaled.operation = 'MULTIPLY'
    fine_scaled.inputs[1].default_value = 0.25
    nt.links.new(step_fine.outputs['Value'], fine_scaled.inputs[0])
    bold_scaled = nt.nodes.new('ShaderNodeMath')
    bold_scaled.operation = 'MULTIPLY'
    bold_scaled.inputs[1].default_value = 0.90
    nt.links.new(step_bold.outputs['Value'], bold_scaled.inputs[0])
    line_mask = nt.nodes.new('ShaderNodeMath')
    line_mask.operation = 'MAXIMUM'
    nt.links.new(fine_scaled.outputs['Value'], line_mask.inputs[0])
    nt.links.new(bold_scaled.outputs['Value'], line_mask.inputs[1])

    # Radial fade: compute distance from (cx, cy) in world space, fade the
    # whole floor (and grid) to fully transparent past ~12m.
    geom = nt.nodes.new('ShaderNodeNewGeometry')
    offset_center = nt.nodes.new('ShaderNodeVectorMath')
    offset_center.operation = 'SUBTRACT'
    offset_center.inputs[1].default_value = (cx, cy, 0.0)
    nt.links.new(geom.outputs['Position'], offset_center.inputs[0])
    dist = nt.nodes.new('ShaderNodeVectorMath')
    dist.operation = 'LENGTH'
    nt.links.new(offset_center.outputs['Vector'], dist.inputs[0])
    # Radial fade disabled (both To Min and To Max = 1.0) so the floor stays
    # fully opaque across the visible plane. Keeping the MapRange node so the
    # downstream Mix Shader wiring is unchanged.
    fade_mr = nt.nodes.new('ShaderNodeMapRange')
    fade_mr.inputs['From Min'].default_value = 4.0
    fade_mr.inputs['From Max'].default_value = 12.0
    fade_mr.inputs['To Min'].default_value = 1.0
    fade_mr.inputs['To Max'].default_value = 1.0
    fade_mr.clamp = True
    nt.links.new(dist.outputs['Value'], fade_mr.inputs['Value'])

    # Diffuse: near-white base, darker ink on lines.
    base_col = nt.nodes.new('ShaderNodeRGB')
    base_col.outputs['Color'].default_value = (1.0, 1.0, 1.0, 1.0)
    line_col = nt.nodes.new('ShaderNodeRGB')
    line_col.outputs['Color'].default_value = (0.78, 0.80, 0.82, 1.0)
    mix_col = nt.nodes.new('ShaderNodeMix')
    mix_col.data_type = 'RGBA'
    mix_col.blend_type = 'MIX'
    nt.links.new(line_mask.outputs['Value'], mix_col.inputs['Factor'])
    nt.links.new(base_col.outputs['Color'], mix_col.inputs[6])
    nt.links.new(line_col.outputs['Color'], mix_col.inputs[7])

    bsdf = nt.nodes.new('ShaderNodeBsdfPrincipled')
    nt.links.new(mix_col.outputs[2], bsdf.inputs['Base Color'])
    bsdf.inputs['Roughness'].default_value = 0.85
    bsdf.inputs['Metallic'].default_value = 0.0

    # Alpha blend via Mix Shader with transparent, driven by the radial fade.
    trans = nt.nodes.new('ShaderNodeBsdfTransparent')
    mix_shader = nt.nodes.new('ShaderNodeMixShader')
    nt.links.new(fade_mr.outputs['Result'], mix_shader.inputs['Fac'])
    nt.links.new(trans.outputs['BSDF'], mix_shader.inputs[1])
    nt.links.new(bsdf.outputs['BSDF'], mix_shader.inputs[2])
    nt.links.new(mix_shader.outputs['Shader'], out.inputs['Surface'])

    floor.data.materials.append(mat)
    # Keep the floor from catching Freestyle strokes (silhouette would outline
    # the plane edge otherwise).
    floor.visible_camera = True


def _setup_camera(hips_start: mathutils.Vector, hips_end: mathutils.Vector,
                  height: float = 1.75) -> tuple[mathutils.Vector, mathutils.Vector]:
    """3/4 front perspective — camera in front of the walk, looking toward the
    oncoming characters' faces. Returns (cam_pos, look_at_target).

    Lowered to eye-level (1.75m), pulled back further for a calmer framing,
    and tilted slightly down by placing the focus point below camera height.
    """
    walk_dir = (hips_end - hips_start).copy()
    walk_dir.z = 0
    walk_dir.normalize()

    mid = (hips_start + hips_end) * 0.5
    mid.z = 1.0

    # Perpendicular side offset (90° CW in ground plane)
    side = mathutils.Vector((walk_dir.y, -walk_dir.x, 0.0))
    # 3/4 oblique anchored at the procession midpoint, scaled by the walk
    # extent so the framing fits any motion length. The procession spans
    # roughly |hips_end - hips_start| in walk_dir; pulling the camera back by
    # ~2.0× that distance with matching side offset keeps all 7 snapshots in
    # the frame at a 35 mm lens (wider than the previous 50 mm + hardcoded
    # offset, which was cropping the leftmost snapshot).
    extent = max((hips_end - hips_start).length, 3.0)
    # 3/4 oblique anchored at the procession midpoint (faces visible, walking
    # toward camera-right in the rendered frame).
    cam_pos = mid + walk_dir * (extent * 1.40) - side * (extent * 1.50)
    cam_pos.z = height

    # Target lowered (was 0.65) so the camera pitches down more, foregrounding
    # the floor-contact zone.
    target = mid.copy()
    target.z = 0.45

    # Compose by translating the camera physically (not using shift_x):
    #  - forward along look_dir for "slightly front" (closer to subjects)
    #  - leftward along camera-right vector for "slightly left"
    look_unit = (target - cam_pos).normalized()
    right_world = look_unit.cross(mathutils.Vector((0, 0, 1))).normalized()
    cam_pos = cam_pos + look_unit * 0.50 - right_world * 0.60

    cam_data = bpy.data.cameras.new('HeroCam')
    cam_data.lens = 60.0
    cam_data.sensor_width = 36.0
    cam_data.shift_x = 0.0
    cam_data.shift_y = 0.04
    cam_obj = bpy.data.objects.new('HeroCam', cam_data)
    bpy.context.collection.objects.link(cam_obj)
    bpy.context.scene.camera = cam_obj
    cam_obj.location = cam_pos

    # Slight yaw to the left: shift the look target along the camera's left
    # (world-XY) direction so the view rotates around the vertical axis.
    look = target - cam_pos
    yaw_target = target - right_world * 0.6
    look = yaw_target - cam_pos
    cam_obj.rotation_euler = look.to_track_quat('-Z', 'Y').to_euler()
    return cam_pos, target


def _setup_freestyle_ghost_outline(ghost_collection: bpy.types.Collection,
                                   thickness: float = 1.2,
                                   line_alpha: float = 0.75,
                                   color: tuple[float, float, float] = (0.18, 0.22, 0.32)):
    """Thin, subtle silhouette outline on ghost objects only.

    Uses Cycles + Freestyle: enables scene freestyle, then filters the default
    view layer's lineset to include only the ghost collection, rendering
    silhouette-only edges (no crease/border/material edges) for a clean contour.
    """
    scene = bpy.context.scene
    scene.render.use_freestyle = True
    scene.render.line_thickness_mode = 'ABSOLUTE'
    scene.render.line_thickness = thickness

    vl = scene.view_layers[0]
    vl.use_freestyle = True
    fs = vl.freestyle_settings
    while fs.linesets:
        fs.linesets.remove(fs.linesets[0])
    ls = fs.linesets.new('GhostSilhouette')
    ls.select_silhouette = True
    ls.select_border = False
    ls.select_crease = False
    ls.select_ridge_valley = False
    ls.select_suggestive_contour = False
    ls.select_material_boundary = False
    ls.select_edge_mark = False
    ls.select_contour = False
    ls.select_external_contour = False
    ls.select_by_collection = True
    ls.collection = ghost_collection

    style = ls.linestyle
    style.color = color
    style.alpha = line_alpha
    style.thickness = thickness


def _setup_render(width: int, height: int, samples: int, out_jpg: Path,
                  engine: str = 'cycles', cycles_device: str = 'GPU'):
    """engine: 'cycles' (publication still, slow) or 'eevee' (preview, ~30x faster).

    Eevee uses rasterization + SSR/SSGI; quality is good enough for video previews
    and roughly 1-2 s/frame at 720p vs ~30-60 s/frame in Cycles."""
    scene = bpy.context.scene
    if engine == 'eevee':
        # Blender 4.2+ ships EEVEE Next; fall back if unavailable.
        try:
            scene.render.engine = 'BLENDER_EEVEE_NEXT'
        except TypeError:
            scene.render.engine = 'BLENDER_EEVEE'
        # Quality knobs that exist on both engines.
        ee = scene.eevee
        if hasattr(ee, 'taa_render_samples'):
            ee.taa_render_samples = max(samples, 16)
        if hasattr(ee, 'use_gtao'):
            ee.use_gtao = True
        if hasattr(ee, 'use_ssr'):
            ee.use_ssr = True
        if hasattr(ee, 'use_shadow_high_bitdepth'):
            ee.use_shadow_high_bitdepth = True
    else:
        scene.render.engine = 'CYCLES'
        scene.cycles.device = cycles_device
        if cycles_device == 'GPU':
            prefs = bpy.context.preferences.addons.get('cycles')
            if prefs:
                cprefs = prefs.preferences
                # Pick the best GPU backend the host actually supports — CUDA
                # on Linux/Windows NVIDIA, METAL on Apple Silicon, otherwise CPU.
                try:
                    available = {item.identifier for item in
                                 cprefs.bl_rna.properties['compute_device_type'].enum_items}
                except Exception:
                    available = set()
                for backend in ('CUDA', 'OPTIX', 'METAL', 'HIP', 'ONEAPI'):
                    if backend in available:
                        cprefs.compute_device_type = backend
                        break
                else:
                    cprefs.compute_device_type = 'NONE'
                    scene.cycles.device = 'CPU'
                cprefs.get_devices()
                for dev in cprefs.devices:
                    dev.use = True
        scene.cycles.samples = samples
        scene.cycles.use_denoising = True
    scene.view_settings.view_transform = 'Standard'
    scene.view_settings.look = 'None'
    scene.view_settings.exposure = -0.10
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    scene.render.image_settings.file_format = 'JPEG'
    scene.render.image_settings.quality = 95
    scene.render.filepath = str(out_jpg)


def _curl_fingers(armature: bpy.types.Object,
                  proximal_deg: float = 40.0,
                  medial_deg: float = 75.0,
                  distal_deg: float = 55.0,
                  thumb_deg: float = 15.0):
    """Apply a tight fist to all finger bones.

    The CSV only drives the wrist (LL:LeftHand/RightHand) — fingers stay at
    the FBX T-pose (palm flat, fingers splayed). When the wrist rotates with
    the walk cycle, those splayed fingers read as broken, mannequin-like
    hands. Curling them once after _apply_pose gives plausible hands.

    Curl is around the bone's local X axis (perpendicular to bone length).
    A moderate ~25° curl was edge-on-ambiguous on snapshots where the wrist
    faced the camera, making fingers look T-pose. A proper fist (proximal
    40°, medial 75°, distal 55°) reads unambiguously curled in every
    walk-cycle phase.
    """
    rad_p = math.radians(proximal_deg)
    rad_m = math.radians(medial_deg)
    rad_d = math.radians(distal_deg)
    rad_t = math.radians(thumb_deg)
    seg_angles = (rad_p, rad_m, rad_d)
    # Left-side bones inherit a mirrored bone basis after FBX import
    # (automatic_bone_orientation flips the local X for the mirrored arm
    # chain), so left fingers must curl the opposite way to bend toward the
    # palm. Magnitude 0.85 — full negative would clip the distal segments
    # through the palm mesh, 0.85 reads as a tight fist without
    # self-intersection.
    LEFT_SCALE = 0.85
    for side, sign in (('Left', -LEFT_SCALE), ('Right', 1.0)):
        for finger in ('Index', 'Middle', 'Ring', 'Pinky'):
            for seg, ang in zip((1, 2, 3), seg_angles):
                pb = armature.pose.bones.get(f'LL:{side}Hand{finger}{seg}')
                if pb is None:
                    continue
                pb.rotation_mode = 'QUATERNION'
                pb.rotation_quaternion = mathutils.Quaternion((1, 0, 0), sign * ang)
        for seg in (1, 2, 3):
            pb = armature.pose.bones.get(f'LL:{side}HandThumb{seg}')
            if pb is None:
                continue
            pb.rotation_mode = 'QUATERNION'
            pb.rotation_quaternion = mathutils.Quaternion((1, 0, 0), sign * rad_t)


def _pose_character(armature: bpy.types.Object,
                    frame: dict,
                    bone_order: list[str],
                    offsets: dict[str, mathutils.Quaternion],
                    mj_rest_pos: mathutils.Vector):
    for pb in armature.pose.bones:
        pb.rotation_quaternion = mathutils.Quaternion((1, 0, 0, 0))
        pb.location = mathutils.Vector((0, 0, 0))
    bpy.context.view_layer.update()
    _apply_pose(armature, frame, bone_order, offsets, mj_rest_pos)
    # The CSV's Hand quaternion is noisy across frames (the policy doesn't
    # actively shape the wrist), which made the visible hand pose flip
    # between T-pose-like, neutral, and over-bent across snapshots. Zeroing
    # the wrist local rotation makes each hand inherit the forearm pose, so
    # the fixed _curl_fingers half-grip then reads consistently everywhere.
    for hand_bone in ('LL:LeftHand', 'LL:RightHand'):
        pb_h = armature.pose.bones.get(hand_bone)
        if pb_h is not None:
            pb_h.rotation_quaternion = mathutils.Quaternion((1, 0, 0, 0))
    _curl_fingers(armature)
    bpy.context.view_layer.update()


def _place_snapshot(csv_path: Path,
                    snapshot_times: tuple[float, ...],
                    material: bpy.types.Material,
                    label: str,
                    mj_rest_q: dict,
                    mj_rest_pos: mathutils.Vector,
                    world_offset: mathutils.Vector | None = None,
                    hide_meshes: tuple[str, ...] = (),
                    dim_meshes: tuple[tuple[str, bpy.types.Material], ...] = (),
                    collection: bpy.types.Collection | None = None,
                    use_pbr: bool = False):
    """Import the FBX once per snapshot, pose it, tag with a unique suffix.

    hide_meshes: mesh base-names to hide from render (e.g., eyes that render
    as dark dots even under low-alpha ghost shading).
    dim_meshes: list of (mesh_name_prefix, override_material) pairs — applied
    after the bulk material assignment so dense overlapping meshes (like the
    Bun hair, 29k tris) can use a much lower-alpha material than the rest of
    the body without being hidden entirely.
    collection: if given, move new objects into this collection (for
    Freestyle lineset filtering).
    use_pbr: if True, keep LL PBR materials (Female_MAT01..03) for the imported
    meshes, falling back to ``material`` (clay) only for unmatched slots.
    If False, all mesh slots are overwritten with ``material`` (used for the
    translucent REF ghost).
    """
    frames = _read_csv(csv_path)
    for t in snapshot_times:
        fi = min(int(round(t / CTRL_DT)), len(frames) - 1)
        print(f'  [{label}] importing t={t:.1f}s (frame {fi})')
        armature, meshes = _import_character()
        if use_pbr:
            _apply_ll_pbr(meshes, material)
        else:
            _assign_material(meshes, material)

        bpy.context.view_layer.objects.active = armature
        bpy.ops.object.mode_set(mode='POSE')
        for pb in armature.pose.bones:
            pb.rotation_mode = 'QUATERNION'

        bone_order = _bfs_bone_order(armature)
        offsets = _compute_bone_offsets(armature, mj_rest_q)

        _pose_character(armature, frames[fi], bone_order, offsets, mj_rest_pos)
        bpy.ops.object.mode_set(mode='OBJECT')

        if world_offset is not None:
            armature.location = armature.location + world_offset

        # Hide specific sub-meshes before renaming
        for m in meshes:
            for hide_name in hide_meshes:
                if m.name.startswith(hide_name):
                    m.hide_render = True
                    break
            for dim_name, dim_mat in dim_meshes:
                if m.name.startswith(dim_name):
                    m.data.materials.clear()
                    m.data.materials.append(dim_mat)
                    break

        suffix = f'_{label}_{int(t * 10):02d}'
        armature.name += suffix
        for m in meshes:
            m.name += suffix

        if collection is not None:
            for obj in (armature, *meshes):
                for c in list(obj.users_collection):
                    c.objects.unlink(obj)
                collection.objects.link(obj)


def _place_actor(csv_path: Path,
                 frame_idx: int,
                 material: bpy.types.Material,
                 label: str,
                 mj_rest_q: dict,
                 mj_rest_pos: mathutils.Vector,
                 world_offset: mathutils.Vector | None = None,
                 hide_meshes: tuple[str, ...] = (),
                 dim_meshes: tuple[tuple[str, bpy.types.Material], ...] = (),
                 collection: bpy.types.Collection | None = None,
                 use_pbr: bool = False) -> tuple[bpy.types.Object, list[bpy.types.Object], list]:
    """Import ONE FBX armature, pose to ``frame_idx``, return (armature, meshes,
    bone_setup). Used by video mode to instantiate a single actor that will be
    re-posed every frame instead of stamping per-snapshot copies."""
    frames = _read_csv(csv_path)
    fi = min(frame_idx, len(frames) - 1)
    armature, meshes = _import_character()
    if use_pbr:
        _apply_ll_pbr(meshes, material)
    else:
        _assign_material(meshes, material)

    bpy.context.view_layer.objects.active = armature
    bpy.ops.object.mode_set(mode='POSE')
    for pb in armature.pose.bones:
        pb.rotation_mode = 'QUATERNION'

    bone_order = _bfs_bone_order(armature)
    offsets = _compute_bone_offsets(armature, mj_rest_q)
    _pose_character(armature, frames[fi], bone_order, offsets, mj_rest_pos)
    bpy.ops.object.mode_set(mode='OBJECT')

    if world_offset is not None:
        armature.location = armature.location + world_offset
    base_loc = armature.location.copy()

    for m in meshes:
        for hide_name in hide_meshes:
            if m.name.startswith(hide_name):
                m.hide_render = True
                break
        for dim_name, dim_mat in dim_meshes:
            if m.name.startswith(dim_name):
                m.data.materials.clear()
                m.data.materials.append(dim_mat)
                break

    suffix = f'_{label}'
    armature.name += suffix
    for m in meshes:
        m.name += suffix

    if collection is not None:
        for obj in (armature, *meshes):
            for c in list(obj.users_collection):
                c.objects.unlink(obj)
            collection.objects.link(obj)

    return armature, meshes, [bone_order, offsets, base_loc]


def _repose_actor(armature: bpy.types.Object,
                  frame_data: dict,
                  bone_setup: list,
                  mj_rest_pos: mathutils.Vector,
                  world_offset: mathutils.Vector | None = None):
    bone_order, offsets, base_loc = bone_setup
    bpy.context.view_layer.objects.active = armature
    bpy.ops.object.mode_set(mode='POSE')
    _pose_character(armature, frame_data, bone_order, offsets, mj_rest_pos)
    bpy.ops.object.mode_set(mode='OBJECT')
    if world_offset is not None:
        armature.location = base_loc + world_offset


def _bake_actor_keyframes(armature: bpy.types.Object,
                          csv_path: Path,
                          bone_setup: list,
                          mj_rest_pos: mathutils.Vector,
                          duration_s: float, fps: int,
                          world_offset: mathutils.Vector | None = None):
    """Insert keyframes for every pose bone (rotation) and the armature object's
    location at every video frame across ``duration_s``. Lets the user scrub the
    timeline / play the animation in Blender GUI without re-running the script.
    """
    frames = _read_csv(csv_path)
    n_video_frames = int(round(duration_s * fps))
    scene = bpy.context.scene
    for vi in range(n_video_frames):
        bf = vi + 1                        # Blender frames are 1-indexed
        scene.frame_set(bf)
        t = vi / fps
        # Floor (with epsilon) instead of round(): banker's rounding hit
        # round(37.5)=38 at vi=36, fps=30, dt=0.032 — frame 37 was skipped.
        ci = min(int(t / CTRL_DT + 1e-6), len(frames) - 1)
        _repose_actor(armature, frames[ci], bone_setup, mj_rest_pos,
                      world_offset=world_offset)
        # Object-level: hips translate as the character walks.
        armature.keyframe_insert(data_path='location', frame=bf)
        # Bone-level: rotation for every bone, plus location for the root
        # (Hips). _apply_pose sets pb.matrix on Hips which writes pb.location
        # implicitly — that's where root translation lives. Without keyframing
        # pb.location the root snaps back to rest on playback.
        for pb in armature.pose.bones:
            pb.keyframe_insert(data_path='rotation_quaternion', frame=bf)
            pb.keyframe_insert(data_path='location', frame=bf)
    # Smooth: switch every fcurve to LINEAR (matches our 30 fps direct lookup).
    # Blender 4.4+ moved fcurves under action.layers[].strips[].channelbag.fcurves;
    # older versions keep action.fcurves. Try both.
    if armature.animation_data and armature.animation_data.action:
        action = armature.animation_data.action
        fcurves = []
        if hasattr(action, 'fcurves'):
            fcurves = list(action.fcurves)
        else:
            for layer in getattr(action, 'layers', []):
                for strip in getattr(layer, 'strips', []):
                    for cb in getattr(strip, 'channelbags', []):
                        fcurves.extend(getattr(cb, 'fcurves', []))
        for fc in fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = 'LINEAR'


def _render_video(cpu_csv: Path, ref_csv: Path, out_mp4: Path,
                  cpu_actor, ref_actor, ref_align: mathutils.Vector,
                  mj_rest_pos: mathutils.Vector,
                  duration_s: float, fps: int, width: int, height: int):
    """Pose-and-render frame loop, then ffmpeg-encode PNG sequence to MP4."""
    import shutil
    import subprocess
    import tempfile

    cpu_frames = _read_csv(cpu_csv)
    ref_frames = _read_csv(ref_csv)
    n_video_frames = int(round(duration_s * fps))
    print(f'Video mode: {n_video_frames} frames at {fps} fps over {duration_s:.2f}s')

    tmp_dir = Path(tempfile.mkdtemp(prefix='hero_video_'))
    print(f'PNG sequence dir: {tmp_dir}')

    scene = bpy.context.scene
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGB'

    cpu_arm, _, cpu_setup = cpu_actor
    ref_arm, _, ref_setup = ref_actor

    for vi in range(n_video_frames):
        t = vi / fps
        ci = min(int(round(t / CTRL_DT)), len(cpu_frames) - 1)
        ri = min(int(round(t / CTRL_DT)), len(ref_frames) - 1)
        _repose_actor(cpu_arm, cpu_frames[ci], cpu_setup, mj_rest_pos)
        _repose_actor(ref_arm, ref_frames[ri], ref_setup, mj_rest_pos,
                      world_offset=ref_align)
        png_path = tmp_dir / f'frame_{vi:05d}.png'
        scene.render.filepath = str(png_path)
        bpy.ops.render.render(write_still=True)
        if vi % 10 == 0:
            print(f'  rendered frame {vi+1}/{n_video_frames}')

    print('Encoding video with ffmpeg...')
    ffmpeg = shutil.which('ffmpeg')
    if ffmpeg is None:
        print(f'WARNING: ffmpeg not found; PNG sequence kept at {tmp_dir}')
        return
    cmd = [ffmpeg, '-y', '-framerate', str(fps),
           '-i', str(tmp_dir / 'frame_%05d.png'),
           '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
           '-crf', '18', '-preset', 'slow',
           str(out_mp4)]
    subprocess.run(cmd, check=True)
    shutil.rmtree(tmp_dir)
    print(f'Done: {out_mp4}')


def main():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument('--cpu', required=True)
    ap.add_argument('--ref', required=True)
    ap.add_argument('-o', '--output',
                    default='papers/preprint/figures/hero_ll_happy.jpg',
                    help='JPEG/PNG render path. Default: papers/preprint/figures/'
                         'hero_ll_happy.jpg.')
    ap.add_argument('--width', type=int, default=2048)
    ap.add_argument('--height', type=int, default=858)   # ~21:9, wider viewport
    ap.add_argument('--snapshot-times', type=str, default=None,
                    help='Comma-separated snapshot times in seconds (overrides '
                         'the built-in 7-frame default). Example: '
                         '"0,0.45,0.9,1.35,1.8,2.25,2.7,3.15,3.6,4.05" for a '
                         '10-frame procession.')
    ap.add_argument('--samples', type=int, default=128)
    ap.add_argument('--ghost-alpha', type=float, default=0.10)
    ap.add_argument('--line-thickness', type=float, default=1.2)
    ap.add_argument('--line-alpha', type=float, default=0.75)
    ap.add_argument('--video', action='store_true',
                    help='Render an animated MP4 of one solid + one ghost actor '
                         'instead of the stroboscopic snapshot stack.')
    ap.add_argument('--duration', type=float, default=3.0,
                    help='Video duration in seconds (--video mode only).')
    ap.add_argument('--fps', type=int, default=30,
                    help='Video frame rate (--video mode only).')
    ap.add_argument('--engine', choices=('cycles', 'eevee'), default=None,
                    help='Render engine. Default: cycles for stills, eevee for '
                         '--video (much faster preview).')
    ap.add_argument('--cycles-device', choices=('GPU', 'CPU'), default='GPU',
                    help='Cycles compute device. Use CPU if Metal/CUDA OOMs '
                         'on dense multi-actor scenes.')
    ap.add_argument('--no-save-blend', action='store_true',
                    help='Disable auto-saving the .blend file. By default the '
                         'assembled scene is saved next to the rendered JPEG '
                         'in papers/preprint/figures/<stem>.blend so the camera can '
                         'be dialed in interactively in the Blender GUI.')
    args = ap.parse_args(argv)
    if args.engine is None:
        args.engine = 'eevee' if args.video else 'cycles'

    global SNAPSHOT_TIMES
    if args.snapshot_times:
        SNAPSHOT_TIMES = tuple(float(s) for s in args.snapshot_times.split(',')
                               if s.strip())

    cpu_csv = Path(args.cpu).resolve()
    ref_csv = Path(args.ref).resolve()
    out = Path(args.output).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    print('Clearing scene...')
    _clear_scene()

    print('Loading MuJoCo rest pose...')
    mj_rest_q = _load_mj_rest_quats()
    with open(MJ_REST_POSE, 'r') as f:
        mj_rest_pos = mathutils.Vector(json.load(f)['Hips']['pos'])

    cpu_mat = _make_solid_material('CPUSolid')
    ref_mat = _make_ghost_material('REFGhost', alpha=args.ghost_alpha)
    # REF and CPU CSVs are both world-space but usually start at different
    # absolute positions. Align REF start → CPU start so ghosts overlap the
    # CPU solids exactly.
    cpu_first = _read_csv(cpu_csv)[0]
    ref_first = _read_csv(ref_csv)[0]
    cpu_hp0 = _get_csv_pos(cpu_first, 'Hips')
    ref_hp0 = _get_csv_pos(ref_first, 'Hips')
    ref_align = mathutils.Vector((0, 0, 0))
    if cpu_hp0 is not None and ref_hp0 is not None:
        # Ground-plane only; keep REF's own vertical bounce/oscillation
        ref_align = mathutils.Vector((cpu_hp0.x - ref_hp0.x,
                                      cpu_hp0.y - ref_hp0.y, 0.0))
    # Hair (Bun, 29k verts) stacks to opaque at body-ghost alpha, so it gets
    # a dedicated much-lower-alpha material instead of being hidden — that
    # way the silhouette still reads "this character has hair" without the
    # dense overlapping triangles compounding to a solid blob.
    # Eyes stay hidden — they render as tiny dark dots under low alpha.
    ghost_hair_mat = _make_ghost_material('REFGhostHair',
                                          alpha=max(args.ghost_alpha * 0.25, 0.02))
    ghost_coll = bpy.data.collections.new('Ghosts')
    bpy.context.scene.collection.children.link(ghost_coll)

    if args.video:
        print('Placing single CPU actor (solid, LL PBR)...')
        cpu_actor = _place_actor(cpu_csv, 0, cpu_mat, 'cpu',
                                 mj_rest_q, mj_rest_pos, use_pbr=True)
        print('Placing single REF actor (transparent ghost)...')
        ref_actor = _place_actor(ref_csv, 0, ref_mat, 'ref',
                                 mj_rest_q, mj_rest_pos,
                                 world_offset=ref_align,
                                 hide_meshes=('CC_Base_Eye',),
                                 dim_meshes=(('Bun', ghost_hair_mat),),
                                 collection=ghost_coll)
    else:
        print('Placing CPU snapshots (solid, LL PBR)...')
        _place_snapshot(cpu_csv, SNAPSHOT_TIMES, cpu_mat, 'cpu',
                        mj_rest_q, mj_rest_pos, use_pbr=True)
        print('Placing REF snapshots (transparent ghost)...')
        _place_snapshot(ref_csv, SNAPSHOT_TIMES, ref_mat, 'ref',
                        mj_rest_q, mj_rest_pos, world_offset=ref_align,
                        hide_meshes=('CC_Base_Eye',),
                        dim_meshes=(('Bun', ghost_hair_mat),),
                        collection=ghost_coll)

    # Compute walk extent in Blender coords from CPU trajectory for camera/floor
    frames = _read_csv(cpu_csv)
    i0 = 0
    i1 = min(int(round(SNAPSHOT_TIMES[-1] / CTRL_DT)), len(frames) - 1)
    hp0 = _get_csv_pos(frames[i0], 'Hips') or mathutils.Vector((0, 0, 0))
    hp1 = _get_csv_pos(frames[i1], 'Hips') or mathutils.Vector((0, 3.75, 0.9))
    # The FBX armature origin in scene is (0,0,0); _apply_pose adds
    # (csv_pos - mj_rest_pos) to the rest position.  So snapshot worlds land
    # at blender_pos = rest + (hp - mj_rest_pos).  We approximate this as hp.
    hp0_scene = mathutils.Vector((hp0.x, hp0.y, 0))
    hp1_scene = mathutils.Vector((hp1.x, hp1.y, 0))
    walk_length = (hp1_scene - hp0_scene).length

    print('Setting up world, floor, camera, sun...')
    _setup_world_white_sky()
    mid = (hp0_scene + hp1_scene) * 0.5
    _setup_floor(walk_length, center=mid)
    cam_pos, cam_target = _setup_camera(hp0_scene, hp1_scene, height=1.75)
    _setup_sunset_sun(cam_pos, cam_target)

    print(f'Configuring render ({args.width}x{args.height}, {args.samples} spp, '
          f'engine={args.engine})...')
    _setup_render(args.width, args.height, args.samples, out, engine=args.engine,
                  cycles_device=args.cycles_device)
    _setup_freestyle_ghost_outline(ghost_coll,
                                   thickness=args.line_thickness,
                                   line_alpha=args.line_alpha)

    if not args.no_save_blend:
        blend_path = Path('papers/preprint/figures') / f'{out.stem}.blend'
        blend_path = blend_path.resolve()
        blend_path.parent.mkdir(parents=True, exist_ok=True)

        if args.video:
            cpu_arm, _, cpu_setup = cpu_actor
            ref_arm, _, ref_setup = ref_actor
            n_frames = int(round(args.duration * args.fps))
            scene = bpy.context.scene
            scene.frame_start = 1
            scene.frame_end = n_frames
            scene.render.fps = args.fps
            print(f'Baking animation: {n_frames} keyframes per actor at {args.fps} fps')
            _bake_actor_keyframes(cpu_arm, cpu_csv, cpu_setup, mj_rest_pos,
                                  args.duration, args.fps)
            _bake_actor_keyframes(ref_arm, ref_csv, ref_setup, mj_rest_pos,
                                  args.duration, args.fps,
                                  world_offset=ref_align)
            scene.frame_set(1)

        for screen in bpy.data.screens:
            for area in screen.areas:
                if area.type != 'VIEW_3D':
                    continue
                for sp in area.spaces:
                    if sp.type != 'VIEW_3D':
                        continue
                    sp.region_3d.view_perspective = 'CAMERA'
                    sp.shading.type = 'WIREFRAME'
                    sp.overlay.show_wireframes = True

        bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
        print(f'Saved scene to {blend_path}')

    if args.video:
        _render_video(cpu_csv, ref_csv, out,
                      cpu_actor, ref_actor, ref_align, mj_rest_pos,
                      duration_s=args.duration, fps=args.fps,
                      width=args.width, height=args.height)
    else:
        print('Rendering...')
        bpy.ops.render.render(write_still=True)
        print(f'Done: {out}')


if __name__ == '__main__':
    main()
