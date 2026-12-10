#!/usr/bin/env python3
"""Standalone MuJoCo CPU + onnxruntime assessment -- mirrors Unity execution.

Loads a trained ONNX policy and runs it in a single MuJoCo C-API environment
for a fixed duration. Observations are built to match the exact layout of
ArticharController.cs:GetObs(), so that the trajectory is directly comparable
to what Unity produces. Records qpos at each control step and computes
all DeepMimic reward metrics (5 primary + 8 secondary).

For joystick models, supports a command schedule (--commands JSON) that specifies
timestamped velocity commands. Computes per-segment tracking metrics.

Step 2 of the validation pipeline (run_validation_pipeline.py).
Also used by compare_ref.py to load CPU qpos for fidelity analysis.

Input:
  logs/{experiment}/checkpoints/ — needs ONNX model, hydra config or metadata JSON

Output:
  logs/{experiment}/checkpoints/eval_cpu_metrics.json — qpos trajectory + per-step metrics

Usage:
  uv run validation/eval_policy.py logs/20260205-150119-exp2-mimickit-full
  uv run validation/eval_policy.py logs/20260205-150119-exp2-mimickit-full --duration 20
  uv run validation/eval_policy.py logs/joystick-exp --commands validation/joystick_commands.json
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

import mujoco
import numpy as np
import onnxruntime as ort

from validation.metrics import MotionMetricsComputer, find_end_effector_bodies


# ---------------------------------------------------------------------------
# Config + ONNX discovery
# ---------------------------------------------------------------------------

def _load_hydra_yaml(log_dir: Path) -> dict:
    """Load Hydra config YAML without importing heavy GPU dependencies (brax/tf/tf2onnx).

    Searches: log_dir/hydra_config.yaml, log_dir/.hydra/config.yaml,
    log_dir/checkpoints/hydra_config.yaml.
    """
    import yaml

    for candidate in [
        log_dir / 'hydra_config.yaml',
        log_dir / '.hydra' / 'config.yaml',
        log_dir / 'checkpoints' / 'hydra_config.yaml',
    ]:
        if candidate.exists():
            with open(candidate) as f:
                return yaml.safe_load(f)
    raise FileNotFoundError(f'No hydra config found in {log_dir}')


def _amp_defaults() -> dict:
    """Default config values for AMP experiments (ctrl_dt=0.024, sim_dt=0.008)."""
    return {
        'ctrl_dt': 0.024,
        'sim_dt': 0.008,
        'action_scale': 0.6,
        'mjcf_file': 'mujoco_playground/_src/locomotion/artichar/datasets/fbx/artanim/MM/20251001_WalkCycleNeutral_MM_mink.xml',
    }


def _deepmimic_defaults() -> dict:
    """Default config values for DeepMimic experiments (ctrl_dt=0.032, sim_dt=0.004)."""
    return {
        'ctrl_dt': 0.032,
        'sim_dt': 0.004,
        'action_scale': 1.0,
        'mjcf_file': 'mujoco_playground/_src/locomotion/artichar/datasets/fbx/artanim/MM/20251001_WalkCycleNeutral_MM_mink.xml',
    }


def load_config_from_metadata(meta_path: Path) -> dict:
    """Load config from a metadata sidecar JSON (Assets/onnx/*_metadata.json).

    Wraps the flat metadata dict into the nested format that the rest of
    the pipeline expects ({'env': {...}, 'motion': {...}}).
    Fills in known defaults for AMP/DeepMimic when fields are missing.
    """
    with open(meta_path) as f:
        meta = json.load(f)

    defaults = _amp_defaults() if meta.get('training_type') == 'amp' else _deepmimic_defaults()
    return {
        'env': {
            'ctrl_dt': meta.get('ctrl_dt', defaults['ctrl_dt']),
            'sim_dt': meta.get('sim_dt', defaults['sim_dt']),
            'action_scale': meta.get('action_scale', defaults['action_scale']),
            'mjcf_file': meta.get('mjcf_file', defaults['mjcf_file']),
            'ref_data': meta.get('ref_data', ''),
            'include_cvel': meta.get('include_cvel', True),
        },
    }


def load_config(log_dir: Path) -> dict:
    """Load config from Hydra yaml or checkpoint metadata JSON (pure DeepMimic fallback)."""
    hydra_cfg = log_dir / 'checkpoints' / 'hydra_config.yaml'
    if hydra_cfg.exists():
        return _load_hydra_yaml(log_dir)

    # Fallback: build config dict from training-time metadata JSON
    ckpt_dir = log_dir / 'checkpoints'
    meta_files = list(ckpt_dir.glob('*_metadata.json'))
    if not meta_files:
        raise FileNotFoundError(f'No config in {log_dir} (no hydra_config.yaml or *_metadata.json)')
    with open(meta_files[0]) as f:
        meta = json.load(f)
    return {
        'env': {
            'ctrl_dt': meta['ctrl_dt'],
            'sim_dt': meta['sim_dt'],
            'action_scale': meta.get('action_scale', 1.0),
            'mjcf_file': meta.get('mjcf_file', ''),
            'ref_data': meta.get('ref_data', ''),
        },
    }


def find_onnx(log_dir: Path) -> Path:
    """Find the ONNX model for this experiment.

    Search order:
      1. checkpoints/ inside the log dir (training-time export)
      2. Assets/onnx/ with experiment name in filename (manual export)
    """
    ckpt_dir = log_dir / 'checkpoints'
    if ckpt_dir.exists():
        onnx_files = list(ckpt_dir.glob('*.onnx'))
        if onnx_files:
            return max(onnx_files, key=lambda p: p.stat().st_mtime)

    assets_onnx = PROJECT_ROOT / 'unity_physics_controller' / 'Assets' / 'onnx'
    if assets_onnx.exists():
        matches = [f for f in assets_onnx.glob('*.onnx') if log_dir.name in f.stem]
        if matches:
            return max(matches, key=lambda p: p.stat().st_mtime)

    raise FileNotFoundError(
        f'No ONNX model found for {log_dir.name} in checkpoints/ or Assets/onnx/'
    )


# ---------------------------------------------------------------------------
# MJCF preprocessing (mirrors CreateScenesFromMjcf.StripMocapBodiesFromMjcf)
# ---------------------------------------------------------------------------

def strip_mocap_from_mjcf(mjcf_path: Path) -> Path:
    """Strip mocap="true" bodies, their equality constraints, and keyframe mpos/mquat.

    Unity strips mocap bodies before import to avoid body ordering issues. CPU eval
    must use the same stripped model so that body ordering and cvel observations match.

    Returns path to a temp file (caller should delete when done), or the original
    path if no mocap bodies were found.
    """
    from lxml import etree
    tree = etree.parse(str(mjcf_path))
    worldbody = tree.find('.//worldbody')
    if worldbody is None:
        return mjcf_path
    mocap_bodies = worldbody.findall('body[@mocap="true"]')
    if not mocap_bodies:
        return mjcf_path
    for body in mocap_bodies:
        worldbody.remove(body)
    equality = tree.find('.//equality')
    if equality is not None:
        for child in list(equality):
            if '_target' in child.get('body2', ''):
                equality.remove(child)
    for kf in tree.findall('.//key'):
        if 'mpos' in kf.attrib:
            del kf.attrib['mpos']
        if 'mquat' in kf.attrib:
            del kf.attrib['mquat']
    import tempfile
    tmp = tempfile.NamedTemporaryFile(suffix='.xml', prefix='mjcf_stripped_', delete=False)
    tree.write(tmp.name, encoding='utf-8', xml_declaration=True)
    return Path(tmp.name)


# ---------------------------------------------------------------------------
# Phase encoding (mirrors GetPhase() in ArticharController.cs)
# ---------------------------------------------------------------------------

def compute_phase(ctrl_step: int, ref_nb_keyframes: int, num_encoding: int = 4) -> np.ndarray:
    """Positional-encoded phase signal matching C# GetPhase().

    Layout: [phase, sin0, sin1, sin2, sin3, cos0, cos1, cos2, cos3]
    where phase = (ctrl_step % ref_nb_keyframes) / ref_nb_keyframes
    and sin_k = sin(phase * 2*pi*2^k), cos_k = cos(phase * 2*pi*2^k).
    """
    phase = np.float32((ctrl_step % ref_nb_keyframes) / ref_nb_keyframes)
    result = np.zeros(1 + 2 * num_encoding, dtype=np.float32)
    result[0] = phase
    for k in range(num_encoding):
        scale = np.float32(2.0 * np.pi * (2.0 ** k))
        val = np.float32(phase * scale)
        # Use float32 arithmetic to match Unity (Mathf.Sin) and JAX (jnp.sin)
        result[1 + k] = np.float32(np.sin(val))
        result[1 + num_encoding + k] = np.float32(np.cos(val))
    return result


# ---------------------------------------------------------------------------
# Joystick command schedule
# ---------------------------------------------------------------------------

def load_command_schedule(path: Path) -> list[dict]:
    """Load a joystick command schedule JSON.

    Format: [{"t": 0.0, "command": [vx, vy, vyaw], "label": "name"}, ...]
    Sorted by time. Active command at time T = last entry with t <= T.
    """
    with open(path) as f:
        schedule = json.load(f)
    schedule.sort(key=lambda s: s['t'])
    return schedule


def lookup_command(schedule: list[dict], sim_time: float) -> tuple[np.ndarray, str]:
    """Return the active command and label at a given simulation time."""
    cmd = np.array(schedule[0]['command'], dtype=np.float32)
    label = schedule[0]['label']
    for entry in schedule:
        if entry['t'] <= sim_time:
            cmd = np.array(entry['command'], dtype=np.float32)
            label = entry['label']
        else:
            break
    return cmd, label


def get_local_linvel(model, data) -> np.ndarray:
    """Root linear velocity in the root body's local frame (matches training).

    Rotates world-frame qvel[:3] by the inverse of the root quaternion.
    """
    root_quat = data.qpos[3:7]  # [w, x, y, z]
    world_vel = data.qvel[:3]
    # Conjugate quaternion for inverse rotation
    qconj = np.array([root_quat[0], -root_quat[1], -root_quat[2], -root_quat[3]])
    # Rotate: v_local = qconj * v_world * q (using mujoco utility)
    local_vel = np.zeros(3)
    mujoco.mju_rotVecQuat(local_vel, world_vel, qconj)
    return local_vel


def compute_joystick_segments(
    schedule: list[dict],
    all_qpos: list,
    all_times: list,
    model,
    data,
    ctrl_dt: float,
    tracking_sigma: float = 0.25,
    settling_time: float = 0.5,
) -> list[dict]:
    """Compute per-segment joystick tracking metrics.

    For each segment in the schedule, after a settling window, compute:
    - tracking_lin_vel: exp(-sigma * ||cmd_xy - vel_xy||^2)
    - tracking_ang_vel: exp(-sigma * (cmd_yaw - ang_vel_z)^2)
    - mean_speed, speed_error
    """
    segments = []
    qpos_arr = np.array(all_qpos)
    times_arr = np.array(all_times)

    for i, entry in enumerate(schedule):
        t_start = entry['t']
        t_end = schedule[i + 1]['t'] if i + 1 < len(schedule) else times_arr[-1] + ctrl_dt
        cmd = np.array(entry['command'], dtype=np.float32)

        # Find frames in this segment after settling
        t_settle = t_start + settling_time
        mask = (times_arr >= t_settle) & (times_arr < t_end)
        if mask.sum() < 2:
            continue

        frame_indices = np.where(mask)[0]
        lin_vel_errors = []
        ang_vel_errors = []
        speeds = []

        for fi in frame_indices:
            data.qpos[:] = qpos_arr[fi]
            # Compute qvel via finite difference if we have a previous frame
            if fi > 0:
                mujoco.mj_differentiatePos(model, data.qvel, ctrl_dt, qpos_arr[fi - 1], qpos_arr[fi])
            else:
                data.qvel[:] = 0
            mujoco.mj_forward(model, data)

            local_vel = get_local_linvel(model, data)
            ang_vel_z = data.qvel[5]  # yaw angular velocity

            lin_vel_errors.append(np.sum((cmd[:2] - local_vel[:2]) ** 2))
            ang_vel_errors.append((cmd[2] - ang_vel_z) ** 2)
            speeds.append(np.linalg.norm(local_vel[:2]))

        mean_lin_err = np.mean(lin_vel_errors)
        mean_ang_err = np.mean(ang_vel_errors)
        mean_speed = np.mean(speeds)
        commanded_speed = np.linalg.norm(cmd[:2])

        segments.append({
            'label': entry['label'],
            't_start': t_start,
            't_end': float(t_end),
            'command': cmd.tolist(),
            'tracking_lin_vel': float(np.exp(-tracking_sigma * mean_lin_err)),
            'tracking_ang_vel': float(np.exp(-tracking_sigma * mean_ang_err)),
            'mean_speed': float(mean_speed),
            'commanded_speed': float(commanded_speed),
            'speed_error': float(abs(commanded_speed - mean_speed)),
            'num_frames': int(mask.sum()),
        })

    return segments


# ---------------------------------------------------------------------------
# Observation builder (mirrors GetObs() in ArticharController.cs exactly)
# ---------------------------------------------------------------------------

def build_obs(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    ee_body_ids: np.ndarray,
    ctrl_step: int,
    ref_nb_keyframes: int,
    prev_actions: np.ndarray,
    command: np.ndarray | None = None,
    include_cvel: bool = True,
    amor_dims: int = 0,
    style_vec: np.ndarray | None = None,
    pf_state: dict | None = None,
    phase_rate: float | None = None,
) -> np.ndarray:
    """Build the observation vector matching ArticharController.cs:GetObs().

    Layout (for 6 observed bodies, nq=54, nv=53, nu=47):
      qpos[2:]                 -- nq-2 = 52   (skip root x,y)
      qvel[6:]                 -- nv-6 = 47   (skip root 6-DOF)
      cvel[ee_bodies]          -- 6 * N_ee     (angular3 + linear3 per body)
      phase_encoding           -- 9            (1 raw + 4 sin + 4 cos)
      prev_actions             -- nu = 47
      amor_weights (if AMOR)   -- 7            (Dirichlet weights, uniform for eval)
      command (joystick only)  -- 3            (lin_vel_x, lin_vel_y, ang_vel_yaw)

    Note: cinert deliberately excluded — it's a constant derived from model mass
    properties, and Unity's float32 scene serialization causes ~7e-6 differences
    that get amplified ~100,000x by the NN's EmpiricalNormalization.
    """
    obs_parts = []

    # 1) qpos[2:] -- skip root x, y
    obs_parts.append(data.qpos[2:].astype(np.float32))

    # 2) qvel[6:] -- skip root 6-DOF
    obs_parts.append(data.qvel[6:].astype(np.float32))

    # 3) cvel for each observed body (6 values: 3 angular + 3 linear)
    # Can be disabled via include_cvel=false in metadata/config to test
    # whether cvel's internal dependency on model mass params causes CPU-Unity gap.
    if include_cvel:
        for bid in ee_body_ids:
            obs_parts.append(data.cvel[bid].astype(np.float32))

    # 4) Phase encoding
    obs_parts.append(compute_phase(ctrl_step, ref_nb_keyframes))

    # 5) Previous actions
    obs_parts.append(prev_actions.astype(np.float32))

    # 6) AMOR Dirichlet weights (uniform for eval — inserted before command to match training obs order)
    if amor_dims > 0:
        obs_parts.append(np.full(amor_dims, 1.0 / amor_dims, dtype=np.float32))

    # 6b) Multi-motion style conditioning (one-hot or custom vector)
    if style_vec is not None:
        obs_parts.append(style_vec.astype(np.float32))

    # 7) Joystick command (if present)
    if command is not None:
        obs_parts.append(command.astype(np.float32))

    # 7b) Bidirectional phase rate (if present — tells policy how fast/which direction to animate)
    if phase_rate is not None:
        obs_parts.append(np.array([phase_rate], dtype=np.float32))

    # 8) Path frame observations: torso position + heading error relative to PF
    if pf_state is not None:
        torso_xy = data.qpos[:2]
        pf_xy = pf_state['pos']
        pf_heading = pf_state['heading']
        delta = torso_xy - pf_xy
        cos_h, sin_h = np.cos(pf_heading), np.sin(pf_heading)
        torso_in_pf_x = delta[0] * cos_h + delta[1] * sin_h
        torso_in_pf_y = -delta[0] * sin_h + delta[1] * cos_h
        # Extract yaw from root quaternion [w,x,y,z]
        w, x, y, z = data.qpos[3], data.qpos[4], data.qpos[5], data.qpos[6]
        root_yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        heading_error = (root_yaw - pf_heading + np.pi) % (2 * np.pi) - np.pi
        obs_parts.append(np.array([torso_in_pf_x, torso_in_pf_y, heading_error], dtype=np.float32))

    return np.concatenate(obs_parts)


# ---------------------------------------------------------------------------
# Default pose (mirrors imitation.py: qpos_to_euler on A-pose keyframe)
# ---------------------------------------------------------------------------

def get_default_pose_euler(model: mujoco.MjModel) -> np.ndarray:
    """Get the default pose in Euler angles from the A-pose keyframe.

    The training code does: _default_pose = qpos_to_euler(mjx_model, keyframe("A-pose").qpos)
    Then ctrl = _default_pose[7:] + action * action_scale.
    We replicate this with metrics.py's qpos_to_joint_angles which does the
    same ball-joint quaternion -> Euler conversion.
    """
    from validation.metrics import qpos_to_joint_angles

    # Try A-pose keyframe first, fall back to qpos0
    try:
        kf = model.keyframe("A-pose")
        qpos = kf.qpos.copy()
    except (KeyError, mujoco.FatalError):
        qpos = model.qpos0.copy()

    return qpos_to_joint_angles(model, qpos)


# ---------------------------------------------------------------------------
# Main assessment loop
# ---------------------------------------------------------------------------

def run_cpu_assessment(
    log_dir: Path | None = None,
    duration: float = 10.0,
    onnx_path: Path | None = None,
    config: dict | None = None,
    output_dir: Path | None = None,
    diagnostic: bool = False,
    commands_path: Path | None = None,
    style_override: str | None = None,
    ref_motion_override: str | None = None,
) -> dict:
    """Run the ONNX policy in MuJoCo C-API for `duration` seconds.

    Mirrors Unity's ArticharController: build obs, run onnxruntime inference,
    apply actions with default_pose + action_scale, step physics. Records
    full qpos trajectory and computes metrics using MotionMetricsComputer.

    Can run in two modes:
      1. From log_dir: loads config and ONNX from checkpoints/ (original mode)
      2. Standalone: pass onnx_path + config directly (for Assets/onnx/ metadata)
    """
    if log_dir is not None:
        log_dir = log_dir.resolve()
    if config is None:
        config = load_config(log_dir)
    cfg = config
    if onnx_path is None:
        onnx_path = find_onnx(log_dir)
    print(f"Config: {log_dir or 'standalone'}")
    print(f"ONNX:   {onnx_path.name}")

    # Extract config values
    ctrl_dt = cfg['env']['ctrl_dt']
    action_scale = cfg['env']['action_scale']

    # Resolve MJCF and ref motion paths (ref_data may be a list for multi-clip training)
    mjcf_file = cfg.get('motion', {}).get('mjcf_file') or cfg['env'].get('mjcf_file', '')
    ref_data_raw = cfg.get('motion', {}).get('ref_data') or cfg['env'].get('ref_data', '')
    all_ref_csvs = ref_data_raw if isinstance(ref_data_raw, list) else [ref_data_raw]
    ref_data_csv = all_ref_csvs[0]
    mjcf_path = PROJECT_ROOT / mjcf_file
    ref_csv_path = PROJECT_ROOT / ref_data_csv

    # Override reference motion for per-style evaluation
    if ref_motion_override is not None:
        ref_csv_path = Path(ref_motion_override) if Path(ref_motion_override).is_absolute() else PROJECT_ROOT / ref_motion_override
        ref_data_csv = str(ref_csv_path.relative_to(PROJECT_ROOT))
        print(f"  REF OVERRIDE: {ref_csv_path.name}")

    # Load MuJoCo model — use its actual timestep, not config's sim_dt
    model = mujoco.MjModel.from_xml_path(str(mjcf_path))
    sim_dt = model.opt.timestep
    cfg_sim_dt = cfg['env']['sim_dt']
    ctrl_every_n = int(round(ctrl_dt / sim_dt))
    if abs(sim_dt - cfg_sim_dt) > 1e-6:
        print(f"WARNING: MJCF timestep ({sim_dt}) != config sim_dt ({cfg_sim_dt}). "
              f"Using MJCF timestep.")

    print(f"MJCF:   {mjcf_path}")
    print(f"Ref:    {ref_csv_path}" + (f" (+{len(all_ref_csvs)-1} more)" if len(all_ref_csvs) > 1 else ""))
    print(f"ctrl_dt={ctrl_dt}, sim_dt={sim_dt}, ctrl_every_n={ctrl_every_n}, action_scale={action_scale}")

    # Strip mocap bodies to match Unity's compiled model (same body ordering).
    # Remaining cinert mismatch (~1e-5) from Unity's scene serialization precision
    # loss is NOT fixable by model patching — patching body_mass/pos destabilizes
    # the NN policy. The models must be structurally identical but numerically
    # slightly different (training double vs Unity float32 roundtrip).
    stripped_mjcf = strip_mocap_from_mjcf(mjcf_path)
    try:
        model = mujoco.MjModel.from_xml_path(str(stripped_mjcf))
    finally:
        if stripped_mjcf != mjcf_path:
            stripped_mjcf.unlink(missing_ok=True)
    data = mujoco.MjData(model)
    nq, nv, nu = model.nq, model.nv, model.nu
    print(f"Model:  nq={nq}, nv={nv}, nu={nu}, nbody={model.nbody}, nmocap={model.nmocap}")

    # Observed bodies (same detection as training)
    ee_names, ee_ids = find_end_effector_bodies(model)
    print(f"Observed bodies ({len(ee_names)}): {ee_names}")

    # Check if cvel is included in observations (default True, can be disabled
    # to test hypothesis that cvel's internal model-param dependency causes gap)
    include_cvel = cfg.get('env', {}).get('include_cvel', True)
    if not include_cvel:
        print("  NOTE: cvel EXCLUDED from observations (include_cvel=false)")

    # Reference motion for keyframe count and metrics.
    # Phase encoding uses total keyframes across ALL clips (training concatenates them).
    from validation.metrics import load_ref_motion, compute_ref_nb_keyframes
    ref_data = load_ref_motion(ref_csv_path)
    ref_nb_keyframes = sum(
        compute_ref_nb_keyframes(PROJECT_ROOT / csv, ctrl_dt) for csv in all_ref_csvs
    )
    print(f"Ref keyframes: {ref_nb_keyframes} ({len(all_ref_csvs)} clips, raw CSV rows: {len(ref_data)})")

    # Default pose for ctrl offset
    default_pose_euler = get_default_pose_euler(model)
    default_ctrl = default_pose_euler[7:]
    assert len(default_ctrl) == nu, f"default_ctrl len {len(default_ctrl)} != nu {nu}"

    # ONNX session
    session = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    obs_size = session.get_inputs()[0].shape[1]
    act_size = session.get_outputs()[0].shape[1]
    cvel_dims = 6 * len(ee_ids) if include_cvel else 0
    expected_obs = (nq - 2) + (nv - 6) + cvel_dims + 9 + nu
    # Detect joystick (+3 command) and AMOR (+7 Dirichlet weights).
    # Obs layout: [imitation_obs, amor_weights(7)?, command(3)?]
    is_joystick = False
    amor_dims = 0
    style_dims = 0
    remainder = obs_size - expected_obs
    # action_hist_in_policy: obs uses 3-step action_history (3*nu) instead of last_act (nu), adding 2*nu dims
    action_hist_in_policy = False
    if remainder >= 2 * nu:
        action_hist_in_policy = True
        expected_obs += 2 * nu
        remainder -= 2 * nu
        print(f"  Auto-detected action_hist_in_policy (+{2*nu} dims, 3-step action history)")
    is_path_frame = False
    bidir_phase = False
    if remainder == 3:
        is_joystick = True
        expected_obs += 3
    elif remainder == 4:
        # Joystick + bidirectional phase_rate obs: 3 cmd + 1 phase_rate
        is_joystick = True
        bidir_phase = True
        expected_obs += 4
        print(f"  Auto-detected joystick + bidir_phase (+3 cmd, +1 phase_rate)")
    elif remainder == 6:
        # Path frame joystick: 3 cmd + 3 PF obs (torso_in_pf_x/y, heading_error)
        is_joystick = True
        is_path_frame = True
        expected_obs += 6
        print(f"  Auto-detected path_frame joystick (+3 cmd, +3 PF obs)")
    elif remainder == 7:
        amor_dims = 7
        expected_obs += 7
        print(f"  Auto-detected AMOR weights (+7 dims)")
    elif remainder == 8:
        style_dims = 8
        expected_obs += 8
        print(f"  Auto-detected multi-motion style conditioning (+8 dims)")
    elif remainder == 10:
        amor_dims = 7
        is_joystick = True
        expected_obs += 10
        print(f"  Auto-detected AMOR weights (+7 dims) + joystick (+3 dims)")
    # Auto-detect include_cvel from ONNX size mismatch
    if obs_size != expected_obs and include_cvel:
        nocvel_expected = (nq - 2) + (nv - 6) + 9 + nu
        nocvel_remainder = obs_size - nocvel_expected
        if nocvel_remainder in (0, 3, 4, 6, 7, 8, 10):
            print(f"  Auto-detected include_cvel=false (ONNX obs {obs_size} matches no-cvel expected {nocvel_expected})")
            include_cvel = False
            cvel_dims = 0
            expected_obs = nocvel_expected
            is_joystick = nocvel_remainder in (3, 4, 6, 10)
            is_path_frame = nocvel_remainder == 6
            bidir_phase = nocvel_remainder == 4
            amor_dims = 7 if nocvel_remainder in (7, 10) else 0
            style_dims = 8 if nocvel_remainder == 8 else 0
            pf_dims = 3 if is_path_frame else 0
            bidir_dims = 1 if bidir_phase else 0
            expected_obs += (3 if is_joystick else 0) + amor_dims + style_dims + pf_dims + bidir_dims
            if is_path_frame:
                print(f"  Auto-detected path_frame joystick (+3 cmd, +3 PF obs)")
    print(f"ONNX:   obs_size={obs_size}, act_size={act_size}, expected_obs={expected_obs}, joystick={is_joystick}, include_cvel={include_cvel}")
    assert obs_size == expected_obs, (
        f"ONNX obs_size {obs_size} != expected {expected_obs}"
    )

    # Reset from reference frame 0, zeroing root x,y to match Unity deployment.
    # Unity scenes always start at origin (metadata has root x,y = 0),
    # so CPU eval must do the same for comparable metrics.
    ref_qpos = ref_data[0, :nq].copy()
    ref_qvel = ref_data[0, nq:nq + nv].copy()
    ref_qpos[0] = 0.0  # zero root x
    ref_qpos[1] = 0.0  # zero root y
    data.qpos[:] = ref_qpos
    data.qvel[:] = ref_qvel
    mujoco.mj_forward(model, data)

    # Joystick command schedule or static command
    cmd_schedule = None
    if is_joystick and commands_path is not None:
        cmd_schedule = load_command_schedule(commands_path)
        # Override duration to cover the full schedule
        schedule_end = cmd_schedule[-1]['t'] + 3.0  # last segment gets 3s
        duration = max(duration, schedule_end)
        print(f"Joystick: loaded {len(cmd_schedule)} commands from {commands_path.name}, duration={duration}s")
    elif is_joystick:
        print("Joystick: static command [1, 0, 0] (use --commands for sweep)")

    command = np.array([1.0, 0.0, 0.0], dtype=np.float32) if is_joystick else None

    # Multi-motion style conditioning
    style_vec = None
    if style_dims > 0:
        if style_override == 'zeros':
            style_vec = np.zeros(style_dims, dtype=np.float32)
            print(f"Style: zeros ({style_dims} dims) — no-style mode")
        elif style_override == 'uniform':
            style_vec = np.full(style_dims, 1.0 / style_dims, dtype=np.float32)
            print(f"Style: uniform 1/{style_dims} — blended mode")
        elif style_override is not None and ',' in style_override:
            style_vec = np.array([float(x) for x in style_override.split(',')], dtype=np.float32)
            print(f"Style: custom vector {style_vec}")
        elif style_override is not None:
            idx = int(style_override)
            style_vec = np.zeros(style_dims, dtype=np.float32)
            style_vec[idx] = 1.0
            print(f"Style: one-hot index {idx} ({style_dims} dims)")
        else:
            # Default: style 0 (neutral walk)
            style_vec = np.zeros(style_dims, dtype=np.float32)
            style_vec[0] = 1.0
            print(f"Style: default one-hot[0] ({style_dims} dims)")

    # Simulation loop
    num_ctrl_steps = int(duration / ctrl_dt)
    # action_hist_in_policy: policy obs uses 3-step action history (3*nu) instead of last_act (nu)
    if action_hist_in_policy:
        prev_actions = np.zeros(3 * nu, dtype=np.float32)
    else:
        prev_actions = np.zeros(nu, dtype=np.float32)
    all_qpos = []
    all_times = []
    diag_obs = []  # per-step observations (diagnostic mode only)
    diag_actions = []  # per-step actions (diagnostic mode only)
    ctrl_step = 0

    print(f"\nRunning {num_ctrl_steps} ctrl steps ({duration}s)...")
    t0 = time.time()

    all_commands = []  # per-step command for joystick (for output)

    # Path frame state (for path_frame joystick models)
    pf_state = None
    if is_path_frame:
        pf_state = {'pos': np.zeros(2, dtype=np.float64), 'heading': 0.0}
        print("Path frame: tracking PF state during eval")

    # Bidirectional phase: precompute ref walk speed and forward direction
    bidir_ref_walk_speed = None
    bidir_ref_forward_dir = None
    if bidir_phase:
        ref_root_vels = ref_data[:, nq:nq+2]  # root vx, vy
        bidir_ref_walk_speed = max(float(np.mean(np.linalg.norm(ref_root_vels, axis=-1))), 0.1)
        ref_mean_vel = np.mean(ref_root_vels, axis=0)
        ref_speed = np.linalg.norm(ref_mean_vel)
        bidir_ref_forward_dir = ref_mean_vel / max(ref_speed, 1e-6)
        print(f"Bidir phase: ref_walk_speed={bidir_ref_walk_speed:.3f}, forward_dir={bidir_ref_forward_dir}")

    for _ in range(num_ctrl_steps):
        # Update joystick command from schedule
        if cmd_schedule is not None:
            sim_time = ctrl_step * ctrl_dt
            command, _ = lookup_command(cmd_schedule, sim_time)

        # Path frame: integrate velocity command to update PF position/heading
        if pf_state is not None and command is not None:
            h = pf_state['heading']
            cos_h, sin_h = np.cos(h), np.sin(h)
            dx = command[0] * cos_h - command[1] * sin_h
            dy = command[0] * sin_h + command[1] * cos_h
            pf_state['pos'] += np.array([dx, dy]) * ctrl_dt
            pf_state['heading'] += command[2] * ctrl_dt
            # Clamp PF to max distance from torso (0.5m default)
            torso_xy = data.qpos[:2].copy()
            delta = pf_state['pos'] - torso_xy
            dist = np.linalg.norm(delta)
            if dist > 0.5:
                pf_state['pos'] = torso_xy + delta * (0.5 / max(dist, 1e-6))
            # Standing convergence: drift PF toward robot when cmd ≈ 0
            cmd_speed = np.linalg.norm(command[:2])
            if cmd_speed < 0.05:
                alpha = 0.02
                pf_state['pos'] += alpha * (torso_xy - pf_state['pos'])
                w, x, y, z = data.qpos[3], data.qpos[4], data.qpos[5], data.qpos[6]
                root_yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
                heading_err = (root_yaw - pf_state['heading'] + np.pi) % (2 * np.pi) - np.pi
                pf_state['heading'] += alpha * heading_err

        # Compute bidirectional phase rate for obs (mirrors joystick.py logic)
        cur_phase_rate = None
        if bidir_phase and command is not None:
            cmd_speed = np.linalg.norm(command[:2])
            if cmd_speed < 0.05:
                cur_phase_rate = 0.0  # stop → freeze phase
            else:
                cmd_dir = command[:2] / max(cmd_speed, 1e-6)
                forward_proj = np.dot(cmd_dir, bidir_ref_forward_dir)
                signed_ratio = np.clip(cmd_speed * forward_proj / bidir_ref_walk_speed, -1.0, 2.0)
                if abs(signed_ratio) < 0.1:
                    signed_ratio = np.sign(signed_ratio) * 0.1
                cur_phase_rate = float(signed_ratio)

        # Build observation
        obs = build_obs(model, data, ee_ids, ctrl_step, ref_nb_keyframes, prev_actions,
                        command=command, include_cvel=include_cvel, amor_dims=amor_dims,
                        style_vec=style_vec, pf_state=pf_state, phase_rate=cur_phase_rate)

        # Run ONNX inference
        obs_batch = obs.reshape(1, -1).astype(np.float32)
        actions = session.run([output_name], {input_name: obs_batch})[0][0]

        if diagnostic:
            diag_obs.append(obs.tolist())
            diag_actions.append(actions.tolist())

        # Apply actions: ctrl = default_pose[7:] + action * action_scale
        data.ctrl[:] = default_ctrl + actions * action_scale

        # Step physics ctrl_every_n times
        for _ in range(ctrl_every_n):
            mujoco.mj_step(model, data)

        if action_hist_in_policy:
            # Roll history: shift existing actions back, insert latest at front
            prev_actions = np.roll(prev_actions, nu)
            prev_actions[:nu] = actions.copy()
        else:
            prev_actions = actions.copy()
        ctrl_step += 1

        # Record state
        all_qpos.append(data.qpos.copy().tolist())
        all_times.append(float(data.time))
        if command is not None:
            all_commands.append(command.tolist())

    elapsed = time.time() - t0
    print(f"Completed in {elapsed:.1f}s ({num_ctrl_steps / elapsed:.0f} ctrl_steps/s)")

    # Compute metrics using MotionMetricsComputer
    metrics_computer = MotionMetricsComputer(
        mjcf_path=str(mjcf_path),
        ref_motion_csv=str(ref_csv_path),
        ctrl_dt=ctrl_dt,
    )
    qpos_array = np.array(all_qpos)
    times_array = np.array(all_times)

    aggregate_mj = metrics_computer.compute_trajectory_metrics(
        qpos_array, times_array, qvel_method="mj_differentiate"
    )
    aggregate_fd = metrics_computer.compute_trajectory_metrics(
        qpos_array, times_array, qvel_method="finite_diff"
    )

    # Joystick segment metrics
    joystick_segments = []
    joystick_aggregate = {}
    if is_joystick and cmd_schedule is not None:
        joystick_segments = compute_joystick_segments(
            cmd_schedule, all_qpos, all_times, model, data, ctrl_dt,
        )
        if joystick_segments:
            joystick_aggregate = {
                'command_tracking_score': float(np.mean([
                    (s['tracking_lin_vel'] + s['tracking_ang_vel']) / 2.0
                    for s in joystick_segments
                ])),
                'mean_tracking_lin_vel': float(np.mean([s['tracking_lin_vel'] for s in joystick_segments])),
                'mean_tracking_ang_vel': float(np.mean([s['tracking_ang_vel'] for s in joystick_segments])),
                'mean_speed_error': float(np.mean([s['speed_error'] for s in joystick_segments])),
            }

    # Joystick direction/speed decomposition (from per-frame commands + velocities)
    joystick_decomposition = {}
    if is_joystick and all_commands:
        from validation.metrics import MotionMetricsComputer as _MMC
        cmd_arr = np.array(all_commands)[:, :2]  # XY only
        local_vels = np.zeros((len(all_qpos), 2), dtype=np.float32)
        for fi in range(len(all_qpos)):
            data.qpos[:] = all_qpos[fi]
            if fi > 0:
                mujoco.mj_differentiatePos(model, data.qvel, ctrl_dt, np.array(all_qpos[fi - 1]), np.array(all_qpos[fi]))
            else:
                data.qvel[:] = 0
            mujoco.mj_forward(model, data)
            lv = get_local_linvel(model, data)
            local_vels[fi] = lv[:2]
        joystick_decomposition = _MMC.compute_joystick_decomposition(cmd_arr, local_vels)

    # Print summary
    print(f"\n{'-' * 50}")
    print("CPU Assessment Metrics (mj_differentiatePos)")
    print(f"{'-' * 50}")
    print(f"  survival_rate:  {aggregate_mj['survival_rate']:.3f}")
    print(f"  avg_height:     {aggregate_mj['avg_height']:.3f}")
    print(f"  distance:       {aggregate_mj['distance']:.3f}")
    for k, v in sorted(aggregate_mj.items()):
        if k.endswith('_mean') and 'imitation' in k:
            std_key = k.replace('_mean', '_std')
            print(f"  {k}: {v:.4f} +/- {aggregate_mj.get(std_key, 0):.4f}")

    # SOTA-comparable metrics
    print(f"\n{'-' * 50}")
    print("SOTA-Comparable Metrics")
    print(f"{'-' * 50}")
    if 'mpjpe_mm' in aggregate_mj:
        print(f"  MPJPE:          {aggregate_mj['mpjpe_mm']:.1f} mm (+/- {aggregate_mj.get('mpjpe_std_mm', 0):.1f})")
    if 'mpjpe_upper_mm' in aggregate_mj:
        print(f"  MPJPE upper:    {aggregate_mj['mpjpe_upper_mm']:.1f} mm")
    if 'mpjpe_lower_mm' in aggregate_mj:
        print(f"  MPJPE lower:    {aggregate_mj['mpjpe_lower_mm']:.1f} mm")
    if 'mpjpe_ratio' in aggregate_mj:
        print(f"  MPJPE ratio:    {aggregate_mj['mpjpe_ratio']:.2f} (upper/lower)")
    if 'e_vel_mm_per_frame' in aggregate_mj:
        print(f"  E_vel:          {aggregate_mj['e_vel_mm_per_frame']:.2f} mm/frame")
    if 'e_acc_mm_per_frame2' in aggregate_mj:
        print(f"  E_acc:          {aggregate_mj['e_acc_mm_per_frame2']:.2f} mm/frame^2")
    if 'gait_frequency_hz' in aggregate_mj:
        print(f"  Gait freq:      {aggregate_mj['gait_frequency_hz']:.2f} Hz")
    if 'phase_consistency' in aggregate_mj:
        print(f"  Phase consist:  {aggregate_mj['phase_consistency']:.3f}")
    if 'stance_ratio_left' in aggregate_mj:
        print(f"  Stance L/R:     {aggregate_mj['stance_ratio_left']:.3f} / {aggregate_mj.get('stance_ratio_right', 0):.3f}")
    if 'skating_ratio' in aggregate_mj:
        print(f"  Skating ratio:  {aggregate_mj['skating_ratio']:.3f}")
    if 'skating_speed_mm_s' in aggregate_mj:
        print(f"  Skating speed:  {aggregate_mj['skating_speed_mm_s']:.1f} mm/s")
    # Failure taxonomy
    if 'failure_good_pct' in aggregate_mj:
        print(f"  Failure taxonomy: good={aggregate_mj['failure_good_pct']:.1%}  mild={aggregate_mj.get('failure_mild_pct', 0):.1%}  moderate={aggregate_mj.get('failure_moderate_pct', 0):.1%}  large={aggregate_mj.get('failure_large_pct', 0):.1%}")

    if joystick_segments:
        print(f"\n{'-' * 50}")
        print("Joystick Command Tracking")
        print(f"{'-' * 50}")
        print(f"  {'Segment':<20} {'Cmd':>16} {'TrackLin':>9} {'TrackAng':>9} {'Speed':>6} {'Error':>6}")
        for s in joystick_segments:
            cmd_str = f"[{s['command'][0]:+.1f},{s['command'][1]:+.1f},{s['command'][2]:+.1f}]"
            print(f"  {s['label']:<20} {cmd_str:>16} {s['tracking_lin_vel']:>9.3f} {s['tracking_ang_vel']:>9.3f} {s['mean_speed']:>6.2f} {s['speed_error']:>6.2f}")
        print(f"  {'':>20} {'AGGREGATE':>16} {joystick_aggregate['mean_tracking_lin_vel']:>9.3f} {joystick_aggregate['mean_tracking_ang_vel']:>9.3f} {'':>6} {joystick_aggregate['mean_speed_error']:>6.2f}")
        if joystick_decomposition:
            print(f"\n  Direction/Speed Decomposition:")
            print(f"    tracking_direction:     {joystick_decomposition['tracking_direction']:.3f}")
            print(f"    tracking_speed_error:   {joystick_decomposition['tracking_speed_error_ms']:.3f} m/s")
            print(f"    tracking_speed_ratio:   {joystick_decomposition['tracking_speed_ratio']:.3f}")

    # Build output
    result = {
        'source': 'mujoco_cpu_onnx',
        'num_envs': 1,
        'onnx_model': onnx_path.name,
        'duration_seconds': duration,
        'ctrl_dt': ctrl_dt,
        'sim_dt': sim_dt,
        'action_scale': action_scale,
        'ctrl_every_n_frames': ctrl_every_n,
        'num_ctrl_steps': num_ctrl_steps,
        'is_joystick': is_joystick,
        'ref_motion_csv': ref_data_csv,
        'ref_motion_clips': len(all_ref_csvs),
        'mjcf_file': mjcf_file,
        'observed_bodies': ee_names,
        'include_cvel': include_cvel,
        'aggregate': aggregate_mj,
        'aggregate_finite_diff': aggregate_fd,
        'joystick_segments': joystick_segments,
        'joystick_aggregate': joystick_aggregate,
        'joystick_decomposition': joystick_decomposition,
        'commands': all_commands,
        'qpos': {
            'nq': nq,
            'num_frames': len(all_qpos),
            'qpos': all_qpos,
            'times': all_times,
        },
    }

    # Save alongside checkpoint or in explicit output_dir
    if output_dir is not None:
        out_dir = output_dir
    elif log_dir is not None:
        out_dir = log_dir / 'checkpoints'
    else:
        out_dir = Path('.')
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / 'eval_cpu_metrics.json'
    with open(out_path, 'w') as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved: {out_path}")

    # Save per-step diagnostic data for frame-by-frame comparison with Unity
    if diagnostic and diag_obs:
        diag_data = {
            'source': 'cpu_diagnostic',
            'onnx_model': onnx_path.name,
            'ctrl_dt': ctrl_dt,
            'sim_dt': sim_dt,
            'action_scale': action_scale,
            'ctrl_every_n': ctrl_every_n,
            'ref_nb_keyframes': ref_nb_keyframes,
            'default_ctrl': default_ctrl.tolist(),
            'obs_size': obs_size,
            'act_size': act_size,
            'ee_body_names': ee_names,
            'num_steps': len(diag_obs),
            'obs': diag_obs,
            'actions': diag_actions,
            'qpos': all_qpos,
            'times': all_times,
        }
        diag_path = out_dir / 'cpu_diagnostic.json'
        with open(diag_path, 'w') as f:
            json.dump(diag_data, f)
        print(f"Diagnostic: {diag_path} ({len(diag_obs)} steps)")

    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='MuJoCo CPU + onnxruntime policy assessment (mirrors Unity)'
    )
    parser.add_argument('log_dir', nargs='?', type=Path, default=None,
                        help='Hydra log directory with trained checkpoint + ONNX')
    parser.add_argument('--onnx', type=Path, default=None,
                        help='ONNX model path (standalone mode, requires --metadata)')
    parser.add_argument('--metadata', type=Path, default=None,
                        help='Metadata sidecar JSON (standalone mode, requires --onnx)')
    parser.add_argument('--output-dir', type=Path, default=None,
                        help='Output directory for eval_cpu_metrics.json')
    parser.add_argument('--duration', type=float, default=10.0,
                        help='Assessment duration in seconds (default: 10)')
    parser.add_argument('--commands', type=Path, default=None,
                        help='Joystick command schedule JSON (for joystick models)')
    parser.add_argument('--diagnostic', action='store_true',
                        help='Save per-step obs, actions, qpos for frame-by-frame comparison')
    parser.add_argument('--style', type=str, default=None,
                        help='Style override for multi-motion models: motion index (0-7), '
                             '"zeros" (no-style), "uniform" (equal blend), or comma-separated vector')
    parser.add_argument('--ref-motion', type=str, default=None,
                        help='Override reference motion CSV for metrics (for per-style evaluation)')
    args = parser.parse_args()

    if args.onnx and args.metadata:
        cfg = load_config_from_metadata(args.metadata)
        run_cpu_assessment(
            onnx_path=args.onnx, config=cfg,
            output_dir=args.output_dir, duration=args.duration,
            diagnostic=args.diagnostic, commands_path=args.commands,
            style_override=args.style, ref_motion_override=args.ref_motion,
        )
    elif args.log_dir:
        run_cpu_assessment(
            log_dir=args.log_dir, output_dir=args.output_dir,
            duration=args.duration, diagnostic=args.diagnostic,
            commands_path=args.commands, style_override=args.style,
            ref_motion_override=args.ref_motion,
        )
    else:
        parser.error('Provide log_dir or both --onnx and --metadata')


if __name__ == '__main__':
    main()
