#!/usr/bin/env python3
"""Render motion videos from test qpos trajectories using MuJoCo offscreen renderer.

Supports both Unity headless test results and validation comparison experiments
(DeepMimic + AMP). Renders with a tracking camera that follows the humanoid root.

Not part of the automated pipeline — run manually after pipeline completion.

Input (Unity mode):
  unity_physics_controller/Exports/test_qpos_*.json (from TestAMPMotion.cs)

Input (comparison mode):
  validation/deepmimic/results/{experiment}/*_REF.csv, *_CPU.csv, *_UNITY.csv

Output:
  MP4 videos alongside the input files

Usage:
  # Render from Unity test results (all scenes)
  uv run validation/render_amp_video.py

  # Render REF/CPU/Unity videos for all comparison experiments
  uv run validation/render_amp_video.py --comparison

  # Render a single experiment from its log directory
  uv run validation/render_amp_video.py --log-dir logs/{experiment}
"""

import argparse
import json
import os
import platform
import sys
from pathlib import Path

if platform.system() == 'Linux':
    os.environ['MUJOCO_GL'] = 'egl'

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
os.chdir(PROJECT_ROOT)

import mediapy as media
import mujoco
import numpy as np
import pandas as pd

UNITY_PROJECT = PROJECT_ROOT / 'unity_physics_controller'
EXPORTS_DIR = UNITY_PROJECT / 'Exports'
DEFAULT_RESULTS = EXPORTS_DIR / 'test_motion_results.json'
DEFAULT_OUTPUT = EXPORTS_DIR
COMPARISON_RESULTS = PROJECT_ROOT / 'validation' / 'deepmimic' / 'results'

# MJCF models — _mink (nq=54) matches Unity scenes, _mjx (nq=47) is for training
MJCF_PATH = UNITY_PROJECT / 'Assets' / 'mujoco_model' / '20251029_T-Pose_MM_ragdoll_mjx.xml'
MJCF_PATH_MINK = UNITY_PROJECT / 'Assets' / 'mujoco_model' / '20251001_WalkCycleNeutral_MM_mink.xml'

ONNX_DIR = UNITY_PROJECT / 'Assets' / 'onnx'
RESULTS_DIR = PROJECT_ROOT / 'validation' / 'results'


def _discover_experiments(prefix: str) -> list[str]:
    """Auto-discover experiments from Assets/onnx/ by prefix."""
    if not ONNX_DIR.exists():
        return []
    experiments = []
    for onnx_path in sorted(ONNX_DIR.glob(f'{prefix}-*.onnx')):
        meta_path = onnx_path.with_name(onnx_path.stem + '_metadata.json')
        if not meta_path.exists():
            continue
        experiment = onnx_path.stem[len(prefix) + 1:]
        if 'test-pipeline' in experiment:
            continue
        experiments.append(f'logs/{experiment}')
    return experiments


def _draw_command_arrow(scn, cmd, root_pos, root_quat):
    """Draw a joystick command arrow above the character's head."""
    from mujoco_playground._src.gait import draw_joystick_command
    # Compute yaw from root quaternion (w,x,y,z)
    w, x, y, z = root_quat
    yaw = -np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    xyz = np.array([root_pos[0], root_pos[1], root_pos[2] + 1.5])
    scl = max(np.linalg.norm(cmd[:2]), 0.3)
    draw_joystick_command(scn, cmd, xyz, yaw, rgba=[0.8, 0.2, 0.2, 0.9], radius=0.025, scl=scl)


def render_qpos_video(
    mj_model: mujoco.MjModel,
    qpos_trajectory: list[np.ndarray],
    output_path: Path,
    fps: float = 50.0,
    width: int = 800,
    height: int = 600,
    camera: str = 'track',
    commands: list | None = None,
):
    """Render a qpos trajectory to MP4 with a tracking camera.

    If commands is provided (list of [vx, vy, vtheta] per frame), draws a
    directional arrow above the character showing the joystick target.
    """
    renderer = mujoco.Renderer(mj_model, height=height, width=width)

    scene_option = mujoco.MjvOption()
    scene_option.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = False
    scene_option.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = False
    scene_option.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = False

    cam_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_CAMERA, camera)

    frames = []
    for i, qpos in enumerate(qpos_trajectory):
        d = mujoco.MjData(mj_model)
        d.qpos[:] = qpos
        mujoco.mj_forward(mj_model, d)

        if cam_id >= 0:
            d.cam_xpos[cam_id, :2] = mj_model.cam_pos0[cam_id, :2] + d.qpos[:2]

        renderer.update_scene(d, camera=camera, scene_option=scene_option)

        # Draw joystick command arrow if commands provided
        if commands is not None and i < len(commands):
            cmd = commands[i]
            if any(abs(c) > 0.01 for c in cmd):
                _draw_command_arrow(renderer.scene, cmd, qpos[:3], qpos[3:7])

        frames.append(renderer.render().copy())

    output_path.parent.mkdir(parents=True, exist_ok=True)
    media.write_video(str(output_path), frames, fps=fps, qp=23)
    renderer.close()
    return frames


# ---------------------------------------------------------------------------
# Unity test results mode (original)
# ---------------------------------------------------------------------------

def load_qpos_file(results_dir: Path, scene_name: str):
    """Load per-scene qpos trajectory file written by Unity TestAMPMotion.

    Searches results_dir first, then falls back to UNITY_PROJECT root for legacy files.
    Returns (nq, qpos_arrays, times) or None.
    """
    qpos_path = results_dir / f'test_qpos_{scene_name}.json'
    if not qpos_path.exists():
        qpos_path = UNITY_PROJECT / f'test_qpos_{scene_name}.json'
    if not qpos_path.exists():
        return None
    with open(qpos_path) as f:
        data = json.load(f)
    nq = data['nq']
    qpos_arrays = [np.array(q, dtype=np.float64) for q in data['qpos']]
    times = data.get('times')
    return nq, qpos_arrays, times


def deduplicate_qpos(qpos_arrays, times=None):
    """Remove consecutive duplicate frames, returning unique qpos and their times."""
    if not qpos_arrays:
        return qpos_arrays, times or []
    unique_q = [qpos_arrays[0]]
    unique_t = [times[0]] if times else []
    for i, q in enumerate(qpos_arrays[1:], 1):
        if not np.array_equal(q, unique_q[-1]):
            unique_q.append(q)
            if times:
                unique_t.append(times[i])
    return unique_q, unique_t


def compute_fps(times):
    """Compute real-time fps from simulation timestamps."""
    if not times or len(times) < 2:
        return None
    dts = [times[i+1] - times[i] for i in range(len(times)-1)]
    dts = [dt for dt in dts if dt > 1e-6]
    if not dts:
        return None
    median_dt = sorted(dts)[len(dts)//2]
    return 1.0 / median_dt


def render_scene_result(result: dict, mj_model: mujoco.MjModel, output_dir: Path,
                        results_dir: Path):
    """Render one scene result to video. Returns (video_path, fell)."""
    scene_name = result['scene_name']

    loaded = load_qpos_file(results_dir, scene_name)
    if loaded is None:
        print(f'  {scene_name}: no qpos file found, skipping video')
        return None, result.get('min_height', 1.0) < 0.3
    nq, qpos_arrays, times = loaded

    if nq != mj_model.nq:
        print(f'  {scene_name}: nq mismatch (file={nq}, model={mj_model.nq}), skipping')
        return None, True

    raw_count = len(qpos_arrays)
    qpos_arrays, times = deduplicate_qpos(qpos_arrays, times)

    fps = compute_fps(times) if times else None
    if fps is None or fps > 500 or fps < 1:
        fps = 50.0
        fps_source = 'fallback'
    else:
        fps_source = 'sim time'

    duration = len(qpos_arrays) / fps
    print(f'  {scene_name}: {len(qpos_arrays)} unique frames (from {raw_count}), '
          f'fps={fps:.0f} ({fps_source}), {duration:.1f}s')

    video_path = output_dir / f'{scene_name}.mp4'
    render_qpos_video(mj_model, qpos_arrays, video_path, fps=fps)

    min_h = result.get('min_height', 1.0)
    fell = min_h < 0.3
    status = 'FELL' if fell else 'OK'
    print(f'  Video saved: {video_path} [{status}]')
    return video_path, fell


def run_unity_results(args):
    """Render videos from Unity headless test results."""
    if not args.results.exists():
        print(f'Results file not found: {args.results}')
        print('Run Unity headless test first: uv run validation/run_unity_tests.py')
        sys.exit(1)

    with open(args.results) as f:
        results = json.load(f)

    print(f'Test results: {args.results.name} ({results.get("timestamp", "unknown")})')
    print(f'Scenes: {results.get("num_scenes", 0)}')

    results_dir = args.results.parent

    if args.mjcf:
        mjcf_path = args.mjcf
    else:
        first_scene = results['results'][0]['scene_name'] if results.get('results') else None
        first_qpos = load_qpos_file(results_dir, first_scene) if first_scene else None
        first_nq = first_qpos[0] if first_qpos else 47
        mjcf_path = MJCF_PATH_MINK if first_nq == 54 else MJCF_PATH
        print(f'Auto-selected model for nq={first_nq}')

    print(f'Loading MJCF model: {mjcf_path.name} ...')
    mj_model = mujoco.MjModel.from_xml_path(str(mjcf_path))
    print(f'Model loaded (nq={mj_model.nq}, nv={mj_model.nv})')

    videos = []
    for r in results.get('results', []):
        video_path, fell = render_scene_result(r, mj_model, args.output_dir, results_dir)
        videos.append((r['scene_name'], video_path, fell))

    print(f'\n{"=" * 60}')
    rendered = sum(1 for _, v, _ in videos if v)
    print(f'Videos rendered: {rendered}/{len(videos)}')
    for name, video_path, fell in videos:
        status = 'FELL' if fell else 'OK'
        path_str = str(video_path) if video_path else 'SKIPPED'
        print(f'  [{status}] {name}: {path_str}')
    print(f'{"=" * 60}')


# ---------------------------------------------------------------------------
# Comparison mode — render REF/CPU/Unity videos for each experiment
# ---------------------------------------------------------------------------

def load_ref_qpos(ref_csv_path: Path, nq: int) -> np.ndarray:
    """Load reference motion CSV. First 3 columns are frame/time/phase, then qpos."""
    raw = pd.read_csv(ref_csv_path)
    return raw.iloc[:, 3:3 + nq].values.astype(np.float64)


def load_cpu_qpos(metrics_path: Path) -> tuple[np.ndarray, float, list | None]:
    """Load CPU assessment qpos from eval_cpu_metrics.json.

    Returns (qpos_array, ctrl_dt, commands_or_None).
    """
    with open(metrics_path) as f:
        d = json.load(f)
    commands = d.get('commands', None)
    return np.array(d['qpos']['qpos'], dtype=np.float64), d['ctrl_dt'], commands


def load_unity_qpos_for_experiment(experiment_name: str, ctrl_dt: float) -> np.ndarray | None:
    """Load Unity headless test qpos, subsampled to ctrl_dt intervals."""
    p = None
    for search_dir in (EXPORTS_DIR, UNITY_PROJECT):
        for prefix in ('DeepMimic-', 'AMP-', ''):
            candidate = search_dir / f'test_qpos_{prefix}{experiment_name}.json'
            if candidate.exists():
                p = candidate
                break
        if p:
            break
    if p is None:
        return None

    with open(p) as f:
        d = json.load(f)

    qpos_all = np.array(d['qpos'], dtype=np.float64)
    times = np.array(d['times'], dtype=np.float64)

    # Subsample: pick last frame at each ctrl_dt boundary
    last_indices = []
    for i, t in enumerate(times):
        if i == len(times) - 1 or times[i + 1] != t:
            last_indices.append(i)
    last_indices = np.array(last_indices)
    unique_times = times[last_indices]

    target_times = np.arange(0, unique_times[-1], ctrl_dt)
    selected = []
    for t_target in target_times:
        idx = np.argmin(np.abs(unique_times - t_target))
        selected.append(last_indices[idx])

    return qpos_all[selected]


def _load_experiment_config(experiment_name: str, log_dir: Path | None) -> dict:
    """Load config from log_dir or Assets/onnx/ metadata sidecar."""
    if log_dir is not None and log_dir.exists():
        from validation.eval_policy import load_config
        return load_config(log_dir)
    from validation.eval_policy import load_config_from_metadata
    for prefix in ('AMP', 'DeepMimic'):
        meta_path = ONNX_DIR / f'{prefix}-{experiment_name}_metadata.json'
        if meta_path.exists():
            return load_config_from_metadata(meta_path)
    raise FileNotFoundError(f'No config for {experiment_name}')


def _find_cpu_metrics(experiment_name: str, log_dir: Path | None) -> Path | None:
    """Find eval_cpu_metrics.json in log_dir/checkpoints/ or validation/results/."""
    candidates = []
    if log_dir is not None:
        candidates.append(log_dir / 'checkpoints' / 'eval_cpu_metrics.json')
    candidates.append(RESULTS_DIR / experiment_name / 'eval_cpu_metrics.json')
    for p in candidates:
        if p.exists():
            return p
    return None


def render_comparison_experiment(log_dir: Path, output_dir: Path):
    """Render REF, CPU, and Unity videos for one experiment.

    log_dir can point to a non-existent directory -- config and CPU metrics
    are loaded from Assets/onnx/ metadata and validation/results/ if needed.
    """
    log_dir = log_dir.resolve()
    experiment_name = log_dir.name
    actual_log_dir = log_dir if log_dir.exists() else None

    cfg = _load_experiment_config(experiment_name, actual_log_dir)

    mjcf_file = cfg.get('motion', {}).get('mjcf_file') or cfg['env'].get('mjcf_file', '')
    ref_data_csv = cfg.get('motion', {}).get('ref_data') or cfg['env'].get('ref_data', '')
    if isinstance(ref_data_csv, list):
        ref_data_csv = ref_data_csv[0]
    ctrl_dt = cfg['env']['ctrl_dt']

    mjcf_path = PROJECT_ROOT / mjcf_file
    ref_csv_path = PROJECT_ROOT / ref_data_csv
    motion_name = Path(ref_data_csv).stem

    out_dir = output_dir / experiment_name
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f'\n{"=" * 70}')
    print(f'  Rendering: {experiment_name}')
    print(f'  Motion: {motion_name}  ctrl_dt={ctrl_dt}')
    print(f'{"=" * 70}')

    model = mujoco.MjModel.from_xml_path(str(mjcf_path))
    fps = 1.0 / ctrl_dt

    # REF -- subsample from CSV frame rate to ctrl_dt (same as training/inference)
    ref_qpos = load_ref_qpos(ref_csv_path, model.nq)
    df_head = pd.read_csv(ref_csv_path, nrows=2)
    frame_duration = round(float(df_head['time'].iloc[1] - df_head['time'].iloc[0]), 3)
    nb_skip = round(ctrl_dt / frame_duration)
    ref_qpos = ref_qpos[::nb_skip]
    ref_video = out_dir / f'{motion_name}_REF.mp4'
    print(f'  REF: {len(ref_qpos)} frames (subsampled skip={nb_skip}) -> {ref_video.name}')
    render_qpos_video(model, list(ref_qpos), ref_video, fps=fps)

    # CPU
    metrics_path = _find_cpu_metrics(experiment_name, actual_log_dir)
    if metrics_path is not None:
        cpu_qpos, _, commands = load_cpu_qpos(metrics_path)
        cpu_video = out_dir / f'{motion_name}_CPU.mp4'
        print(f'  CPU: {len(cpu_qpos)} frames -> {cpu_video.name}')
        render_qpos_video(model, list(cpu_qpos), cpu_video, fps=fps, commands=commands)
    else:
        print(f'  CPU: eval_cpu_metrics.json not found, skipping')

    # Unity
    unity_qpos = load_unity_qpos_for_experiment(experiment_name, ctrl_dt)
    if unity_qpos is not None:
        unity_video = out_dir / f'{motion_name}_UNITY.mp4'
        print(f'  UNITY: {len(unity_qpos)} frames -> {unity_video.name}')
        render_qpos_video(model, list(unity_qpos), unity_video, fps=fps)
    else:
        print(f'  UNITY: no qpos found, skipping')

    print(f'  Videos saved to {out_dir}/')


def run_comparison(experiments: list[str], output_dir: Path):
    """Render videos for all comparison experiments."""
    rendered = 0
    for exp_path in experiments:
        log_dir = PROJECT_ROOT / exp_path
        try:
            render_comparison_experiment(log_dir, output_dir)
            rendered += 1
        except FileNotFoundError as e:
            print(f'WARNING: {e}, skipping')

    print(f'\n{"=" * 60}')
    print(f'Rendered {rendered}/{len(experiments)} experiments')
    print(f'Output: {output_dir}/')
    print(f'{"=" * 60}')


def main():
    parser = argparse.ArgumentParser(
        description='Render motion videos from qpos trajectories (Unity tests or comparison experiments)')
    parser.add_argument('--results', type=Path, default=DEFAULT_RESULTS,
                        help=f'Results JSON path (default: {DEFAULT_RESULTS})')
    parser.add_argument('--output-dir', type=Path, default=None,
                        help='Output directory for videos')
    parser.add_argument('--mjcf', type=Path, default=None,
                        help='MJCF model path (auto-detected if not specified)')
    parser.add_argument('--comparison', action='store_true',
                        help='Render REF/CPU/Unity videos for all 15 comparison experiments')
    parser.add_argument('--log-dir', type=Path, default=None,
                        help='Render videos for a single experiment log directory')
    args = parser.parse_args()

    if args.comparison:
        out = args.output_dir or COMPARISON_RESULTS
        all_experiments = _discover_experiments('DeepMimic') + _discover_experiments('AMP')
        run_comparison(all_experiments, out)
    elif args.log_dir:
        out = args.output_dir or COMPARISON_RESULTS
        render_comparison_experiment(args.log_dir, out)
    else:
        if args.output_dir is None:
            args.output_dir = DEFAULT_OUTPUT
        run_unity_results(args)


if __name__ == '__main__':
    main()
