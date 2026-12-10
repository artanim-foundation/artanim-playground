#!/usr/bin/env python3
"""Validate joystick policy: CPU vs Unity comparison with command tracking metrics.

Loads CPU eval results (eval_cpu_metrics.json) and Unity headless test results
(test_qpos_*.json), recomputes joystick tracking metrics on Unity qpos using
the same command schedule, and produces a side-by-side comparison report.

Metrics per segment (after 0.5s settling):
  - tracking_lin_vel: exp(-sigma * ||cmd_xy - vel_xy||^2)
  - tracking_ang_vel: exp(-sigma * (cmd_yaw - ang_vel_z)^2)
  - mean_speed, speed_error

Trajectory-level:
  - qpos RMSE between CPU and Unity (aligned by time)
  - survival_rate, avg_height, jitter

Usage:
  uv run validation/validate_joystick.py logs/{experiment}
  uv run validation/validate_joystick.py logs/{experiment} --commands validation/joystick_commands.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

UNITY_PROJECT = PROJECT_ROOT / 'unity_physics_controller'
EXPORTS_DIR = UNITY_PROJECT / 'Exports'
DEFAULT_COMMANDS = PROJECT_ROOT / 'validation' / 'joystick_commands.json'


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def find_unity_qpos(experiment_name: str) -> Path | None:
    """Find test_qpos_*{experiment_name}*.json in Exports/."""
    for search_dir in (EXPORTS_DIR, UNITY_PROJECT):
        if not search_dir.exists():
            continue
        for p in search_dir.glob(f'test_qpos_*{experiment_name}*.json'):
            return p
        # Partial match: strip date prefix
        parts = experiment_name.split('-', 2)
        if len(parts) >= 3:
            short_name = parts[2]
            for p in search_dir.glob(f'test_qpos_*{short_name}*.json'):
                return p
    return None


# ---------------------------------------------------------------------------
# Unity joystick metrics computation
# ---------------------------------------------------------------------------

def compute_unity_joystick_metrics(
    unity_data: dict,
    schedule: list[dict],
    mjcf_path: str,
    ctrl_dt: float,
    tracking_sigma: float = 0.25,
    settling_time: float = 0.5,
) -> tuple[list[dict], dict]:
    """Compute joystick tracking metrics from Unity qpos trajectory.

    Returns (segments, aggregate) matching the CPU output format.
    """
    import mujoco
    from validation.eval_policy import get_local_linvel

    qpos_array = np.array(unity_data['qpos'], dtype=np.float64)
    times_array = np.array(unity_data['times'], dtype=np.float64)

    model = mujoco.MjModel.from_xml_path(mjcf_path)
    data = mujoco.MjData(model)

    segments = []
    for i, entry in enumerate(schedule):
        t_start = entry['t']
        t_end = schedule[i + 1]['t'] if i + 1 < len(schedule) else times_array[-1] + ctrl_dt
        cmd = np.array(entry['command'], dtype=np.float32)

        t_settle = t_start + settling_time
        mask = (times_array >= t_settle) & (times_array < t_end)
        if mask.sum() < 2:
            continue

        frame_indices = np.where(mask)[0]
        lin_vel_errors = []
        ang_vel_errors = []
        speeds = []

        for fi in frame_indices:
            data.qpos[:] = qpos_array[fi]
            if fi > 0:
                mujoco.mj_differentiatePos(model, data.qvel, ctrl_dt, qpos_array[fi - 1], qpos_array[fi])
            else:
                data.qvel[:] = 0
            mujoco.mj_forward(model, data)

            local_vel = get_local_linvel(model, data)
            ang_vel_z = data.qvel[5]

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

    aggregate = {}
    if segments:
        aggregate = {
            'command_tracking_score': float(np.mean([
                (s['tracking_lin_vel'] + s['tracking_ang_vel']) / 2.0 for s in segments
            ])),
            'mean_tracking_lin_vel': float(np.mean([s['tracking_lin_vel'] for s in segments])),
            'mean_tracking_ang_vel': float(np.mean([s['tracking_ang_vel'] for s in segments])),
            'mean_speed_error': float(np.mean([s['speed_error'] for s in segments])),
        }

    return segments, aggregate


def compute_qpos_rmse(cpu_qpos: np.ndarray, unity_qpos: np.ndarray) -> dict:
    """Compute qpos RMSE between CPU and Unity trajectories (aligned by length).

    Returns per-joint and total RMSE. Skips root x,y (index 0,1) which diverge
    due to drift accumulation.
    """
    n = min(len(cpu_qpos), len(unity_qpos))
    cpu = cpu_qpos[:n]
    unity = unity_qpos[:n]

    # Full qpos RMSE (skip root x,y)
    diff = cpu[:, 2:] - unity[:, 2:]
    total_rmse = float(np.sqrt(np.mean(diff ** 2)))

    # Root height (z) RMSE
    height_rmse = float(np.sqrt(np.mean((cpu[:, 2] - unity[:, 2]) ** 2)))

    # Joint angles RMSE (skip root 7-DOF)
    joint_diff = cpu[:, 7:] - unity[:, 7:]
    joint_rmse = float(np.sqrt(np.mean(joint_diff ** 2)))

    return {
        'total_rmse': total_rmse,
        'height_rmse': height_rmse,
        'joint_rmse': joint_rmse,
        'aligned_frames': n,
    }


def compute_stability_metrics(qpos_array: np.ndarray, ctrl_dt: float) -> dict:
    """Basic stability metrics from a qpos trajectory."""
    heights = qpos_array[:, 2]
    avg_height = float(np.mean(heights))
    min_height = float(np.min(heights))

    # Jitter: mean acceleration magnitude of root position
    if len(qpos_array) > 2:
        root_pos = qpos_array[:, :3]
        vel = np.diff(root_pos, axis=0) / ctrl_dt
        acc = np.diff(vel, axis=0) / ctrl_dt
        jitter = float(np.mean(np.linalg.norm(acc, axis=1)))
    else:
        jitter = 0.0

    # Survival: assume survived if height stayed above half of initial height
    initial_height = heights[0]
    survival = float(np.mean(heights > initial_height * 0.3))

    return {
        'avg_height': avg_height,
        'min_height': min_height,
        'jitter': jitter,
        'survival_rate': survival,
    }


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def print_report(
    experiment_name: str,
    cpu_segments: list[dict],
    unity_segments: list[dict],
    cpu_aggregate: dict,
    unity_aggregate: dict,
    qpos_comparison: dict | None,
    cpu_stability: dict,
    unity_stability: dict,
) -> tuple[bool, dict]:
    """Print side-by-side CPU vs Unity joystick validation report."""
    W = 100

    print()
    print('=' * W)
    print(f"  Joystick Validation Report -- {experiment_name}")
    print('=' * W)

    # Per-segment comparison
    print(f"\n  {'Segment':<16} {'Command':>16}  {'CPU Lin':>8} {'Uni Lin':>8} {'Diff':>7}  {'CPU Ang':>8} {'Uni Ang':>8} {'Diff':>7}")
    print(f"  {'-' * (W - 4)}")

    segment_diffs = []
    # Match segments by label
    unity_by_label = {s['label']: s for s in unity_segments}

    for cs in cpu_segments:
        us = unity_by_label.get(cs['label'])
        if us is None:
            continue
        cmd_str = f"[{cs['command'][0]:+.1f},{cs['command'][1]:+.1f},{cs['command'][2]:+.1f}]"
        lin_diff = cs['tracking_lin_vel'] - us['tracking_lin_vel']
        ang_diff = cs['tracking_ang_vel'] - us['tracking_ang_vel']
        segment_diffs.append({'label': cs['label'], 'lin_diff': lin_diff, 'ang_diff': ang_diff})

        print(f"  {cs['label']:<16} {cmd_str:>16}  {cs['tracking_lin_vel']:>8.3f} {us['tracking_lin_vel']:>8.3f} {lin_diff:>+7.3f}  {cs['tracking_ang_vel']:>8.3f} {us['tracking_ang_vel']:>8.3f} {ang_diff:>+7.3f}")

    # Aggregate
    print(f"  {'-' * (W - 4)}")
    if cpu_aggregate and unity_aggregate:
        lin_agg_diff = cpu_aggregate['mean_tracking_lin_vel'] - unity_aggregate['mean_tracking_lin_vel']
        ang_agg_diff = cpu_aggregate['mean_tracking_ang_vel'] - unity_aggregate['mean_tracking_ang_vel']
        print(f"  {'AGGREGATE':<16} {'':>16}  {cpu_aggregate['mean_tracking_lin_vel']:>8.3f} {unity_aggregate['mean_tracking_lin_vel']:>8.3f} {lin_agg_diff:>+7.3f}  {cpu_aggregate['mean_tracking_ang_vel']:>8.3f} {unity_aggregate['mean_tracking_ang_vel']:>8.3f} {ang_agg_diff:>+7.3f}")
        print(f"  {'Score':<16} {'':>16}  {'CPU':>8} {cpu_aggregate['command_tracking_score']:>8.3f} {'':>7}  {'Unity':>8} {unity_aggregate['command_tracking_score']:>8.3f}")

    # Stability comparison
    print(f"\n  {'Stability':<24} {'CPU':>10} {'Unity':>10} {'Diff':>10}")
    print(f"  {'-' * 56}")
    for key in ('survival_rate', 'avg_height', 'min_height', 'jitter'):
        cv = cpu_stability.get(key, 0)
        uv = unity_stability.get(key, 0)
        diff = cv - uv
        print(f"  {key:<24} {cv:>10.3f} {uv:>10.3f} {diff:>+10.3f}")

    # qpos RMSE
    if qpos_comparison:
        print(f"\n  qpos RMSE (CPU vs Unity, {qpos_comparison['aligned_frames']} frames):")
        print(f"    Total (skip x,y): {qpos_comparison['total_rmse']:.4f}")
        print(f"    Height (z):       {qpos_comparison['height_rmse']:.4f}")
        print(f"    Joints (7:):      {qpos_comparison['joint_rmse']:.4f}")

    # Pass/fail: tracking difference > 0.2 is a failure, qpos RMSE > 0.5 is a failure
    failures = []
    if cpu_aggregate and unity_aggregate:
        lin_diff = abs(cpu_aggregate['mean_tracking_lin_vel'] - unity_aggregate['mean_tracking_lin_vel'])
        ang_diff = abs(cpu_aggregate['mean_tracking_ang_vel'] - unity_aggregate['mean_tracking_ang_vel'])
        if lin_diff > 0.2:
            failures.append(f'lin_vel_tracking_diff={lin_diff:.3f}')
        if ang_diff > 0.2:
            failures.append(f'ang_vel_tracking_diff={ang_diff:.3f}')
    if qpos_comparison and qpos_comparison['joint_rmse'] > 0.5:
        failures.append(f"joint_rmse={qpos_comparison['joint_rmse']:.4f}")

    passed = len(failures) == 0
    status = 'PASS' if passed else f"FAIL ({', '.join(failures)})"
    print(f"\n  Status: {status}")
    print('=' * W)

    report = {
        'experiment': experiment_name,
        'passed': passed,
        'failures': failures,
        'cpu_aggregate': cpu_aggregate,
        'unity_aggregate': unity_aggregate,
        'cpu_segments': cpu_segments,
        'unity_segments': unity_segments,
        'qpos_comparison': qpos_comparison,
        'cpu_stability': cpu_stability,
        'unity_stability': unity_stability,
    }
    return passed, report


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_joystick_validation(
    log_dir: Path,
    commands_path: Path | None = None,
) -> tuple[bool, dict]:
    """Run joystick validation for an experiment. Returns (passed, report)."""
    from validation.eval_policy import load_config, load_command_schedule

    experiment_name = log_dir.name
    ckpt_dir = log_dir / 'checkpoints'

    # Load CPU results
    cpu_data = load_json(ckpt_dir / 'eval_cpu_metrics.json')
    if not cpu_data:
        print(f"ERROR: eval_cpu_metrics.json not found in {ckpt_dir}")
        return False, {}

    if not cpu_data.get('is_joystick'):
        print(f"ERROR: CPU eval was not run in joystick mode. Re-run with --commands.")
        return False, {}

    # Load command schedule
    if commands_path is None:
        commands_path = DEFAULT_COMMANDS
    schedule = load_command_schedule(commands_path)
    print(f"Command schedule: {len(schedule)} entries from {commands_path.name}")

    # Get config for MJCF path
    cfg = load_config(log_dir)
    mjcf_file = cfg.get('motion', {}).get('mjcf_file') or cfg['env'].get('mjcf_file', '')
    mjcf_path = str(PROJECT_ROOT / mjcf_file)
    ctrl_dt = cfg['env']['ctrl_dt']

    # CPU data
    cpu_segments = cpu_data.get('joystick_segments', [])
    cpu_aggregate = cpu_data.get('joystick_aggregate', {})
    cpu_qpos = np.array(cpu_data['qpos']['qpos'])
    cpu_stability = compute_stability_metrics(cpu_qpos, ctrl_dt)

    # Find and load Unity data
    unity_qpos_path = find_unity_qpos(experiment_name)
    unity_segments = []
    unity_aggregate = {}
    unity_stability = {}
    qpos_comparison = None

    if unity_qpos_path:
        print(f"Unity qpos: {unity_qpos_path.name}")
        unity_data = load_json(unity_qpos_path)

        if unity_data and 'qpos' in unity_data and 'times' in unity_data:
            unity_qpos = np.array(unity_data['qpos'], dtype=np.float64)

            # Compute joystick tracking on Unity trajectory
            unity_segments, unity_aggregate = compute_unity_joystick_metrics(
                unity_data, schedule, mjcf_path, ctrl_dt,
            )

            # Stability
            unity_stability = compute_stability_metrics(unity_qpos, ctrl_dt)

            # qpos RMSE
            qpos_comparison = compute_qpos_rmse(cpu_qpos, unity_qpos)
    else:
        print(f"WARNING: No Unity qpos found for {experiment_name}")
        print("  Run Unity headless test first, or use --skip-unity in the pipeline.")

    # Print report
    passed, report = print_report(
        experiment_name, cpu_segments, unity_segments,
        cpu_aggregate, unity_aggregate, qpos_comparison,
        cpu_stability, unity_stability,
    )

    # Save report
    report_path = ckpt_dir / 'joystick_validation_report.json'
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    print(f"\nReport saved: {report_path}")

    return passed, report


def main():
    parser = argparse.ArgumentParser(
        description='Validate joystick policy: CPU vs Unity comparison'
    )
    parser.add_argument('log_dir', type=Path,
                        help='Hydra log directory with trained checkpoint')
    parser.add_argument('--commands', type=Path, default=None,
                        help='Joystick command schedule JSON (default: validation/joystick_commands.json)')
    args = parser.parse_args()

    log_dir = args.log_dir.resolve()
    if not log_dir.exists():
        print(f"ERROR: Log directory not found: {log_dir}")
        sys.exit(1)

    passed, _ = run_joystick_validation(log_dir, args.commands)
    sys.exit(0 if passed else 1)


if __name__ == '__main__':
    main()
