#!/usr/bin/env python3
"""Validate Unity motion against MJX and MuJoCo CPU references.

Three-way comparison: MJX GPU (training) / MuJoCo CPU+ONNX / Unity.
Computes reward metrics from Unity qpos via mj_forward(), prints
side-by-side table with pass/fail analysis.

Usage:
  uv run validation/validate_unity_metrics.py logs/{experiment}
  uv run validation/validate_unity_metrics.py logs/{experiment} --skip-unity-compute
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

# Metric groups for the report table
PRIMARY_METRICS = ['imitation_pos', 'imitation_vel', 'imitation_com',
                   'imitation_com_vel', 'imitation_endeffector']
STABILITY_METRICS = ['survival_rate', 'avg_height', 'distance']
SECONDARY_METRICS = ['orientation', 'lin_vel_z', 'ang_vel_xy',
                     'joint_deviation_hip', 'joint_deviation_knee',
                     'dof_pos_limits', 'pose', 'alive']

# Velocity-sensitive metrics (used to decide fd vs mjd recommendation)
VELOCITY_METRICS = ['imitation_vel', 'imitation_com_vel', 'ang_vel_xy', 'lin_vel_z']


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def find_unity_qpos(experiment_name: str) -> Path | None:
    """Find test_qpos_*{experiment_name}*.json in Exports/ (fallback: project root)."""
    for search_dir in (EXPORTS_DIR, UNITY_PROJECT):
        for p in search_dir.glob(f'test_qpos_*{experiment_name}*.json'):
            return p
        # Try partial match: strip date prefix from experiment name
        parts = experiment_name.split('-', 2)
        if len(parts) >= 3:
            short_name = parts[2]  # e.g. "exp2-mimickit-full"
            for p in search_dir.glob(f'test_qpos_*{short_name}*.json'):
                return p
    return None


# ---------------------------------------------------------------------------
# Unity metrics computation
# ---------------------------------------------------------------------------

def compute_unity_metrics(
    qpos_path: Path,
    mjcf_path: str,
    ref_csv: str,
    ctrl_dt: float,
    max_duration: float | None = None,
) -> tuple[dict, dict]:
    """Load Unity qpos JSON, compute trajectory metrics with both qvel methods.

    Deduplicates frames with the same timestamp (editor records faster than
    physics) and optionally truncates to max_duration seconds for fair
    comparison with CPU eval.

    Returns (metrics_finite_diff, metrics_mj_differentiate).
    """
    from validation.metrics import MotionMetricsComputer

    data = load_json(qpos_path)
    if data is None:
        return {}, {}

    qpos_array = np.array(data['qpos'], dtype=np.float64)
    times = np.array(data['times'], dtype=np.float64)

    # Deduplicate frames at the same simulation time (editor update runs
    # faster than physics, producing duplicate qpos entries).
    if len(times) > 1:
        dt = np.diff(times)
        keep = np.concatenate([[True], dt > 1e-6])
        if keep.sum() < len(times):
            orig = len(times)
            qpos_array = qpos_array[keep]
            times = times[keep]
            print(f"  Deduplicated: {orig} → {len(times)} frames ({orig - len(times)} duplicates removed)")

    # Truncate to max_duration for fair comparison with CPU eval
    if max_duration is not None and len(times) > 0:
        t0 = times[0]
        mask = times <= t0 + max_duration
        if mask.sum() < len(times):
            orig = len(times)
            qpos_array = qpos_array[mask]
            times = times[mask]
            print(f"  Truncated to {max_duration}s: {orig} → {len(times)} frames")

    computer = MotionMetricsComputer(
        mjcf_path=mjcf_path,
        ref_motion_csv=ref_csv,
        ctrl_dt=ctrl_dt,
    )

    metrics_fd = computer.compute_trajectory_metrics(
        qpos_array, times, qvel_method="finite_diff"
    )
    metrics_mjd = computer.compute_trajectory_metrics(
        qpos_array, times, qvel_method="mj_differentiate"
    )
    return metrics_fd, metrics_mjd


# ---------------------------------------------------------------------------
# Metric extraction helpers
# ---------------------------------------------------------------------------

def get_metric_val(aggregate: dict, key: str) -> tuple[float | None, float | None]:
    """Extract (mean, std) from an aggregate dict.

    MJX reference stores reward metrics as {"mean": ..., "std": ...}.
    CPU/Unity metrics use "{key}_mean" and "{key}_std" flat keys.
    Stability metrics (survival_rate, distance, avg_height) may be plain floats
    or mean/std dicts depending on source.
    """
    # Check dict-style first (MJX reference format)
    val = aggregate.get(key)
    if isinstance(val, dict):
        return val.get('mean'), val.get('std')

    # Flat keys (CPU / Unity aggregate from compute_trajectory_metrics)
    mean_key = f"{key}_mean"
    if mean_key in aggregate:
        std_key = f"{key}_std"
        return aggregate.get(mean_key), aggregate.get(std_key)

    # Plain scalar (survival_rate, distance for single-env sources)
    if val is not None:
        return float(val), None

    return None, None


def fmt_metric(mean: float | None, std: float | None, width: int = 12) -> str:
    """Format a metric value for the report table."""
    if mean is None:
        return '---'.center(width)
    if std is not None and std > 0:
        return f"{mean:.4f}+/-{std:.4f}".rjust(width)
    return f"{mean:.4f}".rjust(width)


# ---------------------------------------------------------------------------
# Comparison logic
# ---------------------------------------------------------------------------

def check_within_ref(
    val: float | None,
    ref_mean: float | None,
    ref_std: float | None,
    sigma_mult: float,
    min_pct: float = 0.15,
) -> bool | None:
    """Check if val is within mean +/- sigma_mult*std of reference.

    For scalar ref (no std), uses min_pct tolerance instead.
    Returns None if either value is missing.
    """
    if val is None or ref_mean is None:
        return None

    if ref_std is not None and ref_std > 0:
        lo = ref_mean - sigma_mult * ref_std
        hi = ref_mean + sigma_mult * ref_std
        return lo <= val <= hi

    # No std available: use percentage tolerance
    tolerance = abs(ref_mean) * min_pct if ref_mean != 0 else min_pct
    return abs(val - ref_mean) <= tolerance


def pick_qvel_recommendation(
    cpu_agg: dict | None,
    unity_fd: dict,
    unity_mjd: dict,
) -> str:
    """Decide which qvel method is closer to CPU reference on velocity metrics."""
    if not cpu_agg:
        return "mj_differentiatePos (default, no CPU ref to compare)"

    fd_closer = 0
    mjd_closer = 0
    for key in VELOCITY_METRICS:
        cpu_val, _ = get_metric_val(cpu_agg, key)
        fd_val, _ = get_metric_val(unity_fd, key)
        mjd_val, _ = get_metric_val(unity_mjd, key)
        if cpu_val is None or fd_val is None or mjd_val is None:
            continue
        if abs(fd_val - cpu_val) < abs(mjd_val - cpu_val):
            fd_closer += 1
        else:
            mjd_closer += 1

    total = fd_closer + mjd_closer
    if total == 0:
        return "mj_differentiatePos (default, no vel metrics to compare)"
    if fd_closer > mjd_closer:
        return f"finite_diff (closer on {fd_closer}/{total} vel metrics)"
    return f"mj_differentiatePos (closer on {mjd_closer}/{total} vel metrics)"


# ---------------------------------------------------------------------------
# Report printing
# ---------------------------------------------------------------------------

def print_report(
    experiment_name: str,
    mjx_ref: dict | None,
    cpu_ref: dict | None,
    unity_fd: dict,
    unity_mjd: dict,
    motion_name: str,
    duration: float,
    ctrl_dt: float,
) -> tuple[bool, dict]:
    """Print the side-by-side validation table. Returns (passed, report_dict)."""
    W = 88
    mjx_agg = mjx_ref.get('aggregate', {}) if mjx_ref else {}
    cpu_agg = cpu_ref.get('aggregate', {}) if cpu_ref else {}

    mjx_envs = mjx_ref.get('num_envs', '?') if mjx_ref else '?'
    mjx_surv, _ = get_metric_val(mjx_agg, 'survival_rate')
    cpu_envs = cpu_ref.get('num_envs', '?') if cpu_ref else '?'

    print()
    print('=' * W)
    print(f"  Validation Report -- exp: {experiment_name}")
    print(f"  Motion: {motion_name}  |  Duration: {duration}s  |  ctrl_dt: {ctrl_dt}")
    print('=' * W)

    # Source descriptions
    if mjx_ref:
        surv_str = f", survival={mjx_surv:.1%}" if mjx_surv is not None else ""
        print(f"  MJX GPU      : reference_metrics.json  ({mjx_envs} envs{surv_str})")
    else:
        print("  MJX GPU      : --- (not found)")
    if cpu_ref:
        print(f"  MuJoCo CPU   : eval_cpu_metrics.json   ({cpu_envs} env)")
    else:
        print("  MuJoCo CPU   : --- (not found)")
    if unity_fd:
        print("  Unity        : qpos trajectory          (1 env, qvel: fd + mjd)")
    else:
        print("  Unity        : --- (not found)")

    print('-' * W)

    # Column headers
    hdr = f"  {'Metric':<26s} {'MJX GPU':>16s}  {'MuJoCo CPU':>12s}  {'Unity(fd)':>12s}  {'Unity(mjd)':>12s}"
    print(hdr)
    print('-' * W)

    failures = []
    warnings = []
    report_rows = []

    # Pass/fail compares Unity against CPU (deployment fidelity), not MJX.
    # MJX GPU metrics are informational only — AMP training metrics are on
    # a different scale than CPU/Unity imitation metrics.
    #
    # Two-tier tolerance: passes if EITHER the relative OR absolute gap is
    # small enough, avoiding false positives from near-zero metrics.
    PRIMARY_TOL = 0.20    # 20% relative gap for primary imitation metrics
    STABILITY_TOL = 0.15  # 15% for stability (height, distance)
    SURVIVAL_ABS = 0.10   # absolute survival rate gap (10%)
    ABS_TOL = 0.05        # absolute gap floor — ignore tiny metric differences

    def _cpu_unity_ok(cpu_val, unity_val, rel_tol, abs_tol=ABS_TOL):
        """Check if Unity metric agrees with CPU metric.

        Passes if the absolute gap is below abs_tol (both near zero) OR
        the relative gap is within rel_tol.
        """
        if cpu_val is None or unity_val is None:
            return None
        gap = abs(cpu_val - unity_val)
        if gap <= abs_tol:
            return True
        denom = max(abs(cpu_val), 0.01)
        return gap / denom <= rel_tol

    def print_section(label: str, metrics: list[str], rel_tol: float, is_warn_only: bool = False):
        print(f"  -- {label} {'-' * (W - 6 - len(label))}")
        for key in metrics:
            mjx_m, mjx_s = get_metric_val(mjx_agg, key)
            cpu_m, _ = get_metric_val(cpu_agg, key)
            fd_m, _ = get_metric_val(unity_fd, key)
            mjd_m, _ = get_metric_val(unity_mjd, key)

            row = f"  {key:<26s} {fmt_metric(mjx_m, mjx_s, 16)}  {fmt_metric(cpu_m, None, 12)}  {fmt_metric(fd_m, None, 12)}  {fmt_metric(mjd_m, None, 12)}"

            # Pass/fail: CPU vs Unity agreement
            status = None
            if key == 'survival_rate':
                # Fail if Unity survival drops > SURVIVAL_ABS below CPU
                ref_surv = cpu_m if cpu_m is not None else mjx_m
                if mjd_m is not None and ref_surv is not None and mjd_m < ref_surv - SURVIVAL_ABS:
                    status = 'FAIL'
            else:
                ok = _cpu_unity_ok(cpu_m, mjd_m, rel_tol)
                if ok is False:
                    status = 'WARN' if is_warn_only else 'FAIL'

            if status == 'FAIL':
                row += '  << FAIL'
                failures.append(key)
            elif status == 'WARN':
                row += '  << WARN'
                warnings.append(key)

            print(row)
            report_rows.append({
                'metric': key,
                'mjx_mean': mjx_m, 'mjx_std': mjx_s,
                'cpu_mean': cpu_m,
                'unity_fd_mean': fd_m, 'unity_mjd_mean': mjd_m,
                'status': status,
            })

    print_section('DeepMimic (primary)', PRIMARY_METRICS, rel_tol=PRIMARY_TOL)
    print_section('Stability', STABILITY_METRICS, rel_tol=STABILITY_TOL)
    print_section('Secondary', SECONDARY_METRICS, rel_tol=STABILITY_TOL, is_warn_only=True)

    print('-' * W)

    # qvel recommendation
    recommendation = pick_qvel_recommendation(cpu_agg, unity_fd, unity_mjd)
    print(f"  qvel recommendation: {recommendation}")

    passed = len(failures) == 0
    status_str = 'PASS' if passed else f'FAIL ({len(failures)} metric(s): {", ".join(failures)})'
    if warnings:
        status_str += f'  [warnings: {", ".join(warnings)}]'
    print(f"  Status: {status_str}")
    print('=' * W)

    report_dict = {
        'experiment': experiment_name,
        'motion': motion_name,
        'duration': duration,
        'ctrl_dt': ctrl_dt,
        'passed': passed,
        'failures': failures,
        'warnings': warnings,
        'qvel_recommendation': recommendation,
        'rows': report_rows,
    }

    return passed, report_dict


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Validate Unity motion against MJX and MuJoCo CPU references'
    )
    parser.add_argument('log_dir', type=Path,
                        help='Hydra log directory with trained checkpoint')
    parser.add_argument('--skip-unity-compute', action='store_true',
                        help='Skip Unity qpos metrics computation (use if no MJCF/CSV available)')
    args = parser.parse_args()

    log_dir = args.log_dir.resolve()
    if not log_dir.exists():
        print(f"ERROR: Log directory not found: {log_dir}")
        sys.exit(1)

    experiment_name = log_dir.name
    ckpt_dir = log_dir / 'checkpoints'

    # Load config (Hydra yaml or checkpoint metadata JSON fallback)
    from validation.eval_policy import load_config
    try:
        cfg = load_config(log_dir)
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        sys.exit(1)

    ctrl_dt = cfg['env']['ctrl_dt']
    mjcf_file = cfg.get('motion', {}).get('mjcf_file') or cfg['env'].get('mjcf_file', '')
    ref_data_csv = cfg.get('motion', {}).get('ref_data') or cfg['env'].get('ref_data', '')
    if isinstance(ref_data_csv, list):
        ref_data_csv = ref_data_csv[0]
    mjcf_path = PROJECT_ROOT / mjcf_file
    ref_csv_path = PROJECT_ROOT / ref_data_csv

    motion_name = Path(ref_data_csv).stem if ref_data_csv else 'unknown'

    # Load MJX GPU reference
    mjx_ref = load_json(ckpt_dir / 'reference_metrics.json')
    if mjx_ref:
        duration = mjx_ref.get('duration_seconds', 10.0)
    else:
        duration = 10.0
        print(f"WARNING: reference_metrics.json not found in {ckpt_dir}")

    # Load MuJoCo CPU reference
    cpu_ref = load_json(ckpt_dir / 'eval_cpu_metrics.json')
    if not cpu_ref:
        print(f"WARNING: eval_cpu_metrics.json not found in {ckpt_dir}")

    # Find and compute Unity metrics
    unity_fd: dict = {}
    unity_mjd: dict = {}
    qpos_path = find_unity_qpos(experiment_name)
    if qpos_path and not args.skip_unity_compute:
        if not mjcf_path.exists():
            print(f"WARNING: MJCF not found ({mjcf_path}), skipping Unity compute")
        elif not ref_csv_path.exists():
            print(f"WARNING: Ref CSV not found ({ref_csv_path}), skipping Unity compute")
        else:
            # Use CPU eval's duration to truncate Unity trajectory for fair comparison
            cpu_duration = cpu_ref.get('duration_seconds', duration) if cpu_ref else duration
            print(f"Computing Unity metrics from {qpos_path.name} (max {cpu_duration}s)...")
            unity_fd, unity_mjd = compute_unity_metrics(
                qpos_path, str(mjcf_path), str(ref_csv_path), ctrl_dt,
                max_duration=cpu_duration,
            )
    elif qpos_path:
        print(f"Unity qpos found ({qpos_path.name}) but --skip-unity-compute set")
    else:
        print(f"WARNING: No Unity qpos found for experiment {experiment_name}")

    # Print report
    passed, report_dict = print_report(
        experiment_name=experiment_name,
        mjx_ref=mjx_ref,
        cpu_ref=cpu_ref,
        unity_fd=unity_fd,
        unity_mjd=unity_mjd,
        motion_name=motion_name,
        duration=duration,
        ctrl_dt=ctrl_dt,
    )

    # Save validation report JSON
    report_path = ckpt_dir / 'validation_report.json'
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, 'w') as f:
        json.dump(report_dict, f, indent=2)
    print(f"\nReport saved: {report_path}")

    sys.exit(0 if passed else 1)


if __name__ == '__main__':
    main()
