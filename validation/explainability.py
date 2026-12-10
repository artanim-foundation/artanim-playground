"""Motion Imitation Explainability — per-joint errors, gait phase, skating, failure taxonomy.

Analyzes eval_cpu_metrics.json + diagnostic CSV data to understand WHERE, WHEN, and WHY
imitation quality varies across methods.

Usage:
    # Single experiment
    uv run validation/explainability.py logs/{experiment}

    # Compare methods (up to 4)
    uv run validation/explainability.py logs/{exp1} logs/{exp2} logs/{exp3} --labels "DM,v2,PF"

    # Save plots
    uv run validation/explainability.py logs/{experiment} --save-plots /tmp/explain/

    # Save JSON companion data
    uv run validation/explainability.py logs/{experiment} --json
"""

import argparse
import json
from pathlib import Path

import numpy as np

# Body topology for MM skeleton (from MJCF)
MM_JOINT_NAMES = [
    "Hips", "Spine", "Spine1", "Spine2", "Neck", "Head",
    "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand",
    "RightShoulder", "RightArm", "RightForeArm", "RightHand",
    "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase",
    "RightUpLeg", "RightLeg", "RightFoot", "RightToeBase",
]
# Body groups for stratified analysis
UPPER_BODY = list(range(0, 14))  # Hips through RightHand
LOWER_BODY = list(range(14, 22))  # LeftUpLeg through RightToeBase
FEET = [16, 17, 20, 21]  # LeftFoot, LeftToeBase, RightFoot, RightToeBase
ARMS = [6, 7, 8, 9, 10, 11, 12, 13]
LEGS = [14, 15, 16, 17, 18, 19, 20, 21]
SPINE = [0, 1, 2, 3, 4, 5]

# LL skeleton joint names (subset)
LL_JOINT_NAMES = [
    "Hips", "Spine", "Spine1", "Spine2", "Neck", "Head",
    "LeftShoulder", "LeftArm", "LeftForeArm",
    "RightShoulder", "RightArm", "RightForeArm",
    "LeftUpLeg", "LeftLeg", "LeftFoot",
    "RightUpLeg", "RightLeg", "RightFoot",
]

# Failure taxonomy thresholds (adapted from artIK)
FAILURE_GOOD = 0.03  # < 3cm per-joint error
FAILURE_MILD = 0.06  # < 6cm
FAILURE_MODERATE = 0.15  # < 15cm
# > 15cm = large failure


def load_eval_metrics(log_dir):
    """Load eval_cpu_metrics.json from experiment directory."""
    eval_path = Path(log_dir) / "checkpoints" / "eval_cpu_metrics.json"
    if not eval_path.exists():
        print(f"ERROR: No eval_cpu_metrics.json in {log_dir}")
        return None
    with open(eval_path) as f:
        return json.load(f)


def load_diagnostic_data(log_dir):
    """Load diagnostic per-step data if available (from --diagnostic eval)."""
    diag_dir = Path(log_dir) / "checkpoints"
    # Look for diagnostic CSV or NPZ
    for pattern in ["*_diagnostic.npz", "*_diagnostic.json"]:
        matches = list(diag_dir.glob(pattern))
        if matches:
            f = matches[0]
            if f.suffix == ".npz":
                return dict(np.load(f, allow_pickle=True))
            else:
                with open(f) as fh:
                    return json.load(fh)
    return None


def extract_foot_phase(foot_z, fps=31.25):
    """Extract gait phase from foot height trajectory (from artIK).

    Uses FFT to find dominant frequency and zero crossings for phase estimation.
    Returns: phase (0-2pi), freq (Hz), amplitude (m), is_stance (bool) per frame.
    """
    T = len(foot_z)
    if T < 10:
        return np.zeros(T), 0.0, 0.0, np.ones(T, dtype=bool)

    foot_detrended = foot_z - np.mean(foot_z)

    fft = np.fft.rfft(foot_detrended)
    power = np.abs(fft[1:]) ** 2
    freqs = np.fft.rfftfreq(T, d=1.0 / fps)[1:]

    if len(power) == 0 or np.sum(power) < 1e-12:
        return np.zeros(T), 0.0, 0.0, np.ones(T, dtype=bool)

    dom_freq = np.sum(freqs * power) / np.sum(power)
    amplitude = 2 * np.sqrt(np.sum(power)) / T

    phase = np.zeros(T)
    if dom_freq > 0.1:
        crossings = np.where(np.diff(np.sign(foot_detrended)))[0]
        if len(crossings) >= 2:
            period = np.mean(np.diff(crossings)) * 2 / fps
            dom_freq = 1.0 / period if period > 0 else dom_freq
        t = np.arange(T) / fps
        phase = (2 * np.pi * dom_freq * t) % (2 * np.pi)

    foot_vel = np.zeros(T)
    foot_vel[1:] = np.abs(np.diff(foot_z)) * fps
    min_z = np.percentile(foot_z, 20)
    is_stance = (foot_z < min_z + 0.03) & (foot_vel < 0.5)

    return phase, dom_freq, amplitude, is_stance


def compute_per_joint_errors(metrics):
    """Extract per-joint error decomposition from aggregate metrics."""
    agg = metrics.get("aggregate", metrics)

    # MPJPE if available
    result = {}
    for key in ["mpjpe_mm", "mpjpe_std_mm", "mpjpe_upper_mm", "mpjpe_lower_mm", "mpjpe_ratio"]:
        if key in agg:
            result[key] = agg[key]

    # imitation reward components
    for key in ["imitation_pos_mean", "imitation_vel_mean", "imitation_com_mean",
                "imitation_com_vel_mean", "imitation_endeffector_mean"]:
        if key in agg:
            result[key] = agg[key]

    return result


def compute_failure_taxonomy(metrics):
    """Classify frames by failure severity (adapted from artIK)."""
    agg = metrics.get("aggregate", metrics)
    taxonomy = {}
    for key in ["failure_good_pct", "failure_mild_pct", "failure_moderate_pct", "failure_large_pct"]:
        if key in agg:
            taxonomy[key] = agg[key]
    return taxonomy


def compute_skating_metrics(metrics):
    """Extract skating analysis from eval metrics."""
    agg = metrics.get("aggregate", metrics)
    result = {}
    for key in ["skating_ratio", "skating_speed_mm_s",
                "left_foot_skating_ratio", "right_foot_skating_ratio",
                "left_foot_contact_ratio", "right_foot_contact_ratio",
                "stance_ratio_left", "stance_ratio_right"]:
        if key in agg:
            result[key] = agg[key]
    return result


def compute_gait_metrics(metrics):
    """Extract gait phase metrics from eval."""
    agg = metrics.get("aggregate", metrics)
    result = {}
    for key in ["gait_frequency_hz", "phase_consistency"]:
        if key in agg:
            result[key] = agg[key]
    return result


def compute_motion_quality(metrics):
    """Extract SOTA motion quality metrics."""
    agg = metrics.get("aggregate", metrics)
    result = {}
    for key in ["e_vel_mm_per_frame", "e_acc_mm_per_frame2", "jitter", "npss",
                "orientation_mean", "pose_mean", "dof_pos_limits_mean",
                "ang_vel_xy_mean", "lin_vel_z_mean"]:
        if key in agg:
            result[key] = agg[key]
    return result


def compute_tracking_metrics(metrics):
    """Extract joystick tracking metrics from joystick_aggregate."""
    # Tracking data lives in joystick_aggregate (from command schedule eval)
    ja = metrics.get("joystick_aggregate", {})
    agg = metrics.get("aggregate", metrics)
    result = {}

    # Map joystick_aggregate keys to standard names
    key_map = {
        "mean_tracking_lin_vel": "tracking_lin_vel",
        "mean_tracking_ang_vel": "tracking_ang_vel",
        "command_tracking_score": "tracking_score",
        "mean_speed_error": "speed_error",
    }
    for src, dst in key_map.items():
        if src in ja:
            result[dst] = ja[src]

    # Speed ratio from aggregate or joystick_decomposition
    if "tracking_speed_ratio" in agg:
        result["speed_ratio"] = agg["tracking_speed_ratio"]
    jd = metrics.get("joystick_decomposition", {})
    if "tracking_speed_ratio" in jd:
        vals = jd["tracking_speed_ratio"]
        if isinstance(vals, list) and vals:
            result["speed_ratio"] = sum(vals) / len(vals)

    # Per-segment data
    if "joystick_segments" in metrics:
        result["segments"] = metrics["joystick_segments"]

    return result


def format_value(v, fmt=".3f"):
    """Format a numeric value for display."""
    if isinstance(v, float):
        return f"{v:{fmt}}"
    return str(v)


def print_comparison_table(experiments, labels, section_name, metric_keys, fmt=".3f",
                          higher_better=None):
    """Print a comparison table across experiments.

    higher_better: dict mapping metric_key -> bool. If provided, marks best values.
    """
    if higher_better is None:
        higher_better = {}

    print(f"\n{'=' * 80}")
    print(f"  {section_name}")
    print(f"{'=' * 80}")

    header = f"{'Metric':<35}"
    for label in labels:
        header += f"  {label:>12}"
    if len(labels) > 1:
        header += f"  {'Best':>8}"
    print(header)
    print("-" * len(header))

    for key, display_name in metric_keys:
        row = f"  {display_name:<33}"
        values = []
        for exp in experiments:
            v = exp.get(key)
            if v is not None:
                values.append(v)
                row += f"  {format_value(v, fmt):>12}"
            else:
                values.append(None)
                row += f"  {'N/A':>12}"

        if len(labels) > 1 and any(v is not None for v in values):
            valid = [(i, v) for i, v in enumerate(values) if v is not None]
            if key in higher_better:
                if higher_better[key]:
                    best_i = max(valid, key=lambda x: x[1])[0]
                else:
                    best_i = min(valid, key=lambda x: x[1])[0]
                row += f"  {labels[best_i]:>8}"
            else:
                row += f"  {'':>8}"
        print(row)


def run_explainability(log_dirs, labels=None, save_plots=None, save_json=False):
    """Run full explainability analysis on one or more experiments."""
    if labels is None:
        labels = [Path(d).name.split("-")[-1] for d in log_dirs]

    # Load all metrics
    all_metrics = []
    for d in log_dirs:
        m = load_eval_metrics(d)
        if m is None:
            print(f"  Skipping {d} — no eval data")
            continue
        all_metrics.append(m)

    if not all_metrics:
        print("No experiments to analyze.")
        return

    # Adjust labels if some experiments were skipped
    if len(labels) > len(all_metrics):
        labels = labels[:len(all_metrics)]

    print("\n" + "=" * 80)
    print(f"  MOTION IMITATION EXPLAINABILITY — {len(all_metrics)} experiment(s)")
    print("=" * 80)

    for i, (m, label) in enumerate(zip(all_metrics, labels)):
        agg = m.get("aggregate", m)
        ref = m.get("ref_motion_csv", "unknown")
        motion = Path(ref).stem if ref != "unknown" else "unknown"
        is_joy = m.get("is_joystick", False)
        print(f"  [{i}] {label}: {motion} ({'joystick' if is_joy else 'imitation'})")

    # ── 1. Imitation Quality Decomposition ──
    per_joint = [compute_per_joint_errors(m) for m in all_metrics]
    print_comparison_table(
        per_joint, labels,
        "IMITATION QUALITY DECOMPOSITION",
        [
            ("imitation_pos_mean", "Joint angles (imPos) ↑"),
            ("imitation_vel_mean", "Joint velocities (imVel) ↑"),
            ("imitation_com_mean", "Center of mass (imCOM) ↑"),
            ("imitation_com_vel_mean", "COM velocity (imCOMvel) ↑"),
            ("imitation_endeffector_mean", "End-effectors (imEE) ↑"),
            ("mpjpe_mm", "MPJPE (mm) ↓"),
            ("mpjpe_upper_mm", "  Upper body MPJPE ↓"),
            ("mpjpe_lower_mm", "  Lower body MPJPE ↓"),
            ("mpjpe_ratio", "  Upper/Lower ratio"),
        ],
        higher_better={
            "imitation_pos_mean": True, "imitation_vel_mean": True,
            "imitation_com_mean": True, "imitation_com_vel_mean": True,
            "imitation_endeffector_mean": True,
            "mpjpe_mm": False, "mpjpe_upper_mm": False, "mpjpe_lower_mm": False,
        }
    )

    # ── 2. Motion Quality (SOTA metrics) ──
    quality = [compute_motion_quality(m) for m in all_metrics]
    print_comparison_table(
        quality, labels,
        "MOTION QUALITY (SOTA METRICS)",
        [
            ("e_vel_mm_per_frame", "E_vel mm/frame ↓"),
            ("e_acc_mm_per_frame2", "E_acc mm/frame² ↓"),
            ("jitter", "Jitter ↓"),
            ("npss", "NPSS (spectral) ↓"),
            ("orientation_mean", "Orientation ↑"),
            ("pose_mean", "Pose error (rad) ↓"),
            ("dof_pos_limits_mean", "Joint limit viol. ↓"),
            ("ang_vel_xy_mean", "Angular vel XY ↓"),
            ("lin_vel_z_mean", "Linear vel Z ↓"),
        ],
        fmt=".3f",
        higher_better={
            "e_vel_mm_per_frame": False, "e_acc_mm_per_frame2": False,
            "jitter": False, "npss": False,
            "orientation_mean": True, "pose_mean": False,
            "dof_pos_limits_mean": False,
            "ang_vel_xy_mean": False, "lin_vel_z_mean": False,
        }
    )

    # ── 3. Failure Taxonomy ──
    taxonomy = [compute_failure_taxonomy(m) for m in all_metrics]
    print_comparison_table(
        taxonomy, labels,
        "FAILURE TAXONOMY (per-frame error severity)",
        [
            ("failure_good_pct", "Good (<3cm) ↑"),
            ("failure_mild_pct", "Mild (3-6cm)"),
            ("failure_moderate_pct", "Moderate (6-15cm) ↓"),
            ("failure_large_pct", "Large (>15cm) ↓"),
        ],
        fmt=".1%",
        higher_better={
            "failure_good_pct": True, "failure_mild_pct": False,
            "failure_moderate_pct": False, "failure_large_pct": False,
        }
    )

    # ── 4. Skating Analysis ──
    skating = [compute_skating_metrics(m) for m in all_metrics]
    print_comparison_table(
        skating, labels,
        "SKATING ANALYSIS (foot contact quality)",
        [
            ("skating_ratio", "Total skating ratio ↓"),
            ("skating_speed_mm_s", "Skating speed (mm/s) ↓"),
            ("left_foot_skating_ratio", "  Left foot skating ↓"),
            ("right_foot_skating_ratio", "  Right foot skating ↓"),
            ("left_foot_contact_ratio", "Left foot contact %"),
            ("right_foot_contact_ratio", "Right foot contact %"),
            ("stance_ratio_left", "Stance ratio (left)"),
            ("stance_ratio_right", "Stance ratio (right)"),
        ],
        higher_better={
            "skating_ratio": False, "skating_speed_mm_s": False,
            "left_foot_skating_ratio": False, "right_foot_skating_ratio": False,
        }
    )

    # ── 5. Gait Phase Metrics ──
    gait = [compute_gait_metrics(m) for m in all_metrics]
    print_comparison_table(
        gait, labels,
        "GAIT PHASE",
        [
            ("gait_frequency_hz", "Gait frequency (Hz)"),
            ("phase_consistency", "Phase consistency"),
        ],
    )

    # ── 6. Joystick Tracking (if applicable) ──
    any_joystick = any(m.get("is_joystick", False) for m in all_metrics)
    if any_joystick:
        tracking = [compute_tracking_metrics(m) for m in all_metrics]
        print_comparison_table(
            tracking, labels,
            "JOYSTICK TRACKING",
            [
                ("tracking_lin_vel", "Linear vel tracking ↑"),
                ("tracking_ang_vel", "Angular vel tracking ↑"),
                ("tracking_score", "Tracking score ↑"),
                ("speed_ratio", "Speed ratio (actual/cmd) ↑"),
                ("speed_error", "Speed error (m/s) ↓"),
            ],
            higher_better={
                "tracking_lin_vel": True, "tracking_ang_vel": True,
                "tracking_score": True, "speed_ratio": True,
                "speed_error": False,
            }
        )

    # ── 7. Summary & Insights ──
    print(f"\n{'=' * 80}")
    print("  INSIGHTS")
    print(f"{'=' * 80}")

    for i, (m, label) in enumerate(zip(all_metrics, labels)):
        agg = m.get("aggregate", m)
        print(f"\n  [{label}]")

        skating = agg.get("skating_ratio", 0)
        jitter = agg.get("jitter", 0)

        # Failure distribution insight
        good = agg.get("failure_good_pct", 0)
        large = agg.get("failure_large_pct", 0)

        if good > 0 and large > 0:
            good_large_ratio = good / max(large, 0.001)
            if good_large_ratio > 1.0:
                print(f"    Good/Large ratio: {good_large_ratio:.1f}x — mostly good frames")
            else:
                print(f"    Good/Large ratio: {good_large_ratio:.1f}x — dominated by large errors")

        # Upper vs lower body
        upper = agg.get("mpjpe_upper_mm", 0)
        lower = agg.get("mpjpe_lower_mm", 0)
        if upper > 0 and lower > 0:
            ratio = upper / lower
            if ratio > 1.5:
                print(f"    Upper/Lower MPJPE ratio: {ratio:.2f} — upper body is the bottleneck")
            elif ratio < 0.7:
                print(f"    Upper/Lower MPJPE ratio: {ratio:.2f} — lower body is the bottleneck")
            else:
                print(f"    Upper/Lower MPJPE ratio: {ratio:.2f} — balanced error distribution")

        # Skating quality
        if skating < 0.02:
            print(f"    Skating: {skating:.3f} — excellent foot contact")
        elif skating < 0.04:
            print(f"    Skating: {skating:.3f} — good foot contact")
        else:
            print(f"    Skating: {skating:.3f} — significant skating")

        # Jitter assessment
        if jitter < 100:
            print(f"    Jitter: {jitter:.1f} — smooth motion")
        elif jitter < 150:
            print(f"    Jitter: {jitter:.1f} — moderate smoothness")
        else:
            print(f"    Jitter: {jitter:.1f} — noisy motion")

        # Joystick tracking insight
        if m.get("is_joystick"):
            speed = agg.get("tracking_speed_ratio", 0)
            if speed < 0.5:
                print(f"    Speed ratio: {speed:.3f} — walks much slower than commanded")
            elif speed < 0.8:
                print(f"    Speed ratio: {speed:.3f} — moderate speed compliance")
            else:
                print(f"    Speed ratio: {speed:.3f} — good speed compliance")

    # Save JSON companion data
    if save_json:
        output_data = {"experiments": []}
        for m, label, d in zip(all_metrics, labels, log_dirs):
            exp_data = {
                "label": label,
                "log_dir": str(d),
                "imitation": compute_per_joint_errors(m),
                "quality": compute_motion_quality(m),
                "taxonomy": compute_failure_taxonomy(m),
                "skating": compute_skating_metrics(m),
                "gait": compute_gait_metrics(m),
            }
            if m.get("is_joystick"):
                exp_data["tracking"] = compute_tracking_metrics(m)
            output_data["experiments"].append(exp_data)

        json_path = save_plots or Path(log_dirs[0]) / "checkpoints"
        json_path = Path(json_path)
        json_path.mkdir(parents=True, exist_ok=True)
        out_file = json_path / "explainability.json"
        with open(out_file, "w") as f:
            json.dump(output_data, f, indent=2)
        print(f"\n  JSON saved: {out_file}")

    print()


def main():
    parser = argparse.ArgumentParser(description="Motion Imitation Explainability Analysis")
    parser.add_argument("log_dirs", nargs="+", help="Experiment log directories")
    parser.add_argument("--labels", type=str, default=None,
                       help="Comma-separated labels for each experiment")
    parser.add_argument("--save-plots", type=str, default=None,
                       help="Directory to save plots")
    parser.add_argument("--json", action="store_true",
                       help="Save JSON companion data alongside analysis")
    args = parser.parse_args()

    labels = args.labels.split(",") if args.labels else None
    run_explainability(args.log_dirs, labels, args.save_plots, args.json)


if __name__ == "__main__":
    main()
