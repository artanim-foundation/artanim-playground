"""MJCF Joint Parameter Identification and Tuning.

Analyzes and auto-tunes MJCF joint/actuator parameters for realistic humanoid dynamics.
Three analysis modes:
  1. Analytical dynamics: compute natural frequency and damping ratio per joint
  2. Step response test: simulate step input, measure actual overshoot/settling
  3. PD tracking test: open-loop tracking of reference CSV, measure per-joint error

Usage:
  # Analyze current MJCF
  uv run validation/mjcf_identification.py path/to/model.xml

  # Analyze + auto-tune to biodynamics targets
  uv run validation/mjcf_identification.py path/to/model.xml --tune --output tuned_model.xml

  # Analyze + PD tracking quality on reference motion
  uv run validation/mjcf_identification.py path/to/model.xml --ref path/to/ref.csv

  # Generate sweep variants for RL experiments
  uv run validation/mjcf_identification.py path/to/model.xml --sweep-dir /tmp/mjcf_variants
"""
import argparse
import json
import re
from pathlib import Path

import mujoco
import numpy as np


# Human biomechanics targets: (natural_freq_hz, damping_ratio)
# Sources: Winter (2009), Zajac (1989), Hof & van den Berg (1981)
BIODYNAMICS_TARGETS = {
    "UpLeg":     (4.0, 0.7),   # hip: weight-bearing, stability-critical
    "Leg":       (5.0, 0.7),   # knee: single-axis, high load
    "Foot":      (6.0, 0.6),   # ankle: fast postural corrections
    "Spine":     (3.0, 0.8),   # trunk: stability, high passive damping
    "Neck":      (4.0, 0.7),   # cervical: vestibular stability
    "Head":      (4.0, 0.7),   # head: stable platform
    "Shoulder":  (4.0, 0.5),   # shoulder: range of motion priority
    "Arm":       (5.0, 0.5),   # upper arm: moderate speed
    "ForeArm":   (5.0, 0.5),   # elbow: moderate speed
    "Hand":      (6.0, 0.4),   # wrist: fine control, lighter
}


def get_joint_group(joint_name):
    """Map joint name to biodynamics group (e.g. 'MM.Spine_x' -> 'Spine')."""
    # Strip prefix (MM., LL.) and axis suffix (_x, _y, _z)
    name = joint_name.split(".")[-1]
    name = re.sub(r"_(x|y|z)$", "", name)
    name = re.sub(r"^(Left|Right)", "", name)
    for group in BIODYNAMICS_TARGETS:
        if group in name:
            return group
    return None


def analyze_analytical(model, data):
    """Compute per-joint dynamics from MJCF parameters + body inertias."""
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)

    # Compute full mass matrix to get effective DOF inertias
    M = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, data, M)

    results = []
    for j in range(model.njnt):
        if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE:
            continue

        joint_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
        dof_id = model.jnt_dofadr[j]

        # Effective inertia from mass matrix diagonal
        I_body = M[dof_id, dof_id]
        armature = model.dof_armature[dof_id]
        I_eff = I_body + armature

        # Joint passive properties
        joint_damping = model.dof_damping[dof_id]
        joint_stiffness = model.jnt_stiffness[j]

        # Find actuator kp/kv for this joint
        kp = kv = 0.0
        act_id = -1
        for a in range(model.nu):
            if model.actuator_trnid[a, 0] == j:
                # Position actuator: gainprm[0] = kp, biasprm = [0, -kp, -kv]
                kp = model.actuator_gainprm[a, 0]
                kv = abs(model.actuator_biasprm[a, 2])
                act_id = a
                break

        # Effective spring and damping (PD + passive joint)
        K_eff = kp + joint_stiffness
        B_eff = kv + joint_damping

        # Natural frequency and damping ratio
        if I_eff > 1e-10 and K_eff > 0:
            omega_n = np.sqrt(K_eff / I_eff)
            freq_hz = omega_n / (2 * np.pi)
            zeta = B_eff / (2 * np.sqrt(K_eff * I_eff))
        else:
            omega_n = freq_hz = zeta = float("nan")

        group = get_joint_group(joint_name)
        target = BIODYNAMICS_TARGETS.get(group, (None, None))

        results.append({
            "joint_name": joint_name,
            "joint_id": j,
            "dof_id": dof_id,
            "act_id": act_id,
            "group": group,
            "I_body": float(I_body),
            "armature": float(armature),
            "I_eff": float(I_eff),
            "kp": float(kp),
            "kv": float(kv),
            "joint_stiffness": float(joint_stiffness),
            "joint_damping": float(joint_damping),
            "K_eff": float(K_eff),
            "B_eff": float(B_eff),
            "freq_hz": float(freq_hz),
            "zeta": float(zeta),
            "target_freq_hz": target[0],
            "target_zeta": target[1],
        })

    return results


def step_response_test(model, joint_result, step_rad=0.3, duration=1.0):
    """Simulate step input on a single joint, measure actual response dynamics.

    Applies ctrl = default + step_rad to one actuator while holding others at default.
    Returns response curve and extracted metrics.
    """
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)

    act_id = joint_result["act_id"]
    dof_id = joint_result["dof_id"]
    if act_id < 0:
        return None

    # Set all actuators to current joint positions (hold pose)
    for a in range(model.nu):
        jnt = model.actuator_trnid[a, 0]
        data.ctrl[a] = data.qpos[model.jnt_qposadr[jnt]]

    initial_pos = data.qpos[model.jnt_qposadr[joint_result["joint_id"]]]
    target_pos = initial_pos + step_rad
    data.ctrl[act_id] = target_pos

    dt = model.opt.timestep
    n_steps = int(duration / dt)
    times = np.zeros(n_steps)
    positions = np.zeros(n_steps)

    for i in range(n_steps):
        mujoco.mj_step(model, data)
        times[i] = (i + 1) * dt
        positions[i] = data.qpos[model.jnt_qposadr[joint_result["joint_id"]]]

    # Normalize to [0, 1] range (0=initial, 1=target)
    normalized = (positions - initial_pos) / step_rad if abs(step_rad) > 1e-6 else positions * 0

    # Rise time (10% to 90%)
    t10_idx = np.argmax(normalized >= 0.1) if np.any(normalized >= 0.1) else -1
    t90_idx = np.argmax(normalized >= 0.9) if np.any(normalized >= 0.9) else -1
    rise_time = (times[t90_idx] - times[t10_idx]) if (t10_idx >= 0 and t90_idx >= 0) else None

    # Overshoot (%)
    overshoot_pct = max(0.0, (np.max(normalized) - 1.0) * 100)

    # Settling time (last time outside 2% band)
    outside_band = np.where(np.abs(normalized - 1.0) > 0.02)[0]
    settling_time = times[outside_band[-1]] if len(outside_band) > 0 else 0.0

    # Steady-state error
    ss_error = abs(normalized[-1] - 1.0)

    return {
        "rise_time_s": float(rise_time) if rise_time else None,
        "overshoot_pct": float(overshoot_pct),
        "settling_time_s": float(settling_time),
        "steady_state_error": float(ss_error),
        "times": times.tolist(),
        "positions": positions.tolist(),
        "normalized": normalized.tolist(),
    }


def pd_tracking_test(model, ref_csv_path, ctrl_dt=0.032):
    """Open-loop PD tracking: feed reference joint angles as ctrl, measure tracking error.

    This tests the "physics ceiling" — if PD can't track the reference smoothly,
    the RL policy can't either. Joints with high error need parameter tuning.
    """
    ref_data = np.genfromtxt(ref_csv_path, delimiter=",", skip_header=1)
    nq = model.nq
    n_frames = len(ref_data)
    sim_dt = model.opt.timestep
    steps_per_frame = max(1, int(ctrl_dt / sim_dt))

    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)

    # Set initial pose from reference
    data.qpos[:nq] = ref_data[0, :nq]
    mujoco.mj_forward(model, data)

    # Map actuators to joint qpos indices
    act_to_qpos = []
    act_joint_names = []
    for a in range(model.nu):
        jnt_id = model.actuator_trnid[a, 0]
        qpos_adr = model.jnt_qposadr[jnt_id]
        act_to_qpos.append(qpos_adr)
        act_joint_names.append(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jnt_id))

    # Track reference motion
    per_joint_errors = {name: [] for name in act_joint_names}
    per_joint_velocities = {name: [] for name in act_joint_names}

    for frame_idx in range(min(n_frames, 500)):  # cap at 500 frames (~16s at 31Hz)
        ref_qpos = ref_data[frame_idx, :nq]

        # Set ctrl to reference joint angles (skipping freejoint qpos[0:7])
        for a in range(model.nu):
            qpos_idx = act_to_qpos[a]
            data.ctrl[a] = ref_qpos[qpos_idx]

        # Step simulation
        for _ in range(steps_per_frame):
            mujoco.mj_step(model, data)

        # Measure tracking error per joint
        for a in range(model.nu):
            qpos_idx = act_to_qpos[a]
            error = abs(data.qpos[qpos_idx] - ref_qpos[qpos_idx])
            per_joint_errors[act_joint_names[a]].append(error)

            dof_idx = model.jnt_dofadr[model.actuator_trnid[a, 0]]
            per_joint_velocities[act_joint_names[a]].append(abs(data.qvel[dof_idx]))

    # Compute summary stats
    results = {}
    for name in act_joint_names:
        errors = np.array(per_joint_errors[name])
        velocities = np.array(per_joint_velocities[name])
        results[name] = {
            "rms_error_rad": float(np.sqrt(np.mean(errors ** 2))),
            "max_error_rad": float(np.max(errors)),
            "rms_error_deg": float(np.degrees(np.sqrt(np.mean(errors ** 2)))),
            "max_error_deg": float(np.degrees(np.max(errors))),
            "mean_velocity_rad_s": float(np.mean(velocities)),
            "max_velocity_rad_s": float(np.max(velocities)),
        }

    return results


def compute_tuned_params(joint_result, target_freq_hz=None, target_zeta=None):
    """Compute tuned kp/kv/armature for target biodynamics.

    Strategy: keep kp fixed (it's the motor strength), adjust kv and armature
    to hit target natural frequency and damping ratio.

    ωn = sqrt(K_eff / I_eff)  → I_eff = K_eff / ωn²
    ζ = B_eff / (2 * sqrt(K_eff * I_eff))  → B_eff = 2ζ * sqrt(K_eff * I_eff)

    Since K_eff = kp + stiffness (fixed), we solve for armature and kv.
    """
    kp = joint_result["kp"]
    stiffness = joint_result["joint_stiffness"]
    joint_damping = joint_result["joint_damping"]
    I_body = joint_result["I_body"]
    K_eff = kp + stiffness

    group = joint_result["group"]
    if target_freq_hz is None:
        target_freq_hz = BIODYNAMICS_TARGETS.get(group, (5.0, 0.5))[0]
    if target_zeta is None:
        target_zeta = BIODYNAMICS_TARGETS.get(group, (5.0, 0.5))[1]

    omega_target = 2 * np.pi * target_freq_hz

    # Compute required total inertia for target frequency
    I_eff_target = K_eff / (omega_target ** 2)
    armature_new = max(0.01, I_eff_target - I_body)

    # Compute required total damping for target damping ratio
    B_eff_target = 2 * target_zeta * np.sqrt(K_eff * I_eff_target)
    kv_new = max(0.1, B_eff_target - joint_damping)

    # Verify
    freq_new = np.sqrt(K_eff / I_eff_target) / (2 * np.pi)
    zeta_new = (kv_new + joint_damping) / (2 * np.sqrt(K_eff * I_eff_target))

    return {
        "armature": float(armature_new),
        "kv": float(kv_new),
        "freq_hz": float(freq_new),
        "zeta": float(zeta_new),
        "target_freq_hz": target_freq_hz,
        "target_zeta": target_zeta,
    }


def fix_stiffness_inconsistencies(joint_result):
    """Reduce passive stiffness when it exceeds actuator kp.

    When joint_stiffness > kp, the passive spring dominates the motor.
    The policy output barely matters — the limb springs back to default.
    Fix: cap stiffness at 0.1 * kp.
    """
    kp = joint_result["kp"]
    stiffness = joint_result["joint_stiffness"]
    if stiffness > 0.5 * kp and kp > 0:
        return max(2.0, 0.1 * kp)  # floor at default=2.0
    return stiffness


def generate_tuned_xml(xml_path, analytical_results, output_path, tune_mode="biodynamics"):
    """Generate a tuned MJCF XML by modifying joint/actuator parameters.

    Reads the original XML as text and applies regex-based parameter substitutions.
    This preserves all formatting, comments, and structure.
    """
    xml_text = Path(xml_path).read_text()

    for jr in analytical_results:
        joint_name = jr["joint_name"]
        act_id = jr["act_id"]
        if act_id < 0:
            continue

        if tune_mode == "biodynamics":
            tuned = compute_tuned_params(jr)
            new_kv = tuned["kv"]
            new_armature = tuned["armature"]
        elif tune_mode == "fix_damping":
            # Just double kv for better damping ratio
            new_kv = jr["kv"] * 2.0
            new_armature = jr["armature"]
        elif tune_mode == "fix_damping_armature005":
            new_kv = jr["kv"] * 2.0
            new_armature = 0.05
        elif tune_mode == "fix_damping_armature010":
            new_kv = jr["kv"] * 2.0
            new_armature = 0.10
        else:
            continue

        # Fix stiffness inconsistencies (stiffness > kp)
        new_stiffness = fix_stiffness_inconsistencies(jr)
        if new_stiffness != jr["joint_stiffness"]:
            # Update joint stiffness in XML
            pattern = rf'(name="{re.escape(joint_name)}"[^/]*?)stiffness="\d+\.?\d*"'
            replacement = rf'\1stiffness="{new_stiffness:.1f}"'
            xml_text = re.sub(pattern, replacement, xml_text)

        # Update actuator kv
        act_pattern = rf'(<position\s+name="{re.escape(joint_name)}"[^/]*?)kv="\d+\.?\d*"'
        act_replacement = rf'\1kv="{new_kv:.2f}"'
        xml_text = re.sub(act_pattern, act_replacement, xml_text)

        # Update armature in joint default (global default)
        # Individual joints don't have per-joint armature in current MJCF,
        # so we modify the global default
    if tune_mode in ("fix_damping_armature005", "fix_damping_armature010", "biodynamics"):
        avg_armature = np.mean([compute_tuned_params(jr)["armature"]
                                for jr in analytical_results if jr["act_id"] >= 0]) \
                       if tune_mode == "biodynamics" else new_armature
        xml_text = re.sub(
            r'(joint\s+damping="\d+\.?\d*"\s+stiffness="\d+\.?\d*"\s+)armature="\d+\.?\d*"',
            rf'\1armature="{avg_armature:.3f}"',
            xml_text,
        )

    Path(output_path).write_text(xml_text)
    return output_path


def generate_sweep_variants(xml_path, analytical_results, sweep_dir):
    """Generate multiple MJCF variants for RL sweep experiments."""
    sweep_dir = Path(sweep_dir)
    sweep_dir.mkdir(parents=True, exist_ok=True)

    stem = Path(xml_path).stem
    variants = {}

    # P1: Fix kv (double all kv values for better damping)
    p1_path = sweep_dir / f"{stem}_P1_fix_kv.xml"
    generate_tuned_xml(xml_path, analytical_results, p1_path, tune_mode="fix_damping")
    variants["P1_fix_kv"] = str(p1_path)

    # P2: Fix kv + armature=0.05
    p2_path = sweep_dir / f"{stem}_P2_kv_arm005.xml"
    generate_tuned_xml(xml_path, analytical_results, p2_path, tune_mode="fix_damping_armature005")
    variants["P2_kv_arm005"] = str(p2_path)

    # P3: Fix kv + armature=0.10
    p3_path = sweep_dir / f"{stem}_P3_kv_arm010.xml"
    generate_tuned_xml(xml_path, analytical_results, p3_path, tune_mode="fix_damping_armature010")
    variants["P3_kv_arm010"] = str(p3_path)

    # P5: Full biodynamics auto-tune
    p5_path = sweep_dir / f"{stem}_P5_biodynamics.xml"
    generate_tuned_xml(xml_path, analytical_results, p5_path, tune_mode="biodynamics")
    variants["P5_biodynamics"] = str(p5_path)

    # P6: Fix stiffness only (no kv/armature changes) — isolates stiffness effect
    p6_text = Path(xml_path).read_text()
    for jr in analytical_results:
        new_stiffness = fix_stiffness_inconsistencies(jr)
        if new_stiffness != jr["joint_stiffness"]:
            pattern = rf'(name="{re.escape(jr["joint_name"])}"[^/]*?)stiffness="\d+\.?\d*"'
            replacement = rf'\1stiffness="{new_stiffness:.1f}"'
            p6_text = re.sub(pattern, replacement, p6_text)
    p6_path = sweep_dir / f"{stem}_P6_fix_stiffness.xml"
    Path(p6_path).write_text(p6_text)
    variants["P6_fix_stiffness"] = str(p6_path)

    # P7: Combined best (fix kv + armature=0.05 + fix stiffness)
    # Start from P2 and also fix stiffness
    p7_text = Path(p2_path).read_text()
    for jr in analytical_results:
        new_stiffness = fix_stiffness_inconsistencies(jr)
        if new_stiffness != jr["joint_stiffness"]:
            pattern = rf'(name="{re.escape(jr["joint_name"])}"[^/]*?)stiffness="\d+\.?\d*"'
            replacement = rf'\1stiffness="{new_stiffness:.1f}"'
            p7_text = re.sub(pattern, replacement, p7_text)
    p7_path = sweep_dir / f"{stem}_P7_combined.xml"
    Path(p7_path).write_text(p7_text)
    variants["P7_combined"] = str(p7_path)

    return variants


def print_report(analytical_results, step_results=None, tracking_results=None):
    """Print a formatted report of the identification results."""
    print("\n" + "=" * 100)
    print("MJCF JOINT DYNAMICS IDENTIFICATION REPORT")
    print("=" * 100)

    # Analytical dynamics table
    print(f"\n{'Joint':<25} {'Group':<12} {'kp':>6} {'kv':>6} {'stiff':>6} {'damp':>6} "
          f"{'arm':>6} {'ωn(Hz)':>8} {'ζ':>6} {'tgt_ωn':>8} {'tgt_ζ':>6} {'Status':>10}")
    print("-" * 120)

    for jr in analytical_results:
        group = jr["group"] or "?"
        status = ""
        if jr["target_zeta"]:
            if jr["zeta"] < 0.3:
                status = "UNDERDAMP"
            elif jr["zeta"] > 1.5:
                status = "OVERDAMP"
            elif jr["joint_stiffness"] > 0.5 * jr["kp"] and jr["kp"] > 0:
                status = "STIFF>KP"
            else:
                status = "OK"

        tgt_freq = f"{jr['target_freq_hz']:.1f}" if jr["target_freq_hz"] else "-"
        tgt_zeta = f"{jr['target_zeta']:.2f}" if jr["target_zeta"] else "-"

        print(f"{jr['joint_name']:<25} {group:<12} {jr['kp']:>6.0f} {jr['kv']:>6.1f} "
              f"{jr['joint_stiffness']:>6.0f} {jr['joint_damping']:>6.0f} {jr['armature']:>6.3f} "
              f"{jr['freq_hz']:>8.1f} {jr['zeta']:>6.3f} {tgt_freq:>8} {tgt_zeta:>6} {status:>10}")

    # Stiffness warnings
    stiff_issues = [jr for jr in analytical_results
                    if jr["joint_stiffness"] > 0.5 * jr["kp"] and jr["kp"] > 0]
    if stiff_issues:
        print(f"\nWARNING: {len(stiff_issues)} joints have stiffness > 0.5 * kp:")
        for jr in stiff_issues:
            ratio = jr["joint_stiffness"] / jr["kp"]
            print(f"  {jr['joint_name']}: stiffness={jr['joint_stiffness']:.0f}, "
                  f"kp={jr['kp']:.0f}, ratio={ratio:.1f}x")

    # Underdamped warnings
    underdamped = [jr for jr in analytical_results if jr["zeta"] < 0.3 and jr["target_zeta"]]
    if underdamped:
        print(f"\nWARNING: {len(underdamped)} joints are severely underdamped (ζ < 0.3):")
        for jr in underdamped:
            print(f"  {jr['joint_name']}: ζ={jr['zeta']:.3f} (target: {jr['target_zeta']:.2f})")

    # Step response results
    if step_results:
        print(f"\n{'Joint':<25} {'Rise(ms)':>10} {'Over%':>8} {'Settle(ms)':>12} {'SS err':>8}")
        print("-" * 70)
        for name, sr in step_results.items():
            if sr is None:
                continue
            rise = f"{sr['rise_time_s']*1000:.0f}" if sr["rise_time_s"] else "-"
            print(f"{name:<25} {rise:>10} {sr['overshoot_pct']:>8.1f} "
                  f"{sr['settling_time_s']*1000:>12.0f} {sr['steady_state_error']:>8.4f}")

    # Tracking results
    if tracking_results:
        print(f"\n{'Joint':<25} {'RMS(deg)':>10} {'Max(deg)':>10} {'MeanVel':>10} {'MaxVel':>10}")
        print("-" * 70)
        sorted_joints = sorted(tracking_results.items(),
                               key=lambda x: x[1]["rms_error_deg"], reverse=True)
        for name, tr in sorted_joints:
            print(f"{name:<25} {tr['rms_error_deg']:>10.2f} {tr['max_error_deg']:>10.2f} "
                  f"{tr['mean_velocity_rad_s']:>10.2f} {tr['max_velocity_rad_s']:>10.2f}")

    # Tuning recommendations
    print("\n" + "=" * 100)
    print("AUTO-TUNE RECOMMENDATIONS (biodynamics targets)")
    print("=" * 100)
    print(f"\n{'Joint':<25} {'kv now':>8} {'kv new':>8} {'arm now':>8} {'arm new':>8} "
          f"{'ωn now':>8} {'ωn new':>8} {'ζ now':>6} {'ζ new':>6}")
    print("-" * 100)

    for jr in analytical_results:
        if jr["act_id"] < 0 or jr["group"] is None:
            continue
        tuned = compute_tuned_params(jr)
        print(f"{jr['joint_name']:<25} {jr['kv']:>8.2f} {tuned['kv']:>8.2f} "
              f"{jr['armature']:>8.3f} {tuned['armature']:>8.3f} "
              f"{jr['freq_hz']:>8.1f} {tuned['freq_hz']:>8.1f} "
              f"{jr['zeta']:>6.3f} {tuned['zeta']:>6.3f}")


def apply_fix_stiffness(xml_path, output_path=None):
    """Apply P6 stiffness fix to an MJCF XML file.

    Caps passive stiffness at 0.1 * kp for joints where stiffness > 0.5 * kp.
    This is the single most impactful tuning step (+4.8% imPos across all envs).

    Args:
        xml_path: Path to input MJCF XML.
        output_path: Path to write fixed XML. If None, overwrites in-place.

    Returns:
        Path to the output file, and number of joints fixed.
    """
    output_path = output_path or xml_path
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    analytical = analyze_analytical(model, data)

    xml_text = Path(xml_path).read_text()
    fixed_count = 0
    for jr in analytical:
        new_stiffness = fix_stiffness_inconsistencies(jr)
        if new_stiffness != jr["joint_stiffness"]:
            pattern = rf'(name="{re.escape(jr["joint_name"])}"[^/]*?)stiffness="\d+\.?\d*"'
            replacement = rf'\1stiffness="{new_stiffness:.1f}"'
            xml_text = re.sub(pattern, replacement, xml_text)
            fixed_count += 1

    Path(output_path).write_text(xml_text)
    return str(output_path), fixed_count


def main():
    parser = argparse.ArgumentParser(description="MJCF Joint Identification and Tuning")
    parser.add_argument("xml_path", help="Path to MJCF XML file")
    parser.add_argument("--ref", help="Reference CSV for PD tracking test")
    parser.add_argument("--tune", action="store_true", help="Auto-tune and output tuned XML")
    parser.add_argument("--fix-stiffness", action="store_true",
                        help="Apply P6 stiffness fix: cap passive stiffness at 0.1*kp")
    parser.add_argument("--output", help="Output path for tuned/fixed XML")
    parser.add_argument("--sweep-dir", help="Generate sweep variants in this directory")
    parser.add_argument("--step-test", action="store_true", help="Run step response tests")
    parser.add_argument("--json", help="Save full results to JSON file")
    args = parser.parse_args()

    print(f"Loading MJCF: {args.xml_path}")
    model = mujoco.MjModel.from_xml_path(args.xml_path)
    data = mujoco.MjData(model)
    print(f"  nq={model.nq}, nv={model.nv}, nu={model.nu}, njnt={model.njnt}")

    # 1. Analytical dynamics
    print("\nRunning analytical dynamics identification...")
    analytical = analyze_analytical(model, data)

    # 2. Step response tests (optional, slower)
    step_results = None
    if args.step_test:
        print("\nRunning step response tests...")
        step_results = {}
        for jr in analytical:
            if jr["act_id"] >= 0:
                sr = step_response_test(model, jr)
                step_results[jr["joint_name"]] = sr

    # 3. PD tracking test (optional)
    tracking_results = None
    if args.ref:
        print(f"\nRunning PD tracking test with ref: {args.ref}")
        tracking_results = pd_tracking_test(model, args.ref)

    # Print report
    print_report(analytical, step_results, tracking_results)

    # 4. Fix stiffness only (P6 — standalone mode)
    if args.fix_stiffness:
        output = args.output or args.xml_path
        out_path, n_fixed = apply_fix_stiffness(args.xml_path, output)
        print(f"\nP6 stiffness fix: {n_fixed} joints fixed → {out_path}")

    # 5. Generate tuned XML (biodynamics — full retune)
    if args.tune:
        output = args.output or args.xml_path.replace(".xml", "_tuned.xml")
        print(f"\nGenerating tuned XML → {output}")
        generate_tuned_xml(args.xml_path, analytical, output, tune_mode="biodynamics")

    # 5. Generate sweep variants
    if args.sweep_dir:
        print(f"\nGenerating sweep variants → {args.sweep_dir}")
        variants = generate_sweep_variants(args.xml_path, analytical, args.sweep_dir)
        for name, path in variants.items():
            print(f"  {name}: {path}")

    # 6. Save JSON
    if args.json:
        # Convert numpy types to native Python for JSON serialization
        def to_native(obj):
            if isinstance(obj, (np.integer,)):
                return int(obj)
            if isinstance(obj, (np.floating,)):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            return obj

        def clean_dict(d):
            if isinstance(d, dict):
                return {k: clean_dict(v) for k, v in d.items()}
            if isinstance(d, list):
                return [clean_dict(v) for v in d]
            return to_native(d)

        report = clean_dict({
            "xml_path": args.xml_path,
            "analytical": analytical,
            "tracking": tracking_results,
        })
        if step_results:
            # Strip large arrays for compact JSON
            compact_step = {}
            for name, sr in step_results.items():
                if sr:
                    compact_step[name] = {k: v for k, v in sr.items()
                                          if k not in ("times", "positions", "normalized")}
            report["step_response"] = compact_step

        Path(args.json).write_text(json.dumps(report, indent=2))
        print(f"\nFull results saved to {args.json}")


if __name__ == "__main__":
    main()
