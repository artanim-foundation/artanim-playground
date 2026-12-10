"""Shared module for computing DeepMimic reward metrics from qpos trajectories.

Pure-Python library (not a script) using MuJoCo C API (mj_forward) — no JAX dependency.

Key exports:
  - MotionMetricsComputer: computes all 5 primary + 8 secondary DeepMimic rewards from qpos pairs
  - find_end_effector_bodies(): auto-detects 6 end-effector body names from any MJCF skeleton
  - compute_ref_nb_keyframes(): subsampled keyframe count from reference CSV + ctrl_dt
  - qpos_to_joint_angles(): ball-joint quaternions → Euler XYZ conversion
  - qpos_to_euler_angles(): full qpos → joint-angle array matching training convention

SOTA-comparable metrics (added 2026-04-16):
  - MPJPE (mm): root-relative mean per-joint position error — universal cross-paper metric
  - E_vel (mm/frame): joint velocity error — PHC/HOVER standard
  - E_acc (mm/frame²): joint acceleration error — smoothness metric
  - Upper/lower body MPJPE split with ratio
  - Gait phase analysis: frequency, stance ratio, phase consistency (Hilbert transform)
  - Foot skating detection: skating ratio and speed during ground contact
  - Failure taxonomy: frame classification by MPJPE severity

Imported by:
  - eval_policy.py (CPU assessment)
  - validate_unity_metrics.py (three-way validation report)
  - run_validation_pipeline.py (keyframe computation for metadata sidecar)
  - compare_ref.py (fidelity metrics)

Reward formulas mirror:
  - imitation.py lines 1146-1265  (primary imitation rewards)
  - imitation.py lines 989-1032   (secondary regularization costs)
  - imitation.py lines 402-412    (end-effector body detection)
  - base.py lines 75-94           (qpos_to_euler)
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation


# ---------------------------------------------------------------------------
# Quaternion / joint-angle helpers
# ---------------------------------------------------------------------------

def quat_to_euler_xyz(q_wxyz: np.ndarray) -> np.ndarray:
    """Convert quaternion [w,x,y,z] to Euler XYZ angles (radians).

    scipy expects [x,y,z,w] so we reorder before converting.
    """
    q_xyzw = np.array([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]])
    return Rotation.from_quat(q_xyzw).as_euler("xyz")


# MuJoCo joint type constants: FREE=0, BALL=1, SLIDE=2, HINGE=3
_QPOS_WIDTH = {0: 7, 1: 4, 2: 1, 3: 1}
_DOF_WIDTH = {0: 6, 1: 3, 2: 1, 3: 1}


def qpos_to_joint_angles(model: mujoco.MjModel, qpos: np.ndarray) -> np.ndarray:
    """Convert qpos to joint angles, ball-joint quaternions become Euler XYZ.

    Mirrors base.py:qpos_to_euler but in pure numpy.
    Ball joints (4D quaternion in qpos) are converted to 3D Euler angles.
    Free/hinge/slide joints pass through unchanged.
    """
    parts: list[np.ndarray] = []
    qi = 0
    for j in range(model.njnt):
        jtype = int(model.jnt_type[j])
        w = _QPOS_WIDTH[jtype]
        q = qpos[qi:qi + w]
        if jtype == 1:  # BALL
            parts.append(quat_to_euler_xyz(q))
        else:
            parts.append(q)
        qi += w
    return np.concatenate(parts)


# ---------------------------------------------------------------------------
# End-effector detection
# ---------------------------------------------------------------------------

_EE_KEYWORDS = ["root", "hips", "foot", "hand", "head"]
_EE_EXCLUDE = ["target", "thumb", "index", "middle", "ring", "pinky"]


def find_end_effector_bodies(model: mujoco.MjModel) -> tuple[list[str], np.ndarray]:
    """Find end-effector body names and indices, mirroring imitation.py:402-412."""
    names: list[str] = []
    for i in range(model.nbody):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
        if name is None:
            continue
        low = name.lower()
        if any(kw in low for kw in _EE_KEYWORDS):
            if not any(ex in low for ex in _EE_EXCLUDE):
                names.append(name)
    indices = np.array([
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_XBODY, n) for n in names
    ])
    return names, indices


# ---------------------------------------------------------------------------
# Reference motion loader
# ---------------------------------------------------------------------------

def load_ref_motion(csv_path: str | Path) -> np.ndarray:
    """Load reference motion CSV, returns array of shape (T, nq+nv).

    The CSV has columns: frame, time, phase, pos_*, vel_*.
    We extract only the pos_ and vel_ numeric columns (skip frame/time/phase).
    """
    df = pd.read_csv(csv_path)
    # Identify pos_ and vel_ columns
    pos_cols = [c for c in df.columns if c.startswith("pos_")]
    vel_cols = [c for c in df.columns if c.startswith("vel_")]
    data = np.hstack([df[pos_cols].values, df[vel_cols].values])
    return data.astype(np.float64)


def compute_ref_nb_keyframes(csv_path: str | Path, ctrl_dt: float) -> int:
    """Compute subsampled keyframe count matching training's load_ref_data().

    Training subsamples the CSV: nb_skip = round(ctrl_dt / frame_duration),
    then keeps every nb_skip-th row. Phase encoding uses len(subsampled) as
    the period, so CPU eval and Unity must use the same value.
    """
    df = pd.read_csv(csv_path, nrows=2)
    frame_duration = round(float(df['time'].iloc[1] - df['time'].iloc[0]), 3)
    nb_skip = round(ctrl_dt / frame_duration)
    with open(csv_path) as f:
        total_rows = sum(1 for _ in f) - 1  # exclude header
    # Mirrors: ref_qpos_qvel[ref_qpos_qvel.index % nb_skip == 0]
    subsampled = len(range(0, total_rows, nb_skip))
    return subsampled


# ---------------------------------------------------------------------------
# Quaternion math helpers (numpy, MuJoCo [w,x,y,z] convention)
# ---------------------------------------------------------------------------

def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product of two quaternions [w,x,y,z]."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ])


def _quat_inv(q: np.ndarray) -> np.ndarray:
    """Inverse (conjugate) of unit quaternion [w,x,y,z]."""
    return np.array([q[0], -q[1], -q[2], -q[3]])


def _quat_to_axis_angle(q: np.ndarray) -> tuple[np.ndarray, float]:
    """Convert quaternion [w,x,y,z] to (axis, angle)."""
    w = np.clip(q[0], -1.0, 1.0)
    angle = 2.0 * np.arccos(abs(w))
    s = np.sqrt(1.0 - w * w)
    if s < 1e-8:
        axis = np.array([0.0, 0.0, 1.0])
    else:
        axis = q[1:4] / s
        if w < 0:
            axis = -axis
    return axis, angle


def _axis_angle_to_quat(axis: np.ndarray, angle: float) -> np.ndarray:
    """Convert axis + angle to quaternion [w,x,y,z]."""
    ha = angle * 0.5
    return np.concatenate([[np.cos(ha)], np.sin(ha) * axis])


def _rotate_by_quat(v: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Rotate vector v by quaternion q [w,x,y,z]."""
    vq = np.array([0.0, v[0], v[1], v[2]])
    return _quat_mul(_quat_mul(q, vq), _quat_inv(q))[1:4]


def _quat_sub(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Quaternion subtraction as 3D angular velocity (axis * angle).

    Matches MJX math.quat_sub: inv(q2) * q1, then extract axis-angle.
    Returns a 3D vector (not a 4D quaternion).
    """
    q = _quat_mul(_quat_inv(q2), q1)
    axis, angle = _quat_to_axis_angle(q)
    return axis * angle


# ---------------------------------------------------------------------------
# MotionMetricsComputer
# ---------------------------------------------------------------------------

def compute_npss(euler_ref: np.ndarray, euler_result: np.ndarray) -> float:
    """Normalized Power Spectrum Similarity between two Euler-angle sequences.

    Compares frequency content via FFT power spectra, normalized per-dimension,
    then measures Earth Mover's Distance on the cumulative distributions.
    Lower = better, 0 = identical frequency content.
    Source: "A Neural Temporal Model for Human Motion Prediction" (2019).
    """
    gt_coeffs = np.fft.fft(euler_ref, axis=0)
    pred_coeffs = np.fft.fft(euler_result, axis=0)

    gt_power = np.square(np.absolute(gt_coeffs))
    pred_power = np.square(np.absolute(pred_coeffs))

    gt_total = np.sum(gt_power, axis=0)
    pred_total = np.sum(pred_power, axis=0)

    gt_norm = np.where(gt_total == 0, 0.0, gt_power / gt_total)
    pred_norm = np.where(pred_total == 0, 0.0, pred_power / pred_total)

    cdf_gt = np.cumsum(gt_norm, axis=0)
    cdf_pred = np.cumsum(pred_norm, axis=0)

    emd = np.linalg.norm(cdf_pred - cdf_gt, ord=1, axis=0)
    power_weighted_emd = np.sum(emd * gt_total) / (np.sum(gt_total) + 1e-8)
    return float(power_weighted_emd)


class MotionMetricsComputer:
    """Computes DeepMimic reward metrics from qpos trajectories using MuJoCo C API."""

    def __init__(
        self,
        mjcf_path: str | Path,
        ref_motion_csv: str | Path,
        ctrl_dt: float = 0.024,
    ):
        self.model = mujoco.MjModel.from_xml_path(str(mjcf_path))
        self.nq = self.model.nq
        self.nv = self.model.nv
        self.ctrl_dt = ctrl_dt

        # Reference motion
        self.ref_data = load_ref_motion(ref_motion_csv)
        assert self.ref_data.shape[1] >= self.nq + self.nv, (
            f"ref_data cols {self.ref_data.shape[1]} < nq+nv={self.nq + self.nv}"
        )

        # End-effector bodies
        self.ee_names, self.ee_indices = find_end_effector_bodies(self.model)

        # Root body is body id 1 (matches base.py:166 hardcoded convention)
        self._root_body_id = 1

        # Default pose (qpos0) for regularization metrics
        self._default_pose = self.model.qpos0.copy()

        # Soft joint limits (mirrors imitation.py:277-278)
        jnt_range = self.model.jnt_range[1:]  # skip freejoint
        c = 0.5 * (jnt_range[:, 0] + jnt_range[:, 1])
        r = jnt_range[:, 1] - jnt_range[:, 0]
        soft_factor = 0.9  # default soft_joint_pos_limit_factor
        self._soft_lowers = c - 0.5 * r * soft_factor
        self._soft_uppers = c + 0.5 * r * soft_factor

        # Pre-allocate MjData for forward kinematics
        self._data = mujoco.MjData(self.model)
        self._ref_data_mj = mujoco.MjData(self.model)

        # Ref motion timing: compute frame duration from CSV time column
        ref_df = pd.read_csv(ref_motion_csv)
        if len(ref_df) > 1:
            self._ref_dt = round(ref_df["time"].iloc[1] - ref_df["time"].iloc[0], 6)
        else:
            self._ref_dt = ctrl_dt

    # -----------------------------------------------------------------------
    # Frame-level reward computation
    # -----------------------------------------------------------------------

    def _get_ref_index(self, time: float) -> int:
        """Map simulation time to reference motion frame index."""
        idx = int(round(time / self._ref_dt))
        return idx % len(self.ref_data)

    def _forward(self, data: mujoco.MjData, qpos: np.ndarray, qvel: np.ndarray):
        """Set qpos/qvel and run mj_forward to populate xpos/xquat."""
        data.qpos[:] = qpos
        data.qvel[:] = qvel
        mujoco.mj_forward(self.model, data)

    def compute_frame_rewards(
        self,
        qpos: np.ndarray,
        qvel: np.ndarray,
        time: float,
    ) -> dict[str, float]:
        """Compute all 13 offline-computable reward components for one frame.

        Returns dict mapping reward name to scalar value.
        """
        ref_idx = self._get_ref_index(time)
        ref_qpos = self.ref_data[ref_idx][:self.nq]
        ref_qvel = self.ref_data[ref_idx][self.nq:self.nq + self.nv]

        # Run forward kinematics on both current and reference states
        self._forward(self._data, qpos, qvel)
        self._forward(self._ref_data_mj, ref_qpos, ref_qvel)

        rewards: dict[str, float] = {}

        # -- Primary imitation rewards --
        rewards["imitation_pos"] = self._reward_imitation_pos(qpos, ref_qpos)
        rewards["imitation_vel"] = self._reward_imitation_vel(qvel, ref_qvel)
        rewards["imitation_com"] = self._reward_imitation_com(qpos, ref_qpos)
        rewards["imitation_com_vel"] = self._reward_imitation_com_vel(qvel, ref_qvel)
        rewards["imitation_endeffector"] = self._reward_imitation_endeffector()

        # -- Secondary rewards (regularization / costs stored as positive values) --
        gravity = self._get_gravity()
        rewards["orientation"] = float(np.sum(np.square(gravity[:2])))
        rewards["lin_vel_z"] = float(np.square(qvel[2]))
        rewards["ang_vel_xy"] = float(np.sum(np.square(qvel[3:5])))
        rewards["joint_deviation_hip"] = 0.0  # placeholder -- requires skeleton-specific hip indices
        rewards["joint_deviation_knee"] = 0.0  # placeholder -- requires skeleton-specific knee indices
        rewards["dof_pos_limits"] = self._cost_dof_pos_limits(qpos)
        rewards["pose"] = self._cost_pose(qpos)
        rewards["alive"] = 1.0

        return rewards

    # -----------------------------------------------------------------------
    # Primary imitation reward formulas
    # -----------------------------------------------------------------------

    def _reward_imitation_pos(self, qpos: np.ndarray, ref_qpos: np.ndarray) -> float:
        """exp(-0.25 * sum((qpos[7:] - ref[7:])^2))"""
        error = np.sum(np.square(qpos[7:] - ref_qpos[7:]))
        return float(np.exp(-0.25 * error))

    def _reward_imitation_vel(self, qvel: np.ndarray, ref_qvel: np.ndarray) -> float:
        """exp(-0.01 * sum((qvel - ref_qvel)^2))"""
        error = np.sum(np.square(qvel - ref_qvel))
        return float(np.exp(-0.01 * error))

    def _reward_imitation_com(self, qpos: np.ndarray, ref_qpos: np.ndarray) -> float:
        """exp(-5.0 * sum((qpos[:2] - ref[:2])^2))

        Simplified: no loop-offset or initial_ref_index correction.
        For single-frame comparison this is the direct XY COM error.
        """
        error = np.sum(np.square(qpos[:2] - ref_qpos[:2]))
        return float(np.exp(-5.0 * error))

    def _reward_imitation_com_vel(self, qvel: np.ndarray, ref_qvel: np.ndarray) -> float:
        """exp(-1.0 * sum((qvel[:3] - ref_qvel[:3])^2))"""
        error = np.sum(np.square(qvel[:3] - ref_qvel[:3]))
        return float(np.exp(-1.0 * error))

    def _reward_imitation_endeffector(self) -> float:
        """End-effector reward using xpos/xquat from mj_forward, with root offset alignment.

        Mirrors imitation.py:1206-1265. Compares world-space EE positions and
        orientations after removing root translation and z-axis rotation offsets.
        """
        ee_idx = self.ee_indices
        root = self._root_body_id

        # Root positions and quaternions
        root_pos = self._data.xpos[root]
        ref_root_pos = self._ref_data_mj.xpos[root]

        xpos = self._data.xpos[ee_idx].copy()
        ref_xpos = self._ref_data_mj.xpos[ee_idx] - (ref_root_pos - root_pos)

        root_quat = self._data.xquat[root]
        ref_root_quat = self._ref_data_mj.xquat[root]

        # Extract z-axis rotation difference (yaw only)
        root_axis, root_angle = _quat_to_axis_angle(root_quat)
        ref_axis, ref_angle = _quat_to_axis_angle(ref_root_quat)
        root_z_angle = root_angle * root_axis[2]
        ref_z_angle = ref_angle * ref_axis[2]
        z_angle_diff = root_z_angle - ref_z_angle
        z_quat_diff = _axis_angle_to_quat(np.array([0.0, 0.0, 1.0]), z_angle_diff)

        # Apply inverse z-rotation to align EE positions with reference
        for i in range(len(ee_idx)):
            xpos[i] = _rotate_by_quat(xpos[i], z_quat_diff)

        xpos_error = xpos - ref_xpos

        # Rotation alignment
        xquat = self._data.xquat[ee_idx].copy()
        ref_xquat = self._ref_data_mj.xquat[ee_idx]
        for i in range(len(ee_idx)):
            xquat[i] = _quat_mul(xquat[i], z_quat_diff)

        xrot_error = np.array([_quat_sub(xquat[i], ref_xquat[i]) for i in range(len(ee_idx))])

        error = np.sum(np.square(xpos_error)) + 0.1 * np.sum(np.square(xrot_error))
        return float(np.exp(-10.0 * error))

    # -----------------------------------------------------------------------
    # Secondary reward helpers
    # -----------------------------------------------------------------------

    def _get_gravity(self) -> np.ndarray:
        """Get gravity vector projected into the torso frame.

        Uses the framequat of body 1 (root) to rotate the world gravity
        vector into the local frame. Matches the gravity sensor output.
        """
        # MuJoCo gravity sensor returns: R^T * gravity_world
        # where R is the body's rotation matrix
        root_quat = self._data.xquat[self._root_body_id]
        gravity_world = np.array([0.0, 0.0, -1.0])  # normalized gravity direction
        # Rotate gravity into local frame: inv(root_quat) * gravity
        return _rotate_by_quat(gravity_world, _quat_inv(root_quat))

    def _cost_dof_pos_limits(self, qpos: np.ndarray) -> float:
        """Penalize joints outside soft limits. Mirrors imitation.py:1010-1013."""
        q = qpos[7:]  # skip freejoint
        n = min(len(q), len(self._soft_lowers))
        q = q[:n]
        out_of_limits = -np.clip(q - self._soft_lowers[:n], None, 0.0)
        out_of_limits += np.clip(q - self._soft_uppers[:n], 0.0, None)
        return float(np.sum(out_of_limits))

    def _cost_pose(self, qpos: np.ndarray) -> float:
        """Deviation from default pose. Mirrors imitation.py:1003-1008.

        Uses full qpos[7:] deviation as a simplified version (the training code
        uses skeleton-specific _hx_idxs which are hard to detect generically).
        """
        return float(np.sum(np.square(qpos[7:] - self._default_pose[7:])))

    # -----------------------------------------------------------------------
    # Velocity estimation
    # -----------------------------------------------------------------------

    def qvel_finite_diff(
        self, qpos_prev: np.ndarray, qpos_next: np.ndarray, dt: float
    ) -> np.ndarray:
        """Naive finite-difference velocity: (next - prev) / dt.

        Iterates joints to handle the qpos→qvel dimension mismatch:
        free joints (7D qpos → 6D qvel) and ball joints (4D qpos → 3D qvel)
        use quaternion subtraction (axis*angle), while hinge/slide pass through.
        """
        qvel = np.zeros(self.nv, dtype=np.float64)
        qi = 0  # qpos index
        vi = 0  # qvel index
        for j in range(self.model.njnt):
            jtype = int(self.model.jnt_type[j])
            qw = _QPOS_WIDTH[jtype]
            dw = _DOF_WIDTH[jtype]
            if jtype == 0:  # FREE: pos(3) + quat(4) → lin_vel(3) + ang_vel(3)
                qvel[vi:vi + 3] = (qpos_next[qi:qi + 3] - qpos_prev[qi:qi + 3]) / dt
                qvel[vi + 3:vi + 6] = _quat_sub(qpos_next[qi + 3:qi + 7], qpos_prev[qi + 3:qi + 7]) / dt
            elif jtype == 1:  # BALL: quat(4) → ang_vel(3)
                qvel[vi:vi + 3] = _quat_sub(qpos_next[qi:qi + 4], qpos_prev[qi:qi + 4]) / dt
            else:  # HINGE or SLIDE: 1→1
                qvel[vi:vi + dw] = (qpos_next[qi:qi + qw] - qpos_prev[qi:qi + qw]) / dt
            qi += qw
            vi += dw
        return qvel

    def qvel_mj_differentiate(
        self, qpos_prev: np.ndarray, qpos_next: np.ndarray, dt: float
    ) -> np.ndarray:
        """Velocity via mujoco.mj_differentiatePos (handles quaternion joints correctly)."""
        qvel = np.zeros(self.nv, dtype=np.float64)
        mujoco.mj_differentiatePos(self.model, qvel, dt, qpos_prev, qpos_next)
        return qvel

    # -----------------------------------------------------------------------
    # Animation fidelity metrics
    # -----------------------------------------------------------------------

    def compute_jitter(
        self, qpos_trajectory: np.ndarray, times: np.ndarray,
    ) -> float:
        """Mean L2 norm of angular acceleration across the trajectory.

        Uses mj_differentiatePos for angular velocity, then finite-diffs
        to get acceleration. Needs >= 3 frames.
        """
        T = len(qpos_trajectory)
        if T < 3:
            return 0.0

        velocities = []
        for t in range(1, T):
            dt = times[t] - times[t - 1]
            if dt <= 0:
                velocities.append(np.zeros(self.nv))
                continue
            qvel = np.zeros(self.nv, dtype=np.float64)
            mujoco.mj_differentiatePos(
                self.model, qvel, dt,
                qpos_trajectory[t - 1], qpos_trajectory[t],
            )
            velocities.append(qvel)

        vel_arr = np.array(velocities)
        accel = np.diff(vel_arr, axis=0)
        for i in range(len(accel)):
            dt = times[i + 2] - times[i + 1]
            if dt > 0:
                accel[i] /= dt

        return float(np.mean(np.linalg.norm(accel, axis=1)))

    def compute_position_distance(
        self, qpos_trajectory: np.ndarray, times: np.ndarray,
    ) -> float:
        """Mean root-relative end-effector MSE in world space (meters^2).

        Runs mj_forward on both current and reference qpos, subtracts root
        position, computes MSE over end-effector xpos.
        """
        T = len(qpos_trajectory)
        if T == 0:
            return 0.0

        errors = []
        for t in range(T):
            qpos = qpos_trajectory[t]
            ref_idx = self._get_ref_index(times[t])
            ref_qpos = self.ref_data[ref_idx][:self.nq]

            self._data.qpos[:] = qpos
            self._data.qvel[:] = 0.0
            mujoco.mj_forward(self.model, self._data)

            self._ref_data_mj.qpos[:] = ref_qpos
            self._ref_data_mj.qvel[:] = 0.0
            mujoco.mj_forward(self.model, self._ref_data_mj)

            root_id = self._root_body_id
            ee_pos = self._data.xpos[self.ee_indices] - self._data.xpos[root_id]
            ref_ee_pos = self._ref_data_mj.xpos[self.ee_indices] - self._ref_data_mj.xpos[root_id]
            errors.append(float(np.mean(np.square(ee_pos - ref_ee_pos))))

        return float(np.mean(errors))

    # -----------------------------------------------------------------------
    # Upper / lower body joint group detection
    # -----------------------------------------------------------------------

    _UPPER_BODY_KEYWORDS = [
        "spine", "neck", "head", "shoulder", "arm", "forearm", "hand",
        "thumb", "index", "middle", "ring", "pinky",
    ]
    _LOWER_BODY_KEYWORDS = [
        "upleg", "leg", "foot", "toe",
    ]

    def _classify_body_groups(self) -> tuple[np.ndarray, np.ndarray]:
        """Split body indices into upper and lower body groups.

        Uses skeleton naming conventions (works for both MM. and LL. prefixes).
        Hips/root is excluded from both — it's the alignment reference.
        Returns (upper_body_ids, lower_body_ids) as numpy arrays.
        """
        upper_ids, lower_ids = [], []
        for i in range(1, self.model.nbody):  # skip world body 0
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, i)
            if name is None:
                continue
            low = name.lower()
            # Skip mocap target bodies
            if "target" in low:
                continue
            # Skip root/hips (used as alignment reference)
            if "hips" in low:
                continue
            if any(kw in low for kw in self._UPPER_BODY_KEYWORDS):
                upper_ids.append(i)
            elif any(kw in low for kw in self._LOWER_BODY_KEYWORDS):
                lower_ids.append(i)
        return np.array(upper_ids, dtype=int), np.array(lower_ids, dtype=int)

    def _find_foot_body_ids(self) -> tuple[list[int], list[str]]:
        """Find foot body IDs for skating detection.

        Returns (foot_ids, foot_names). Detects bodies with 'foot' in name
        (excluding 'toe' — we want the ankle-level foot body).
        """
        foot_ids, foot_names = [], []
        for i in range(1, self.model.nbody):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, i)
            if name is None:
                continue
            low = name.lower()
            if "target" in low:
                continue
            if "foot" in low and "toe" not in low:
                foot_ids.append(i)
                foot_names.append(name)
        return foot_ids, foot_names

    # -----------------------------------------------------------------------
    # SOTA metric: MPJPE (mm, root-relative)
    # -----------------------------------------------------------------------

    def compute_mpjpe(
        self,
        qpos_trajectory: np.ndarray,
        times: np.ndarray,
    ) -> dict[str, float]:
        """Mean Per-Joint Position Error in mm, root-relative.

        The universal cross-paper comparison metric. For each frame:
        1. Run FK on both predicted and reference qpos
        2. Subtract root body position (root-relative)
        3. Compute per-joint L2 error in world space
        4. Average across joints and frames, convert to mm

        Also computes upper/lower body split and failure taxonomy.

        Returns dict with:
          mpjpe_mm: overall MPJPE in mm
          mpjpe_upper_mm: upper body MPJPE
          mpjpe_lower_mm: lower body MPJPE
          mpjpe_ratio: upper/lower ratio (>1 = upper body worse)
          failure_good_pct: frames <30mm
          failure_mild_pct: frames 30-60mm
          failure_moderate_pct: frames 60-150mm
          failure_large_pct: frames >150mm
        """
        T = len(qpos_trajectory)
        if T == 0:
            return {"mpjpe_mm": 0.0}

        upper_ids, lower_ids = self._classify_body_groups()
        # All non-world, non-root, non-mocap bodies
        all_body_ids = np.concatenate([upper_ids, lower_ids]) if len(upper_ids) + len(lower_ids) > 0 else np.arange(2, self.model.nbody)

        per_frame_mpjpe = np.zeros(T)
        per_frame_upper = np.zeros(T)
        per_frame_lower = np.zeros(T)

        for t in range(T):
            qpos = qpos_trajectory[t]
            ref_idx = self._get_ref_index(times[t])
            ref_qpos = self.ref_data[ref_idx][:self.nq]

            # FK for predicted
            self._data.qpos[:] = qpos
            self._data.qvel[:] = 0.0
            mujoco.mj_forward(self.model, self._data)

            # FK for reference
            self._ref_data_mj.qpos[:] = ref_qpos
            self._ref_data_mj.qvel[:] = 0.0
            mujoco.mj_forward(self.model, self._ref_data_mj)

            root = self._root_body_id

            # Root-relative positions for all bodies
            pred_pos = self._data.xpos[all_body_ids] - self._data.xpos[root]
            ref_pos = self._ref_data_mj.xpos[all_body_ids] - self._ref_data_mj.xpos[root]
            errors = np.linalg.norm(pred_pos - ref_pos, axis=1)
            per_frame_mpjpe[t] = np.mean(errors) * 1000.0  # m -> mm

            if len(upper_ids) > 0:
                pred_upper = self._data.xpos[upper_ids] - self._data.xpos[root]
                ref_upper = self._ref_data_mj.xpos[upper_ids] - self._ref_data_mj.xpos[root]
                per_frame_upper[t] = np.mean(np.linalg.norm(pred_upper - ref_upper, axis=1)) * 1000.0
            if len(lower_ids) > 0:
                pred_lower = self._data.xpos[lower_ids] - self._data.xpos[root]
                ref_lower = self._ref_data_mj.xpos[lower_ids] - self._ref_data_mj.xpos[root]
                per_frame_lower[t] = np.mean(np.linalg.norm(pred_lower - ref_lower, axis=1)) * 1000.0

        result = {
            "mpjpe_mm": float(np.mean(per_frame_mpjpe)),
            "mpjpe_std_mm": float(np.std(per_frame_mpjpe)),
        }

        if len(upper_ids) > 0:
            result["mpjpe_upper_mm"] = float(np.mean(per_frame_upper))
        if len(lower_ids) > 0:
            result["mpjpe_lower_mm"] = float(np.mean(per_frame_lower))
        if len(upper_ids) > 0 and len(lower_ids) > 0:
            lower_mean = np.mean(per_frame_lower)
            result["mpjpe_ratio"] = float(np.mean(per_frame_upper) / lower_mean) if lower_mean > 1e-6 else 0.0

        # Failure taxonomy (thresholds in mm)
        result["failure_good_pct"] = float(np.mean(per_frame_mpjpe < 30.0))
        result["failure_mild_pct"] = float(np.mean((per_frame_mpjpe >= 30.0) & (per_frame_mpjpe < 60.0)))
        result["failure_moderate_pct"] = float(np.mean((per_frame_mpjpe >= 60.0) & (per_frame_mpjpe < 150.0)))
        result["failure_large_pct"] = float(np.mean(per_frame_mpjpe >= 150.0))

        return result

    # -----------------------------------------------------------------------
    # SOTA metric: E_vel (mm/frame) and E_acc (mm/frame²)
    # -----------------------------------------------------------------------

    def compute_velocity_acceleration_errors(
        self,
        qpos_trajectory: np.ndarray,
        times: np.ndarray,
    ) -> dict[str, float]:
        """Joint velocity error (E_vel) and acceleration error (E_acc).

        E_vel = mean(||pos_pred[t+1] - pos_pred[t] - (pos_ref[t+1] - pos_ref[t])||)
            per joint, in mm/frame. PHC/HOVER standard for tracking fidelity.

        E_acc = mean(||a_pred - a_ref||) where a[t] = pos[t-1] - 2*pos[t] + pos[t+1]
            per joint, in mm/frame². Measures smoothness.

        Both use world-space FK positions (root-relative) computed per frame.
        """
        T = len(qpos_trajectory)
        if T < 2:
            return {"e_vel_mm_per_frame": 0.0, "e_acc_mm_per_frame2": 0.0}

        upper_ids, lower_ids = self._classify_body_groups()
        all_body_ids = np.concatenate([upper_ids, lower_ids]) if len(upper_ids) + len(lower_ids) > 0 else np.arange(2, self.model.nbody)
        n_bodies = len(all_body_ids)

        # Pre-compute root-relative FK positions for all frames
        pred_positions = np.zeros((T, n_bodies, 3))
        ref_positions = np.zeros((T, n_bodies, 3))

        for t in range(T):
            qpos = qpos_trajectory[t]
            ref_idx = self._get_ref_index(times[t])
            ref_qpos = self.ref_data[ref_idx][:self.nq]

            self._data.qpos[:] = qpos
            self._data.qvel[:] = 0.0
            mujoco.mj_forward(self.model, self._data)

            self._ref_data_mj.qpos[:] = ref_qpos
            self._ref_data_mj.qvel[:] = 0.0
            mujoco.mj_forward(self.model, self._ref_data_mj)

            root = self._root_body_id
            pred_positions[t] = self._data.xpos[all_body_ids] - self._data.xpos[root]
            ref_positions[t] = self._ref_data_mj.xpos[all_body_ids] - self._ref_data_mj.xpos[root]

        # E_vel: velocity = pos[t+1] - pos[t], then error = ||vel_pred - vel_ref||
        pred_vel = np.diff(pred_positions, axis=0)  # (T-1, n_bodies, 3)
        ref_vel = np.diff(ref_positions, axis=0)
        vel_errors = np.linalg.norm(pred_vel - ref_vel, axis=2)  # (T-1, n_bodies)
        e_vel = float(np.mean(vel_errors)) * 1000.0  # m -> mm

        result = {"e_vel_mm_per_frame": e_vel}

        # E_acc: acceleration = pos[t-1] - 2*pos[t] + pos[t+1]
        if T >= 3:
            pred_acc = pred_positions[:-2] - 2 * pred_positions[1:-1] + pred_positions[2:]
            ref_acc = ref_positions[:-2] - 2 * ref_positions[1:-1] + ref_positions[2:]
            acc_errors = np.linalg.norm(pred_acc - ref_acc, axis=2)
            result["e_acc_mm_per_frame2"] = float(np.mean(acc_errors)) * 1000.0
        else:
            result["e_acc_mm_per_frame2"] = 0.0

        return result

    # -----------------------------------------------------------------------
    # SOTA metric: Gait phase analysis
    # -----------------------------------------------------------------------

    def compute_gait_metrics(
        self,
        qpos_trajectory: np.ndarray,
        times: np.ndarray,
    ) -> dict[str, float]:
        """Extract gait phase metrics using foot height + Hilbert transform.

        Adapted from artIK's extract_gait_phase (Starke's DeepPhase representation).
        Uses MuJoCo FK to get foot world-space z-positions, then:
        1. FFT to find dominant gait frequency
        2. Hilbert transform for instantaneous phase
        3. Compute phase consistency (std of instantaneous frequency)

        Returns:
          gait_frequency_hz: dominant gait cycle frequency
          stance_ratio_left: fraction of time left foot is in stance (near ground)
          stance_ratio_right: fraction of time right foot is in stance
          phase_consistency: 1 - normalized phase jitter (1.0 = perfectly periodic)
        """
        from scipy.signal import hilbert

        T = len(qpos_trajectory)
        if T < 16:
            return {
                "gait_frequency_hz": 0.0,
                "stance_ratio_left": 0.0,
                "stance_ratio_right": 0.0,
                "phase_consistency": 0.0,
            }

        foot_ids, foot_names = self._find_foot_body_ids()
        if len(foot_ids) < 2:
            return {
                "gait_frequency_hz": 0.0,
                "stance_ratio_left": 0.0,
                "stance_ratio_right": 0.0,
                "phase_consistency": 0.0,
            }

        # Compute foot heights from FK
        dt = (times[-1] - times[0]) / (T - 1) if T > 1 else self.ctrl_dt
        fps = 1.0 / dt if dt > 0 else 42.0

        foot_heights = np.zeros((T, len(foot_ids)))
        for t in range(T):
            self._data.qpos[:] = qpos_trajectory[t]
            self._data.qvel[:] = 0.0
            mujoco.mj_forward(self.model, self._data)
            for fi, fid in enumerate(foot_ids):
                foot_heights[t, fi] = self._data.xpos[fid, 2]  # world z

        # Identify left/right from naming (fallback: first=left, second=right)
        left_idx, right_idx = 0, min(1, len(foot_ids) - 1)
        for fi, fn in enumerate(foot_names):
            if "left" in fn.lower():
                left_idx = fi
            elif "right" in fn.lower():
                right_idx = fi

        result: dict[str, float] = {}

        # Stance ratio: foot near ground. Ground is at z=0 in MuJoCo,
        # stance = foot z < threshold (tuned for humanoid scale).
        stance_threshold = 0.05  # 5cm above ground
        result["stance_ratio_left"] = float(np.mean(foot_heights[:, left_idx] < stance_threshold))
        result["stance_ratio_right"] = float(np.mean(foot_heights[:, right_idx] < stance_threshold))

        # Gait frequency from FFT on the mean foot height signal
        # Use the left foot; for bipedal gait, left and right have same frequency
        foot_z = foot_heights[:, left_idx]
        foot_z_centered = foot_z - foot_z.mean()

        fft_vals = np.fft.rfft(foot_z_centered)
        fft_power = np.abs(fft_vals) ** 2
        freqs = np.fft.rfftfreq(T, d=dt)
        # Ignore DC (idx 0) and very low frequencies
        min_freq_idx = max(1, int(0.3 / (freqs[1] if len(freqs) > 1 else 1.0)))
        if min_freq_idx < len(fft_power):
            dominant_idx = min_freq_idx + np.argmax(fft_power[min_freq_idx:])
            result["gait_frequency_hz"] = float(freqs[dominant_idx])
        else:
            result["gait_frequency_hz"] = 0.0

        # Phase consistency via Hilbert transform
        analytic = hilbert(foot_z_centered)
        inst_phase = np.unwrap(np.angle(analytic))
        # Instantaneous frequency = d(phase)/dt / (2*pi)
        inst_freq = np.diff(inst_phase) / (2 * np.pi * dt)
        # Phase consistency = 1 - CV(instantaneous frequency)
        if len(inst_freq) > 0 and np.mean(np.abs(inst_freq)) > 1e-6:
            cv = np.std(inst_freq) / np.abs(np.mean(inst_freq))
            result["phase_consistency"] = float(np.clip(1.0 - cv, 0.0, 1.0))
        else:
            result["phase_consistency"] = 0.0

        return result

    # -----------------------------------------------------------------------
    # SOTA metric: Foot skating
    # -----------------------------------------------------------------------

    # Skating detection thresholds (MuJoCo world coordinates, not root-relative)
    _SKATING_HEIGHT_THRESHOLD = 0.05   # meters above ground (z=0)
    _SKATING_VEL_THRESHOLD = 0.01      # m/frame horizontal velocity for "moving"

    def compute_skating_metrics(
        self,
        qpos_trajectory: np.ndarray,
        times: np.ndarray,
    ) -> dict[str, float]:
        """Detect foot skating: foot moving horizontally while near ground.

        Adapted from artIK foot_pinning.py. In MuJoCo world coordinates:
        - Ground is at z=0
        - Contact = foot z < height_threshold AND horizontal speed < vel_threshold
        - Skating = foot z < height_threshold AND horizontal speed >= vel_threshold

        Returns:
          skating_ratio: fraction of frames with skating (avg of both feet)
          skating_speed_mm_s: mean horizontal foot speed during skating, in mm/s
          left_foot_skating_ratio: per-foot skating ratio
          right_foot_skating_ratio: per-foot skating ratio
          left_foot_contact_ratio: per-foot ground contact ratio
          right_foot_contact_ratio: per-foot ground contact ratio
        """
        T = len(qpos_trajectory)
        if T < 2:
            return {"skating_ratio": 0.0, "skating_speed_mm_s": 0.0}

        foot_ids, foot_names = self._find_foot_body_ids()
        if len(foot_ids) < 2:
            return {"skating_ratio": 0.0, "skating_speed_mm_s": 0.0}

        dt = (times[-1] - times[0]) / (T - 1) if T > 1 else self.ctrl_dt
        fps = 1.0 / dt if dt > 0 else 42.0

        # Compute foot world positions
        foot_pos = np.zeros((T, len(foot_ids), 3))
        for t in range(T):
            self._data.qpos[:] = qpos_trajectory[t]
            self._data.qvel[:] = 0.0
            mujoco.mj_forward(self.model, self._data)
            for fi, fid in enumerate(foot_ids):
                foot_pos[t, fi] = self._data.xpos[fid]

        # Identify left/right
        left_idx, right_idx = 0, min(1, len(foot_ids) - 1)
        for fi, fn in enumerate(foot_names):
            if "left" in fn.lower():
                left_idx = fi
            elif "right" in fn.lower():
                right_idx = fi

        result: dict[str, float] = {}
        skating_speeds_all: list[float] = []

        for label, fi in [("left_foot", left_idx), ("right_foot", right_idx)]:
            pos = foot_pos[:, fi]  # (T, 3)

            # Horizontal velocity: XY displacement per frame
            horiz_vel = np.zeros(T)
            horiz_vel[1:] = np.linalg.norm(pos[1:, :2] - pos[:-1, :2], axis=1) / dt

            near_ground = pos[:, 2] < self._SKATING_HEIGHT_THRESHOLD
            slow = horiz_vel < (self._SKATING_VEL_THRESHOLD * fps)

            contact = near_ground & slow
            skating = near_ground & ~slow

            result[f"{label}_contact_ratio"] = float(np.mean(contact))
            result[f"{label}_skating_ratio"] = float(np.mean(skating))

            if skating.any():
                skating_speeds_all.extend(horiz_vel[skating].tolist())

        result["skating_ratio"] = (result["left_foot_skating_ratio"] + result["right_foot_skating_ratio"]) / 2.0
        result["skating_speed_mm_s"] = float(np.mean(skating_speeds_all) * 1000.0) if skating_speeds_all else 0.0

        return result

    # -----------------------------------------------------------------------
    # SOTA metric: Joystick direction / speed decomposition
    # -----------------------------------------------------------------------

    @staticmethod
    def compute_joystick_decomposition(
        commands: np.ndarray,
        local_velocities: np.ndarray,
    ) -> dict[str, float]:
        """Decompose joystick tracking into direction and speed components.

        Standard tracking metric exp(-sigma * ||cmd - vel||^2) mixes direction
        and magnitude. This provides orthogonal decomposition.

        Args:
            commands: (T, 2) XY commanded velocities per frame
            local_velocities: (T, 2) XY actual velocities in local frame per frame

        Returns:
          tracking_direction: mean cosine similarity between cmd and vel (1.0 = perfect)
          tracking_speed_error_ms: mean |cmd_speed - actual_speed| in m/s
          tracking_speed_ratio: mean actual_speed / cmd_speed (1.0 = perfect)
        """
        T = len(commands)
        if T == 0:
            return {
                "tracking_direction": 0.0,
                "tracking_speed_error_ms": 0.0,
                "tracking_speed_ratio": 0.0,
            }

        cmd_speed = np.linalg.norm(commands, axis=1)
        actual_speed = np.linalg.norm(local_velocities, axis=1)

        # Cosine similarity (only for frames where command has nonzero magnitude)
        moving_mask = cmd_speed > 0.01
        if moving_mask.sum() > 0:
            dot = np.sum(commands[moving_mask] * local_velocities[moving_mask], axis=1)
            denom = cmd_speed[moving_mask] * np.clip(actual_speed[moving_mask], 1e-8, None)
            cos_sim = np.clip(dot / denom, -1.0, 1.0)
            direction = float(np.mean(cos_sim))
        else:
            direction = 1.0  # stationary command = no direction to track

        speed_error = float(np.mean(np.abs(cmd_speed - actual_speed)))

        # Speed ratio (only for moving commands to avoid /0)
        if moving_mask.sum() > 0:
            ratios = actual_speed[moving_mask] / np.clip(cmd_speed[moving_mask], 1e-8, None)
            speed_ratio = float(np.mean(ratios))
        else:
            speed_ratio = 1.0

        return {
            "tracking_direction": direction,
            "tracking_speed_error_ms": speed_error,
            "tracking_speed_ratio": speed_ratio,
        }

    # -----------------------------------------------------------------------
    # Trajectory-level aggregation
    # -----------------------------------------------------------------------

    def compute_trajectory_metrics(
        self,
        qpos_trajectory: np.ndarray,
        times: np.ndarray,
        qvel_method: str = "mj_differentiate",
    ) -> dict[str, float]:
        """Iterate frames, aggregate reward means/stds plus trajectory-level stats.

        Args:
            qpos_trajectory: shape (T, nq) array of qpos per frame.
            times: shape (T,) array of simulation times.
            qvel_method: "mj_differentiate", "finite_diff", or "from_ref"
                (from_ref uses the reference motion's qvel for the matching frame).

        Returns:
            Dict with keys like "imitation_pos_mean", "imitation_pos_std",
            "survival_rate", "avg_height", "distance".
        """
        T = len(qpos_trajectory)
        all_rewards: dict[str, list[float]] = {}
        heights: list[float] = []
        alive_count = 0

        for t in range(T):
            qpos = qpos_trajectory[t]
            time_val = times[t]

            # Compute qvel
            if qvel_method == "from_ref":
                ref_idx = self._get_ref_index(time_val)
                qvel = self.ref_data[ref_idx][self.nq:self.nq + self.nv]
            elif qvel_method == "mj_differentiate" and t > 0:
                dt = times[t] - times[t - 1]
                if dt > 0:
                    qvel = self.qvel_mj_differentiate(qpos_trajectory[t - 1], qpos, dt)
                else:
                    qvel = np.zeros(self.nv)
            elif qvel_method == "finite_diff" and t > 0:
                dt = times[t] - times[t - 1]
                if dt > 0:
                    qvel = self.qvel_finite_diff(qpos_trajectory[t - 1], qpos, dt)
                else:
                    qvel = np.zeros(self.nv)
            else:
                # First frame or unknown method: zero velocity
                qvel = np.zeros(self.nv)

            rewards = self.compute_frame_rewards(qpos, qvel, time_val)
            for k, v in rewards.items():
                all_rewards.setdefault(k, []).append(v)

            height = qpos[2]
            heights.append(height)
            if height > 0.3:
                alive_count += 1

        # Aggregate
        result: dict[str, float] = {}
        for k, vals in all_rewards.items():
            arr = np.array(vals)
            result[f"{k}_mean"] = float(np.mean(arr))
            result[f"{k}_std"] = float(np.std(arr))

        result["survival_rate"] = alive_count / max(T, 1)
        result["avg_height"] = float(np.mean(heights))

        # Distance traveled (XY plane, start to end)
        if T > 1:
            result["distance"] = float(np.linalg.norm(
                qpos_trajectory[-1][:2] - qpos_trajectory[0][:2]
            ))
        else:
            result["distance"] = 0.0

        # Animation fidelity metrics
        # Build Euler angle arrays for NPSS (convert ball-joint quats to euler)
        euler_curr = np.array([
            qpos_to_joint_angles(self.model, qpos_trajectory[t])
            for t in range(T)
        ])
        euler_ref = np.array([
            qpos_to_joint_angles(
                self.model,
                self.ref_data[self._get_ref_index(times[t])][:self.nq],
            )
            for t in range(T)
        ])
        result["npss"] = compute_npss(euler_curr, euler_ref)
        result["jitter"] = self.compute_jitter(qpos_trajectory, times)
        result["position_distance"] = self.compute_position_distance(
            qpos_trajectory, times,
        )

        # SOTA-comparable metrics (cross-paper comparison)
        mpjpe_metrics = self.compute_mpjpe(qpos_trajectory, times)
        result.update(mpjpe_metrics)

        vel_acc_metrics = self.compute_velocity_acceleration_errors(qpos_trajectory, times)
        result.update(vel_acc_metrics)

        gait_metrics = self.compute_gait_metrics(qpos_trajectory, times)
        result.update(gait_metrics)

        skating_metrics = self.compute_skating_metrics(qpos_trajectory, times)
        result.update(skating_metrics)

        return result
