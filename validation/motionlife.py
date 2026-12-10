"""MotionLifeScore v2 — phase-tolerant, signal-processing motion fidelity metric.

Two implementations sit side-by-side here:

  • motionlife_kernel_score : single bounded [0, 1] cosine of one Φ feature
    map (multiscale velocity/acceleration kernels + FFT rhythm + jitter +
    contacts + EE orientation).
  • motionlife_v2_score      : interpretable weighted sum of 8 sub-scores
    (pattern, rhythm, contact F1, foot slip, EE position, EE orientation,
    overlap/follow-through, anti-jitter).

Inputs use the cached `_signal_bundle` dict produced by
`validation/autoresearch_afi.py` — keys we rely on:
    pos_world  [T, 22, 3]   global joint positions (Unity y-up)
    quat       [T, 22, 4]   joint world rotations (w, x, y, z)
    foot_z     [T, 2]       L/R foot vertical heights (cached convenience)

The 22-bone layout is the artichar/Unity humanoid; the same JOINT_NAMES
list applies to both the MM and LL skeletons, so the same SEMANTIC_LANDMARK
indices give a cross-rig comparison out of the box.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-8

# JOINT_NAMES (22 bones, shared by MM and LL):
#   0 Hips        1 LUpLeg      2 LLowLeg     3 LFoot      4 LToes
#   5 RUpLeg      6 RLowLeg     7 RFoot       8 RToes
#   9 Spine      10 Chest      11 UpperChest
#  12 LShoulder  13 LUpArm     14 LLowArm    15 LHand
#  16 Neck       17 Head
#  18 RShoulder  19 RUpArm     20 RLowArm    21 RHand
SEMANTIC_LANDMARKS = {
    'pelvis':  0,
    'chest':  11,
    'head':   17,
    'lhand':  15,
    'rhand':  21,
    'lfoot':   3,
    'rfoot':   7,
}
LANDMARK_INDICES = list(SEMANTIC_LANDMARKS.values())  # 7 landmarks
LANDMARK_NAMES   = list(SEMANTIC_LANDMARKS.keys())
EE_LANDMARKS_REL = [LANDMARK_NAMES.index(k) for k in ('head', 'lhand', 'rhand', 'lfoot', 'rfoot')]
FOOT_LANDMARKS_REL = [LANDMARK_NAMES.index(k) for k in ('lfoot', 'rfoot')]
ROOT_LANDMARK_REL = LANDMARK_NAMES.index('pelvis')

# Body parts for overlap/lag matrix and local rhythm (in landmark-relative idx).
BODY_PARTS_REL = [
    [LANDMARK_NAMES.index('pelvis')],
    [LANDMARK_NAMES.index('chest')],
    [LANDMARK_NAMES.index('head')],
    [LANDMARK_NAMES.index('lhand')],
    [LANDMARK_NAMES.index('rhand')],
    [LANDMARK_NAMES.index('lfoot')],
    [LANDMARK_NAMES.index('rfoot')],
]

WEIGHTS_EXPRESSIVE = {
    'pattern': 0.20,  'rhythm': 0.18,  'contact': 0.10,  'foot_slip': 0.08,
    'end_effector_position': 0.14, 'end_effector_orientation': 0.06,
    'overlap_followthrough': 0.14, 'anti_jitter': 0.10,
}
WEIGHTS_TRACKING = {
    'pattern': 0.24,  'rhythm': 0.10,  'contact': 0.14,  'foot_slip': 0.14,
    'end_effector_position': 0.14, 'end_effector_orientation': 0.08,
    'overlap_followthrough': 0.04, 'anti_jitter': 0.12,
}
WEIGHTS_INTERACTION = {
    'pattern': 0.18,  'rhythm': 0.12,  'contact': 0.15,  'foot_slip': 0.12,
    'end_effector_position': 0.17, 'end_effector_orientation': 0.10,
    'overlap_followthrough': 0.06, 'anti_jitter': 0.10,
}


# ---------------------------------------------------------------------------
# Generic numeric helpers (mirror the doc, reuse-friendly).
# ---------------------------------------------------------------------------

def _norm(x, axis=-1, keepdims=False):
    return np.sqrt(np.sum(x * x, axis=axis, keepdims=keepdims) + EPS)


def _unit(x):
    n = np.linalg.norm(x)
    return x / n if n >= EPS else np.zeros_like(x)


def _fd(x, fps):
    return np.diff(x, axis=0) * fps


def _zscore(x):
    return (x - np.mean(x, axis=0, keepdims=True)) / (np.std(x, axis=0, keepdims=True) + EPS)


def _exp_score(err, scale=1.0):
    return float(np.exp(-scale * err))


def _crop_lag(A, B, lag):
    T = min(len(A), len(B))
    if lag < 0:
        return A[-lag:T], B[:T + lag]
    if lag > 0:
        return A[:T - lag], B[lag:T]
    return A[:T], B[:T]


def _cosine(a, b):
    a = a.reshape(-1).astype(np.float64)
    b = b.reshape(-1).astype(np.float64)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + EPS))


def _gaussian_kernel(sigma):
    if sigma <= 0:
        return np.array([1.0])
    radius = int(max(1, round(3 * sigma)))
    x = np.arange(-radius, radius + 1)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return k / np.sum(k)


def _smooth_time(x, sigma):
    if sigma <= 0 or len(x) < 3:
        return x
    k = _gaussian_kernel(sigma)
    r = len(k) // 2
    xp = np.pad(x, ((r, r), (0, 0)), mode='edge')
    y = np.zeros_like(x)
    for c in range(x.shape[1]):
        y[:, c] = np.convolve(xp[:, c], k, mode='valid')
    return y


# ---------------------------------------------------------------------------
# Landmark normalisation
# ---------------------------------------------------------------------------

def landmarks_from_bundle(bundle: dict) -> np.ndarray:
    """Returns root-relative, scale-normalised landmark positions [T, 7, 3]."""
    P = bundle['pos_world']            # [T, 22, 3]
    root = P[:, SEMANTIC_LANDMARKS['pelvis']:SEMANTIC_LANDMARKS['pelvis'] + 1]
    X = P[:, LANDMARK_INDICES] - root
    scale = float(np.median(_norm(X, axis=-1))) + EPS
    return X / scale


# ---------------------------------------------------------------------------
# Sub-score primitives (operating on landmark tensors)
# ---------------------------------------------------------------------------

def _motion_features(X, fps):
    """Returns per-frame z-scored dynamic features for global pattern match."""
    V = _fd(X, fps)
    A = _fd(V, fps)
    V = V[1:]
    speed = _norm(V, axis=-1)
    accel = _norm(A, axis=-1)
    energy = np.sum(speed ** 2, axis=-1, keepdims=True)
    accel_energy = np.sum(accel ** 2, axis=-1, keepdims=True)
    F = np.concatenate([
        V.reshape(len(V), -1), A.reshape(len(A), -1),
        speed, accel, energy, accel_energy,
    ], axis=-1)
    return _zscore(F)


def _best_global_lag(F_ref, F_pred, max_lag_frames):
    best_lag, best = 0, -1.0
    T = min(len(F_ref), len(F_pred))
    for lag in range(-max_lag_frames, max_lag_frames + 1):
        A, B = _crop_lag(F_ref[:T], F_pred[:T], lag)
        if len(A) < 8:
            continue
        s = _cosine(A, B)
        if s > best:
            best, best_lag = s, lag
    return best_lag, float(np.clip(0.5 * (best + 1.0), 0.0, 1.0))


def _rhythm_fft_pair(a, b, fps, fmin=0.2, fmax=12.0):
    T = min(len(a), len(b))
    if T < 8:
        return 1.0
    a = a[:T] - np.mean(a[:T])
    b = b[:T] - np.mean(b[:T])
    win = np.hanning(T)
    A = np.abs(np.fft.rfft(a * win))
    B = np.abs(np.fft.rfft(b * win))
    freqs = np.fft.rfftfreq(T, d=1.0 / fps)
    mask = (freqs >= fmin) & (freqs <= fmax)
    if int(np.sum(mask)) < 2:
        return 1.0
    return float(np.clip(_cosine(np.log1p(A[mask]), np.log1p(B[mask])), 0.0, 1.0))


def _local_rhythm(X_ref, X_pred, fps):
    def part_energy(X, part):
        V = _fd(X, fps)
        speed = _norm(V[:, part], axis=-1)
        return np.sum(speed ** 2, axis=1)
    V_ref = _fd(X_ref, fps); V_pred = _fd(X_pred, fps)
    g_ref = np.sum(_norm(V_ref, axis=-1) ** 2, axis=1)
    g_pred = np.sum(_norm(V_pred, axis=-1) ** 2, axis=1)
    scores = [_rhythm_fft_pair(g_ref, g_pred, fps)]
    for part in BODY_PARTS_REL:
        scores.append(_rhythm_fft_pair(
            part_energy(X_ref, part), part_energy(X_pred, part), fps))
    return float(np.mean(scores))


def _infer_contacts(X, foot_indices, fps, speed_pct=35, height_pct=35):
    """Per-foot contact mask: low height AND low speed, using percentile
    thresholds (scale/fps-invariant). Doc's absolute 0.08 m/s threshold
    doesn't transfer to our scale-normalised landmarks, so we replace it
    with the speed_pct quantile of that foot's own speed time-series."""
    if not foot_indices:
        return None
    V = _fd(X, fps)
    speed = _norm(V, axis=-1)
    out = []
    for j in foot_indices:
        y = X[:-1, j, 1]                     # Unity y-up: column 1 is vertical
        sp = speed[:, j]
        h_thr = float(np.percentile(y,  height_pct))
        s_thr = float(np.percentile(sp, speed_pct))
        out.append((y < h_thr) & (sp < s_thr))
    return np.stack(out, axis=1).astype(np.float32)


def _binary_f1(a, b):
    a, b = a.astype(bool), b.astype(bool)
    tp = float(np.sum(a & b)); fp = float(np.sum(~a & b)); fn = float(np.sum(a & ~b))
    return float((2 * tp) / (2 * tp + fp + fn + EPS))


def _contact_score(X_ref, X_pred, fps, lag):
    C_ref = _infer_contacts(X_ref, FOOT_LANDMARKS_REL, fps)
    C_pred = _infer_contacts(X_pred, FOOT_LANDMARKS_REL, fps)
    if C_ref is None or C_pred is None:
        return 1.0
    A, B = _crop_lag(C_ref, C_pred, lag)
    if len(A) < 2:
        return 1.0
    return _binary_f1(A, B)


def _foot_slip_score(X_ref, X_pred, fps, lag):
    C_ref = _infer_contacts(X_ref, FOOT_LANDMARKS_REL, fps)
    if C_ref is None:
        return 1.0
    V_pred = _fd(X_pred, fps)
    V_pred, _ = _crop_lag(V_pred, V_pred, lag)
    C_ref, _ = _crop_lag(C_ref, C_ref, lag)
    T = min(len(V_pred), len(C_ref))
    V_pred = V_pred[:T]; C_ref = C_ref[:T]
    slips = []
    for c, j in enumerate(FOOT_LANDMARKS_REL):
        contact = C_ref[:, c].astype(bool)
        if int(np.sum(contact)) == 0:
            continue
        # horizontal speed = norm of (x, z) components (Unity y-up)
        h_speed = _norm(V_pred[contact, j][:, [0, 2]], axis=-1)
        slips.append(float(np.mean(h_speed)))
    # scale=0.5: positions are scale-normalised (median bone ~1), so typical
    # in-contact horizontal speed runs 0.1–2.0; scale=0.5 maps that band to
    # a useful [0, 1] response.
    return _exp_score(float(np.mean(slips)), scale=0.5) if slips else 1.0


def _ee_position_score(X_ref, X_pred, lag):
    A = X_ref[:, EE_LANDMARKS_REL]
    B = X_pred[:, EE_LANDMARKS_REL]
    A, B = _crop_lag(A, B, lag)
    if len(A) == 0:
        return 1.0
    err = float(np.mean(_norm(A - B, axis=-1)))
    # scale=1.0 for scale-normalised landmark distances (median bone ~1).
    return _exp_score(err, scale=1.0)


def _quat_to_rotmat(q):
    """q: [..., 4] in (w, x, y, z); returns [..., 3, 3]."""
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.empty(q.shape[:-1] + (3, 3))
    R[..., 0, 0] = 1 - 2 * (y * y + z * z)
    R[..., 0, 1] = 2 * (x * y - z * w)
    R[..., 0, 2] = 2 * (x * z + y * w)
    R[..., 1, 0] = 2 * (x * y + z * w)
    R[..., 1, 1] = 1 - 2 * (x * x + z * z)
    R[..., 1, 2] = 2 * (y * z - x * w)
    R[..., 2, 0] = 2 * (x * z - y * w)
    R[..., 2, 1] = 2 * (y * z + x * w)
    R[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def _rotation_geodesic(R_ref, R_pred):
    R = np.matmul(np.swapaxes(R_ref, -1, -2), R_pred)
    tr = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    c = np.clip((tr - 1.0) / 2.0, -1.0, 1.0)
    return np.arccos(c)


def _ee_orientation_score(R_ref_w, R_pred_w, lag):
    """Both R_*_w: [T, 22, 3, 3] world rotations; we slice the EE landmark joints."""
    if R_ref_w is None or R_pred_w is None:
        return 1.0
    ee_orig_idx = [LANDMARK_INDICES[i] for i in EE_LANDMARKS_REL]
    A = R_ref_w[:, ee_orig_idx]
    B = R_pred_w[:, ee_orig_idx]
    A, B = _crop_lag(A, B, lag)
    if len(A) == 0:
        return 1.0
    theta = float(np.mean(_rotation_geodesic(A, B)))
    return _exp_score(theta, scale=1.0)


def _body_part_speed(X, part, fps):
    V = _fd(X, fps)
    return np.mean(_norm(V[:, part], axis=-1), axis=1)


def _pairwise_lag_matrix(signals, max_lag):
    n = len(signals)
    L = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        a = signals[i] - np.mean(signals[i])
        for j in range(n):
            if i == j:
                continue
            b = signals[j] - np.mean(signals[j])
            best, best_lag = -1.0, 0
            for lag in range(-max_lag, max_lag + 1):
                aa, bb = _crop_lag(a, b, lag)
                if len(aa) < 8:
                    continue
                s = _cosine(aa, bb)
                if s > best:
                    best, best_lag = s, lag
            L[i, j] = best_lag
    return L


def _overlap_score(X_ref, X_pred, fps, max_lag_frames):
    if len(BODY_PARTS_REL) < 2:
        return 1.0
    ref_sigs = [_body_part_speed(X_ref, p, fps) for p in BODY_PARTS_REL]
    pred_sigs = [_body_part_speed(X_pred, p, fps) for p in BODY_PARTS_REL]
    T = min(min(map(len, ref_sigs)), min(map(len, pred_sigs)))
    ref_sigs = [s[:T] for s in ref_sigs]
    pred_sigs = [s[:T] for s in pred_sigs]
    L_ref  = _pairwise_lag_matrix(ref_sigs, max_lag_frames)
    L_pred = _pairwise_lag_matrix(pred_sigs, max_lag_frames)
    err = float(np.mean(np.abs(L_ref - L_pred))) / (max_lag_frames + EPS)
    return _exp_score(err, scale=2.0)


def _high_freq_jerk_ratio(X, fps, cutoff_hz=10.0):
    V = _fd(X, fps); A = _fd(V, fps); J = _fd(A, fps)
    T = len(J)
    if T < 8:
        return 0.0
    freqs = np.fft.rfftfreq(T, d=1.0 / fps)
    power = np.abs(np.fft.rfft(J.reshape(T, -1), axis=0)) ** 2
    total = float(np.sum(power)) + EPS
    high = float(np.sum(power[freqs >= cutoff_hz]))
    return high / total


def _anti_jitter_score(X_ref, X_pred, fps, cutoff_hz=10.0):
    jr = _high_freq_jerk_ratio(X_ref, fps, cutoff_hz)
    jp = _high_freq_jerk_ratio(X_pred, fps, cutoff_hz)
    excess = max(0.0, jp - jr)
    return _exp_score(excess, scale=8.0)


# ---------------------------------------------------------------------------
# Public API: weighted v2
# ---------------------------------------------------------------------------

def motionlife_v2_score(
    r_bundle: dict, s_bundle: dict, *,
    dt: float = 0.032, weights: dict | None = None,
    max_lag_seconds: float = 0.25,
) -> dict:
    """Returns a dict with 'score' (weighted [0,1]) and per-component sub-scores."""
    if weights is None:
        weights = WEIGHTS_EXPRESSIVE
    fps = 1.0 / dt

    X_ref  = landmarks_from_bundle(r_bundle)
    X_pred = landmarks_from_bundle(s_bundle)

    F_ref = _motion_features(X_ref, fps)
    F_pred = _motion_features(X_pred, fps)
    max_lag = int(round(max_lag_seconds * fps))
    lag, pattern = _best_global_lag(F_ref, F_pred, max_lag)

    rhythm  = _local_rhythm(X_ref, X_pred, fps)
    contact = _contact_score(X_ref, X_pred, fps, lag)
    slip    = _foot_slip_score(X_ref, X_pred, fps, lag)
    ee_pos  = _ee_position_score(X_ref, X_pred, lag)

    # EE orientation needs world rotations [T, 22, 3, 3]
    R_ref_w = _quat_to_rotmat(r_bundle['quat']) if 'quat' in r_bundle else None
    R_pre_w = _quat_to_rotmat(s_bundle['quat']) if 'quat' in s_bundle else None
    ee_ori  = _ee_orientation_score(R_ref_w, R_pre_w, lag)

    overlap = _overlap_score(X_ref, X_pred, fps, max_lag)
    jitter  = _anti_jitter_score(X_ref, X_pred, fps)

    sub = {
        'pattern': pattern, 'rhythm': rhythm, 'contact': contact,
        'foot_slip': slip,
        'end_effector_position': ee_pos, 'end_effector_orientation': ee_ori,
        'overlap_followthrough': overlap, 'anti_jitter': jitter,
    }
    total_w = sum(weights.get(k, 0.0) for k in sub) + EPS
    score = sum(weights.get(k, 0.0) * v for k, v in sub.items()) / total_w
    score = float(np.clip(score, 0.0, 1.0))
    return {'score': score, 'best_lag_frames': int(lag),
            'best_lag_seconds': float(lag / fps), **sub}


# ---------------------------------------------------------------------------
# Public API: kernelized
# ---------------------------------------------------------------------------

def _motion_kernel_features(
    X: np.ndarray, *, fps: float,
    contact: np.ndarray | None = None,
    R_world: np.ndarray | None = None,
    sigmas=(0, 1, 2, 4, 8),
    weights: dict | None = None,
) -> np.ndarray:
    """Φ feature map for the kernelized score. X is [T, K, 3] normalised."""
    if weights is None:
        weights = {'dynamics': 0.40, 'rhythm': 0.25, 'jitter': 0.15,
                   'contacts': 0.12, 'orientation': 0.08}
    if len(X) < 8:
        return np.zeros(1, dtype=np.float32)
    V = _fd(X, fps); A = _fd(V, fps); J = _fd(A, fps)
    T = len(J)
    X0 = X[3:3 + T]; V0 = V[2:2 + T]; A0 = A[1:1 + T]; J0 = J[:T]
    speed = _norm(V0, axis=-1); accel = _norm(A0, axis=-1)
    channels = [V0.reshape(T, -1), A0.reshape(T, -1), speed, accel,
                X0[:, EE_LANDMARKS_REL].reshape(T, -1)]
    D = _zscore(np.concatenate(channels, axis=1))
    multiscale = [_smooth_time(D, sigma) for sigma in sigmas]
    dyn_feat = np.concatenate(multiscale, axis=1).reshape(-1)

    # Rhythm — FFT log-mag of energy in expressive band
    energy = (speed ** 2)  # [T, K]
    rhythm_feat = _fft_features(energy, fps, fmin=0.2, fmax=12.0)

    # Jitter — high-freq band of jerk
    jerk_chan = J0.reshape(T, -1)
    jitter_feat = _fft_features(jerk_chan, fps, fmin=10.0, fmax=fps / 2.0)

    blocks = [
        weights['dynamics']    * _unit(dyn_feat),
        weights['rhythm']      * _unit(rhythm_feat),
        weights['jitter']      * _unit(jitter_feat),
    ]

    if contact is not None and len(contact) >= T + 3:
        C = contact[3:3 + T]
        if len(C) == T:
            blocks.append(weights['contacts'] * _unit(_zscore(C).reshape(-1)))

    if R_world is not None and len(R_world) >= T + 3:
        R0 = R_world[3:3 + T]                # [T, 22, 3, 3]
        ee_orig_idx = [LANDMARK_INDICES[i] for i in EE_LANDMARKS_REL]
        # 6D rotation features — first two columns of each rotmat
        ori = R0[:, ee_orig_idx][..., :2].reshape(T, -1)
        ori = _zscore(ori)
        ori_feat = np.concatenate([_smooth_time(ori, s) for s in sigmas], axis=1).reshape(-1)
        blocks.append(weights['orientation'] * _unit(ori_feat))

    phi = np.concatenate(blocks)
    return _unit(phi).astype(np.float32)


def _fft_features(x, fps, fmin, fmax):
    T = len(x)
    if T < 8:
        return np.zeros(1, dtype=np.float32)
    x = x - np.mean(x, axis=0, keepdims=True)
    win = np.hanning(T)[:, None]
    mag = np.abs(np.fft.rfft(x * win, axis=0))
    freqs = np.fft.rfftfreq(T, d=1.0 / fps)
    mask = (freqs >= fmin) & (freqs <= fmax)
    if int(np.sum(mask)) < 2:
        return np.zeros(1, dtype=np.float32)
    return np.log1p(mag[mask]).reshape(-1).astype(np.float32)


def _cosine01(a, b):
    na = np.linalg.norm(a); nb = np.linalg.norm(b)
    if na < EPS and nb < EPS:
        return 1.0
    if na < EPS or nb < EPS:
        return 0.0
    return float(np.clip(np.dot(a, b) / (na * nb + EPS), 0.0, 1.0))


def motionlife_kernel_score(
    r_bundle: dict, s_bundle: dict, *,
    dt: float = 0.032, max_lag_seconds: float = 0.25,
) -> dict:
    """Single bounded [0,1] cosine over the kernel feature map."""
    fps = 1.0 / dt
    X_ref  = landmarks_from_bundle(r_bundle)
    X_pred = landmarks_from_bundle(s_bundle)
    C_ref  = _infer_contacts(X_ref, FOOT_LANDMARKS_REL, fps)
    C_pred = _infer_contacts(X_pred, FOOT_LANDMARKS_REL, fps)
    R_ref_w = _quat_to_rotmat(r_bundle['quat']) if 'quat' in r_bundle else None
    R_pre_w = _quat_to_rotmat(s_bundle['quat']) if 'quat' in s_bundle else None

    max_lag = int(round(max_lag_seconds * fps))
    best_score, best_lag = 0.0, 0
    for lag in range(-max_lag, max_lag + 1):
        A, B = _crop_lag(X_ref, X_pred, lag)
        if len(A) < 8:
            continue
        CA, CB = (None, None)
        if C_ref is not None and C_pred is not None:
            CA, CB = _crop_lag(C_ref, C_pred, lag)
        RA, RB = (None, None)
        if R_ref_w is not None and R_pre_w is not None:
            RA, RB = _crop_lag(R_ref_w, R_pre_w, lag)
        phi_a = _motion_kernel_features(A, fps=fps, contact=CA, R_world=RA)
        phi_b = _motion_kernel_features(B, fps=fps, contact=CB, R_world=RB)
        if len(phi_a) != len(phi_b):
            # rhythm/jitter feature lengths depend on T — pad shorter to match
            n = min(len(phi_a), len(phi_b))
            phi_a = phi_a[:n]; phi_b = phi_b[:n]
        s = _cosine01(phi_a, phi_b)
        if s > best_score:
            best_score, best_lag = s, lag
    return {'score': float(best_score), 'best_lag_frames': int(best_lag),
            'best_lag_seconds': float(best_lag / fps)}


# ---------------------------------------------------------------------------
# Sweep harness adapter — returns flat dict of named scalar components.
# ---------------------------------------------------------------------------

def motionlife_components(r_bundle: dict, s_bundle: dict, *, dt: float = 0.032) -> dict:
    """One call, returns all named MotionLife scalars for the autoresearch sweep."""
    out = {}
    kern = motionlife_kernel_score(r_bundle, s_bundle, dt=dt)
    out['ml_kernel'] = kern['score']
    for tag, w in (('expressive', WEIGHTS_EXPRESSIVE),
                   ('tracking',   WEIGHTS_TRACKING),
                   ('interaction', WEIGHTS_INTERACTION)):
        d = motionlife_v2_score(r_bundle, s_bundle, dt=dt, weights=w)
        out[f'ml_v2_{tag}'] = d['score']
        if tag == 'expressive':
            # Surface sub-scores once for ablation (under expressive weighting)
            for k in ('pattern', 'rhythm', 'contact', 'foot_slip',
                      'end_effector_position', 'end_effector_orientation',
                      'overlap_followthrough', 'anti_jitter'):
                out[f'ml_sub_{k}'] = float(d[k])
    return out
