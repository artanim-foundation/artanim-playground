#!/usr/bin/env python3
"""Compute paper-matched EE-distance + joint-angle metrics for Web vs Unity.

Single source of truth for each side:

  * Web → ``validation/web_results/test_qpos_<key>.json`` (browser bundle
    fanned out by ``ingest_web_results.py``). Replayed through MuJoCo C
    via ``MotionMetricsComputer`` (mj_forward) to derive world body pose.
  * Unity → ``validation/deepmimic/results/<exp>/*_UNITY.csv`` (the same
    P6-unified rollouts that drive ``animation_fidelity.json`` and paper
    Table~1 / the AFI figures). World-space pose is read directly from
    the CSV — both metrics are coordinate-frame invariant so this matches
    the qpos→mj_forward result without needing a second simulator.

Both metrics mirror the artanim paper figures (``generate_paper_figures.py``):

  * EE distance error — per end-effector scalar |EE - Hips| (fig2a's
    ``ee_dist``: root-translation aligned, no rotation alignment), error is
    |dist_result - dist_ref| averaged over the four hand/foot EEs. In mm.
  * Joint orientation error — geodesic angle between result and reference
    world body orientations (fig1's ``ang_diff``), averaged over all
    skeleton bodies. In degrees.

For each ``(method ∈ {DM, ADD}) × (skel ∈ {MM, LL}) × motion``:

1. Look up the canonical ``experiment_id`` from ``experiments_config.EXPERIMENTS``.
2. Web side: locate the qpos JSON, read the experiment checkpoint metadata to
   build a ``MotionMetricsComputer``, run both metrics per-frame.
3. Unity side: locate the matching ``_UNITY.csv``/``_REF.csv`` pair in
   ``validation/deepmimic/results/<exp>/`` and call
   ``compute_unity_add_from_csv.compute_pair`` — same metric formulas, no
   second MuJoCo replay needed.

Output: ``validation/web_results/comparison_metrics.json`` keyed by
``f"{method.lower()}_{skel.lower()}_{motion.lower()}"`` with sub-blocks
``web``, ``unity``, and ``meta``.

Usage::

    uv run validation/compute_web_vs_unity.py
    uv run validation/compute_web_vs_unity.py --max-duration 8.0
    uv run validation/compute_web_vs_unity.py --motions Neutral,Angry
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

from validation.experiments_config import EXPERIMENTS, MOTIONS  # noqa: E402
from validation.compute_unity_add_from_csv import (  # noqa: E402
    compute_pair as compute_unity_csv_pair,
    find_csv_pair as find_unity_csv_pair,
)

WEB_RESULTS_DIR = PROJECT_ROOT / 'validation' / 'web_results'


def find_web_qpos(method: str, skel: str, motion: str) -> Path | None:
    """Lookup test_qpos for one (method, skel, motion) emitted by ingest."""
    key = f"{method.lower()}_{skel.lower()}_{motion.lower()}"
    path = WEB_RESULTS_DIR / f"test_qpos_{key}.json"
    return path if path.exists() else None


def find_experiment_metadata(experiment_id: str) -> dict | None:
    """Locate logs/<exp>/checkpoints/*_metadata.json and return it as dict."""
    log_dir = PROJECT_ROOT / 'logs' / experiment_id
    if not log_dir.exists():
        return None
    ckpt = log_dir / 'checkpoints'
    if not ckpt.exists():
        return None
    metas = list(ckpt.glob('*_metadata.json'))
    if not metas:
        return None
    with open(metas[0]) as f:
        return json.load(f)


# ─────────────────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────────────────

def load_qpos_json(path: Path, max_duration: float | None) -> tuple[np.ndarray, np.ndarray]:
    """Load Unity-flat-style JSON. Deduplicate same-timestamp + truncate.

    Mirrors the dedup logic in ``validate_unity_metrics.compute_unity_metrics``
    so web/Unity are processed the same way.
    """
    with open(path) as f:
        data = json.load(f)
    qpos = np.asarray(data['qpos'], dtype=np.float64)
    times = np.asarray(data['times'], dtype=np.float64)

    if len(times) > 1:
        keep = np.concatenate([[True], np.diff(times) > 1e-6])
        if keep.sum() < len(times):
            qpos = qpos[keep]
            times = times[keep]

    if max_duration is not None and len(times) > 0:
        t0 = times[0]
        mask = times <= t0 + max_duration + 1e-9
        if mask.sum() < len(times):
            qpos = qpos[mask]
            times = times[mask]

    return qpos, times


def compute_one_side(
    qpos_path: Path,
    mjcf_path: Path,
    ref_csv: Path,
    ctrl_dt: float,
    max_duration: float | None,
) -> dict | None:
    """Run the paper-matched EE-distance + joint-angle metrics on one qpos JSON.

    Returns aggregate scalars plus per-frame curves so the figures script
    doesn't have to re-instantiate MuJoCo to re-derive them.
    """
    import mujoco
    from validation.metrics import MotionMetricsComputer

    qpos, times = load_qpos_json(qpos_path, max_duration)
    if len(qpos) == 0:
        return None

    computer = MotionMetricsComputer(
        mjcf_path=mjcf_path,
        ref_motion_csv=ref_csv,
        ctrl_dt=ctrl_dt,
    )
    model = computer.model
    root = computer._root_body_id

    # Schema mismatch guard: web is humanoid-only (nq=54) but the source
    # training MJCF may include extra perturbation bodies. Pad with zeros so
    # the FK call has the expected length.
    if qpos.shape[1] < computer.nq:
        pad = np.zeros((len(qpos), computer.nq - qpos.shape[1]))
        qpos = np.concatenate([qpos, pad], axis=1)
    elif qpos.shape[1] > computer.nq:
        qpos = qpos[:, :computer.nq]

    # fig2a's EE set is hands + feet only (its origin is the Hips, not an EE).
    # MotionMetricsComputer.ee_indices also pulls in root/hips/head — filter
    # those out so the metric matches the paper figure exactly.
    ee_ids = np.array(
        [int(i) for i, name in zip(computer.ee_indices, computer.ee_names)
         if 'hand' in name.lower() or 'foot' in name.lower()],
        dtype=int,
    )
    ee_names = [name for name in computer.ee_names
                if 'hand' in name.lower() or 'foot' in name.lower()]

    # fig1's angular metric is per-joint; aggregate it over every skeleton
    # body (skip world body 0 and any mocap target bodies).
    joint_ids = []
    for i in range(1, model.nbody):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
        if name and 'target' not in name.lower():
            joint_ids.append(i)
    joint_ids = np.array(joint_ids, dtype=int)

    per_frame_ee_mm = []
    per_frame_jang_deg = []
    for t in range(len(qpos)):
        ref_idx = computer._get_ref_index(times[t])
        ref_qpos = computer.ref_data[ref_idx][:computer.nq]

        computer._data.qpos[:] = qpos[t]
        computer._data.qvel[:] = 0.0
        mujoco.mj_forward(model, computer._data)
        computer._ref_data_mj.qpos[:] = ref_qpos
        computer._ref_data_mj.qvel[:] = 0.0
        mujoco.mj_forward(model, computer._ref_data_mj)

        # EE distance (fig2a ee_dist): scalar |EE - Hips| reach distance,
        # compared scalar-vs-scalar between result and reference.
        d_res = np.linalg.norm(
            computer._data.xpos[ee_ids] - computer._data.xpos[root], axis=1)
        d_ref = np.linalg.norm(
            computer._ref_data_mj.xpos[ee_ids] - computer._ref_data_mj.xpos[root],
            axis=1)
        per_frame_ee_mm.append(float(np.mean(np.abs(d_res - d_ref)) * 1000.0))

        # Joint orientation error (fig1 ang_diff): geodesic angle between the
        # result and reference world body quaternions. For unit quaternions
        # the relative-rotation half-angle is arccos|<q_res, q_ref>|.
        dots = np.sum(
            computer._data.xquat[joint_ids] * computer._ref_data_mj.xquat[joint_ids],
            axis=1)
        angs = 2.0 * np.arccos(np.clip(np.abs(dots), 0.0, 1.0))
        per_frame_jang_deg.append(float(np.degrees(np.mean(angs))))

    ee_arr = np.asarray(per_frame_ee_mm)
    jang_arr = np.asarray(per_frame_jang_deg)
    return {
        'qpos_path': str(qpos_path.relative_to(PROJECT_ROOT)) if qpos_path.is_relative_to(PROJECT_ROOT) else str(qpos_path),
        'num_frames': len(qpos),
        'duration_seconds': float(times[-1] - times[0]) if len(times) > 1 else 0.0,
        'ee_dist_err_mm': float(np.mean(ee_arr)),
        'ee_dist_err_std_mm': float(np.std(ee_arr)),
        'joint_angle_err_deg': float(np.mean(jang_arr)),
        'joint_angle_err_std_deg': float(np.std(jang_arr)),
        'per_frame': {
            'times': times.tolist(),
            'ee_dist_err_mm': per_frame_ee_mm,
            'joint_angle_err_deg': per_frame_jang_deg,
        },
        'ee_body_names': ee_names,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Sweep driver
# ─────────────────────────────────────────────────────────────────────────────

def compute_all(
    methods: list[str],
    skels: list[str],
    motions: list[str],
    max_duration: float | None,
) -> dict:
    out: dict = {}
    for method in methods:
        for skel in skels:
            cat = f"{method}-{skel}"
            exps = dict(zip(MOTIONS, EXPERIMENTS.get(cat, [None] * len(MOTIONS))))
            for motion in motions:
                key = f"{method.lower()}_{skel.lower()}_{motion.lower()}"
                exp_id = exps.get(motion)
                meta = find_experiment_metadata(exp_id) if exp_id else None
                if not meta:
                    print(f"  {key:24s}  SKIP (no checkpoint metadata for {exp_id})")
                    out[key] = {'web': None, 'unity': None,
                                'meta': {'experiment_id': exp_id, 'error': 'no_metadata'}}
                    continue
                mjcf_path = PROJECT_ROOT / meta['mjcf_file']
                ref_data = meta['ref_data']
                if isinstance(ref_data, list):
                    ref_data = ref_data[0]
                ref_csv = PROJECT_ROOT / ref_data
                ctrl_dt = float(meta.get('ctrl_dt', 0.032))

                if not mjcf_path.exists():
                    print(f"  {key:24s}  SKIP (MJCF missing: {mjcf_path})")
                    out[key] = {'web': None, 'unity': None,
                                'meta': {'experiment_id': exp_id, 'error': 'mjcf_missing'}}
                    continue
                if not ref_csv.exists():
                    print(f"  {key:24s}  SKIP (ref CSV missing: {ref_csv})")
                    out[key] = {'web': None, 'unity': None,
                                'meta': {'experiment_id': exp_id, 'error': 'ref_csv_missing'}}
                    continue

                t0 = time.perf_counter()
                web_path = find_web_qpos(method, skel, motion)
                unity_csv, unity_ref_csv = find_unity_csv_pair(exp_id)

                web_result = None
                if web_path:
                    try:
                        web_result = compute_one_side(web_path, mjcf_path, ref_csv,
                                                      ctrl_dt, max_duration)
                    except Exception as e:
                        print(f"  {key:24s}  web FAIL: {e}")
                # Unity: read world-space xpos/xquat directly from the P6
                # CSV rollouts. Same source as animation_fidelity.json — no
                # second MuJoCo replay needed.
                unity_result = None
                if unity_csv and unity_ref_csv:
                    try:
                        unity_result = compute_unity_csv_pair(
                            unity_csv, unity_ref_csv, max_duration)
                        unity_result['unity_csv'] = str(
                            unity_csv.relative_to(PROJECT_ROOT))
                        unity_result['ref_csv'] = str(
                            unity_ref_csv.relative_to(PROJECT_ROOT))
                    except Exception as e:
                        print(f"  {key:24s}  unity FAIL: {e}")

                dt = time.perf_counter() - t0
                web_str = f"web EE {web_result['ee_dist_err_mm']:5.1f}mm" if web_result else "web  ---"
                uni_str = f"uni EE {unity_result['ee_dist_err_mm']:5.1f}mm" if unity_result else "uni  ---"
                print(f"  {key:24s}  {web_str}   {uni_str}   ({dt:.1f}s)")

                out[key] = {
                    'web': web_result,
                    'unity': unity_result,
                    'meta': {
                        'experiment_id': exp_id,
                        'method': method, 'skel': skel, 'motion': motion,
                        'mjcf_file': meta['mjcf_file'],
                        'ref_data': ref_data,
                        'ctrl_dt': ctrl_dt,
                        'web_path': str(web_path.relative_to(PROJECT_ROOT)) if web_path else None,
                        'unity_csv_path': str(unity_csv.relative_to(PROJECT_ROOT)) if unity_csv else None,
                    },
                }
    return out


def main():
    parser = argparse.ArgumentParser(description=(__doc__ or '').splitlines()[0])
    parser.add_argument('--methods', default='DM,ADD',
                        help='Comma-separated subset of DM,AMP,ADD (default: DM,ADD)')
    parser.add_argument('--skels', default='MM,LL',
                        help='Comma-separated subset of MM,LL (default: MM,LL)')
    parser.add_argument('--motions', default=','.join(MOTIONS),
                        help=f'Comma-separated subset of {",".join(MOTIONS)}')
    parser.add_argument('--max-duration', type=float, default=3.0,
                        help='Trim trajectories to this many seconds (default: 3.0, matches paper fig2a)')
    parser.add_argument('--out', type=Path,
                        default=WEB_RESULTS_DIR / 'comparison_metrics.json')
    args = parser.parse_args()

    methods = [m.strip() for m in args.methods.split(',') if m.strip()]
    skels = [s.strip() for s in args.skels.split(',') if s.strip()]
    motions = [m.strip() for m in args.motions.split(',') if m.strip()]

    if not WEB_RESULTS_DIR.exists():
        print(f"ERROR: {WEB_RESULTS_DIR} does not exist. Run ingest_web_results.py first.",
              file=sys.stderr)
        sys.exit(1)

    print(f"# Computing metrics for {len(methods) * len(skels) * len(motions)} (method,skel,motion) combos")
    print(f"# max_duration={args.max_duration}s")
    out = compute_all(methods, skels, motions, args.max_duration)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'generated_at': time.strftime('%Y-%m-%dT%H:%M:%S'),
        'max_duration_seconds': args.max_duration,
        'methods': methods,
        'skels': skels,
        'motions': motions,
        'results': out,
    }
    with open(args.out, 'w') as f:
        json.dump(payload, f, indent=2)
    print(f"\nWrote {args.out}")


if __name__ == '__main__':
    main()
