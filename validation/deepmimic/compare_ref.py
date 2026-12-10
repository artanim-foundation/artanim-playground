#!/usr/bin/env python3
"""Compare policy trajectories against reference motions — produces paper metrics.

Converts qpos trajectories (from reference CSV, CPU eval, and Unity test) to world-space
body positions/rotations via MuJoCo forward kinematics (mj_forward). Then calls
evaluate_animation_fidelity_unity.evaluate() to compute RotDist, PosDist, NPSS,
Jitter, AFI (Animation Fidelity Index), and EE Diff for CPU-vs-REF and Unity-vs-REF.

Requires eval_policy.py (step 2) and Unity headless test (step 4) to have run first.

Input:
  logs/{experiment}/checkpoints/eval_cpu_metrics.json (CPU qpos trajectory)
  Exports/test_qpos_*.json (Unity qpos trajectory)
  Reference motion CSV from training config (via Hydra yaml)

Output (per experiment, in validation/deepmimic/results/{experiment}/):
  {motion}_REF.csv, {motion}_CPU.csv, {motion}_UNITY.csv — world-space body trajectories
  fidelity_metrics.json — aggregated metrics with per-frame std
  cpu/ and unity/ subdirectories with diagnostic plots

Usage:
  uv run validation/deepmimic/compare_ref.py                    # no args → refresh AFI fields in all existing fidelity_metrics.json
  uv run validation/deepmimic/compare_ref.py logs/{experiment}
  uv run validation/deepmimic/compare_ref.py --all              # all best experiments (6 categories × 8 styles)
  uv run validation/deepmimic/compare_ref.py --category DM-MM   # 8 DM-MM experiments
  uv run validation/deepmimic/compare_ref.py --category ADD-MM  # 8 ADD-MM experiments
  uv run validation/deepmimic/compare_ref.py --amp              # 8 AMP-LL experiments
  uv run validation/deepmimic/compare_ref.py --all --force-scenes   # recreate Unity scenes + tests
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
PROJECT_ROOT = Path(__file__).parent.parent.parent.resolve()
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

import mujoco
import numpy as np
import pandas as pd

from validation import evaluate_animation_fidelity_unity as fidelity
from validation.evaluate_animation_fidelity_unity import (
    _drop_metadata, _strip_prefix, compute_afi, compute_motionlife,
)

# Skeleton-agnostic joint suffix → Unity-style joint name.
# Actual MuJoCo body names use a prefix (MM., LL., etc.) that is detected
# at runtime from the loaded model.
_JOINT_SUFFIX_MAP = {
    'Hips': '_Hips',
    'LeftUpLeg': '_LeftUpperLeg',
    'LeftLeg': '_LeftLowerLeg',
    'LeftFoot': '_LeftFoot',
    'LeftToeBase': '_LeftToes',
    'RightUpLeg': '_RightUpperLeg',
    'RightLeg': '_RightLowerLeg',
    'RightFoot': '_RightFoot',
    'RightToeBase': '_RightToes',
    'Spine': '_Spine',
    'Spine1': '_Chest',
    'Spine2': '_UpperChest',
    'LeftShoulder': '_LeftShoulder',
    'LeftArm': '_LeftUpperArm',
    'LeftForeArm': '_LeftLowerArm',
    'LeftHand': '_LeftHand',
    'Neck': '_Neck',
    'Head': '_Head',
    'RightShoulder': '_RightShoulder',
    'RightArm': '_RightUpperArm',
    'RightForeArm': '_RightLowerArm',
    'RightHand': '_RightHand',
}


def _build_body_map(model: 'mujoco.MjModel') -> dict[str, str]:
    """Auto-detect skeleton prefix (MM., LL., etc.) and build body name map."""
    # Find the prefix by looking for the Hips body
    for i in range(model.nbody):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or ''
        if name.endswith('.Hips') and '_target' not in name:
            prefix = name.rsplit('.', 1)[0] + '.'
            return {f'{prefix}{suffix}': unity for suffix, unity in _JOINT_SUFFIX_MAP.items()}
    # Fallback: try without prefix
    return {suffix: unity for suffix, unity in _JOINT_SUFFIX_MAP.items()}

UNITY_PROJECT = PROJECT_ROOT / 'unity_physics_controller'
EXPORTS_DIR = UNITY_PROJECT / 'Exports'
ONNX_DIR = UNITY_PROJECT / 'Assets' / 'onnx'
RESULTS_DIR = PROJECT_ROOT / 'validation' / 'results'


# Latest best experiments per category (April 2026).
# DM-MM: DeepMimic on MM skeleton (March 26-27, cinert-free 100M steps)
# Import canonical experiment IDs from shared config (single source of truth)
from validation.experiments_config import EXPERIMENTS as _BEST_EXPERIMENTS


def discover_experiments(category: str) -> list[str]:
    """Return experiment paths for a category (e.g. 'DM-MM', 'ADD-LL').

    Also accepts legacy prefixes: 'DeepMimic' (= DM-LL) and 'AMP' (= AMP-LL).
    Skips None entries (missing motions in ADD categories).
    """
    legacy_map = {'DeepMimic': 'DM-LL', 'AMP': 'AMP-LL'}
    category = legacy_map.get(category, category)
    experiments = _BEST_EXPERIMENTS.get(category, [])
    return [f'logs/{e}' for e in experiments if e is not None]


def qpos_to_body_df(model: mujoco.MjModel, qpos_array: np.ndarray,
                     timestep: float) -> pd.DataFrame:
    """Run MuJoCo FK on a qpos trajectory, return DataFrame in Unity CSV format.

    Columns: counter_, time, phase, _pos_{Joint}_x/y/z, _rot_{Joint}_x/y/z/w
    for each joint found in the model. Skeleton prefix (MM., LL.) is
    auto-detected. Coordinate system swapped from MuJoCo Z-up to Unity Y-up.
    """
    data = mujoco.MjData(model)
    nq = model.nq

    body_map = _build_body_map(model)
    body_ids = {}
    for mj_name, unity_name in body_map.items():
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, mj_name)
        if bid >= 0:
            body_ids[unity_name] = bid

    rows = []
    for i in range(len(qpos_array)):
        data.qpos[:nq] = qpos_array[i, :nq]
        mujoco.mj_forward(model, data)

        row = {'counter_': i, 'time': i * timestep, 'phase': 0.0}
        for unity_name, bid in body_ids.items():
            pos = data.xpos[bid]
            quat = data.xquat[bid]  # (w,x,y,z)
            # MuJoCo Z-up → Unity Y-up: swap Y↔Z
            row[f'_pos{unity_name}_x'] = pos[0]
            row[f'_pos{unity_name}_y'] = pos[2]
            row[f'_pos{unity_name}_z'] = pos[1]
            row[f'_rot{unity_name}_x'] = quat[1]
            row[f'_rot{unity_name}_y'] = quat[3]
            row[f'_rot{unity_name}_z'] = quat[2]
            row[f'_rot{unity_name}_w'] = quat[0]
        rows.append(row)

    return pd.DataFrame(rows)


def load_ref_qpos(ref_csv_path: Path, nq: int,
                   ctrl_dt: float | None = None) -> np.ndarray:
    """Load reference motion CSV, optionally subsampled to ctrl_dt intervals.

    First 3 columns are frame/time/phase, then qpos/qvel. When ctrl_dt is
    provided, derives frame_duration from the CSV time column and keeps every
    nb_skip-th row (same logic as training in base.py).
    """
    raw = pd.read_csv(ref_csv_path)
    qpos = raw.iloc[:, 3:3 + nq].values.astype(np.float64)

    if ctrl_dt is not None and len(raw) >= 2:
        frame_duration = float(raw.iloc[1, 1] - raw.iloc[0, 1])
        nb_skip = round(ctrl_dt / frame_duration)
        if nb_skip > 1:
            raw_count = len(qpos)
            qpos = qpos[::nb_skip]
            print(f'  REF subsampled: {raw_count} raw frames (dt={frame_duration:.4f}s) '
                  f'-> {len(qpos)} frames (nb_skip={nb_skip}, ctrl_dt={ctrl_dt})')

    return qpos


def load_mjx_qpos(log_dir: Path | None) -> np.ndarray | None:
    """Load MJX representative_qpos from reference_metrics.json.

    Written by train_artichar_amp.py / train_artichar_ppo.py at the end of training
    (representative trajectory from a 1024-env MJX rollout). Same scale and
    ctrl_dt as CPU/Unity qpos.
    """
    if log_dir is None:
        return None
    candidate = log_dir / 'checkpoints' / 'reference_metrics.json'
    if not candidate.exists():
        # Paper runs keep only the MJX rollout, without the full log dir.
        candidate = PROJECT_ROOT / 'validation' / 'paper_data' / 'mjx_qpos' / f'{log_dir.name}.json'
    if not candidate.exists():
        return None
    d = json.loads(candidate.read_text())
    rep = d.get('representative_qpos')
    if not rep or 'qpos' not in rep:
        return None
    return np.array(rep['qpos'], dtype=np.float64)


def load_cpu_qpos(metrics_path: Path) -> tuple[np.ndarray, float]:
    """Load CPU assessment qpos trajectory from eval_cpu_metrics.json."""
    with open(metrics_path) as f:
        d = json.load(f)
    return np.array(d['qpos']['qpos'], dtype=np.float64), d['ctrl_dt']


def load_unity_qpos(experiment_name: str, ctrl_dt: float) -> np.ndarray | None:
    """Load Unity headless test qpos, subsampled to ctrl_dt intervals.

    Unity records every sim substep. We take the last qpos at each ctrl_dt boundary.
    """
    # Search for qpos file in Exports/ (new) then project root (legacy)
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
    unique_times, last_idx = np.unique(times, return_index=True)
    # np.unique returns first occurrence; we want last, so compute manually
    last_indices = []
    for i, t in enumerate(times):
        if i == len(times) - 1 or times[i + 1] != t:
            last_indices.append(i)
    last_indices = np.array(last_indices)
    unique_times = times[last_indices]

    # Pick frames at ctrl_dt intervals
    target_times = np.arange(0, unique_times[-1], ctrl_dt)
    selected = []
    for t_target in target_times:
        idx = np.argmin(np.abs(unique_times - t_target))
        selected.append(last_indices[idx])

    return qpos_all[selected]


def ensure_unity_pipeline(log_dir: Path, force: bool) -> None:
    """Run the Unity pipeline steps (ONNX export, scene creation, headless test).

    Reuses functions from run_validation_pipeline.py. When force=True, deletes
    existing scenes/qpos and regenerates metadata sidecars before recreating.
    """
    from validation.run_validation_pipeline import (
        step_export_onnx,
        step_create_scene,
        step_unity_headless_test,
    )
    experiment_name = log_dir.name

    print(f'\n  --- Unity pipeline for {experiment_name} ---')
    step_export_onnx(log_dir, experiment_name, force=force)
    step_create_scene(experiment_name, force=force)
    step_unity_headless_test(experiment_name, force=force, timeout=300)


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


def _load_experiment_config(experiment_name: str, log_dir: Path | None) -> dict:
    """Load config from log_dir (Hydra/metadata) or Assets/onnx/ metadata sidecar."""
    if log_dir is not None and log_dir.exists():
        from validation.eval_policy import load_config
        return load_config(log_dir)

    # Standalone: load from Assets/onnx/ metadata sidecar
    from validation.eval_policy import load_config_from_metadata
    for prefix in ('AMP', 'DeepMimic'):
        meta_path = ONNX_DIR / f'{prefix}-{experiment_name}_metadata.json'
        if meta_path.exists():
            return load_config_from_metadata(meta_path)
    raise FileNotFoundError(
        f'No config found for {experiment_name} (no log_dir and no metadata sidecar in Assets/onnx/)'
    )


def run_comparison(log_dir: Path, output_dir: Path | None = None) -> dict:
    """Run fidelity comparison for one experiment: REF vs CPU and REF vs Unity.

    log_dir can point to a non-existent directory — the function will find
    config from Assets/onnx/ metadata and CPU metrics from validation/results/.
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

    if output_dir is None:
        output_dir = PROJECT_ROOT / 'validation' / 'deepmimic' / 'results' / experiment_name
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f'\n{"=" * 70}')
    print(f'  DeepMimic Fidelity: {experiment_name}')
    print(f'  Motion: {motion_name}')
    print(f'{"=" * 70}')

    model = mujoco.MjModel.from_xml_path(str(mjcf_path))
    nq = model.nq

    # Load trajectories (subsample ref to ctrl_dt, matching CPU/Unity frame rate)
    ref_qpos = load_ref_qpos(ref_csv_path, nq, ctrl_dt=ctrl_dt)
    print(f'  REF:   {ref_csv_path.name} ({len(ref_qpos)} frames at ctrl_dt={ctrl_dt})')

    metrics_path = _find_cpu_metrics(experiment_name, actual_log_dir)
    if metrics_path is None:
        print(f'  ERROR: eval_cpu_metrics.json not found. Run the validation pipeline first.')
        return {}
    cpu_qpos, _ = load_cpu_qpos(metrics_path)
    print(f'  CPU:   {len(cpu_qpos)} frames at ctrl_dt={ctrl_dt}')

    unity_qpos = load_unity_qpos(experiment_name, ctrl_dt)
    if unity_qpos is not None:
        print(f'  UNITY: {len(unity_qpos)} frames (subsampled to ctrl_dt={ctrl_dt})')
    else:
        print(f'  UNITY: not found')

    mjx_qpos = load_mjx_qpos(actual_log_dir)
    if mjx_qpos is not None:
        print(f'  MJX:   {len(mjx_qpos)} frames at ctrl_dt={ctrl_dt}')
    else:
        print(f'  MJX:   not found')

    # Determine common frame count
    n_frames = min(len(ref_qpos), len(cpu_qpos))
    if unity_qpos is not None:
        n_frames = min(n_frames, len(unity_qpos))
    if mjx_qpos is not None:
        n_frames = min(n_frames, len(mjx_qpos))
    ref_qpos = ref_qpos[:n_frames]
    cpu_qpos = cpu_qpos[:n_frames]

    # FK → world-space CSVs
    print('  FK on REF...')
    ref_df = qpos_to_body_df(model, ref_qpos, ctrl_dt)
    print('  FK on CPU...')
    cpu_df = qpos_to_body_df(model, cpu_qpos, ctrl_dt)

    ref_csv_out = output_dir / f'{motion_name}_REF.csv'
    cpu_csv_out = output_dir / f'{motion_name}_CPU.csv'
    ref_df.to_csv(ref_csv_out, index=False)
    cpu_df.to_csv(cpu_csv_out, index=False)

    unity_csv_out = None
    if unity_qpos is not None:
        unity_qpos = unity_qpos[:n_frames]
        print('  FK on UNITY...')
        unity_df = qpos_to_body_df(model, unity_qpos, ctrl_dt)
        unity_csv_out = output_dir / f'{motion_name}_UNITY.csv'
        unity_df.to_csv(unity_csv_out, index=False)

    mjx_csv_out = None
    if mjx_qpos is not None:
        mjx_qpos = mjx_qpos[:n_frames]
        print('  FK on MJX...')
        mjx_df = qpos_to_body_df(model, mjx_qpos, ctrl_dt)
        mjx_csv_out = output_dir / f'{motion_name}_MJX.csv'
        mjx_df.to_csv(mjx_csv_out, index=False)

    print(f'  CSVs saved to {output_dir.name}/')

    # Fidelity: CPU vs REF
    print(f'\n  --- CPU vs REF ---')
    cpu_out = output_dir / 'cpu'
    cpu_summary = fidelity.evaluate(str(ref_csv_out), str(cpu_csv_out), str(cpu_out))

    # Fidelity: Unity vs REF
    unity_summary = {}
    if unity_csv_out is not None:
        print(f'\n  --- UNITY vs REF ---')
        unity_out = output_dir / 'unity'
        unity_summary = fidelity.evaluate(
            str(ref_csv_out), str(unity_csv_out), str(unity_out),
        )

    # Fidelity: MJX vs REF (training-time rollout, same engine as training)
    mjx_summary = {}
    if mjx_csv_out is not None:
        print(f'\n  --- MJX vs REF ---')
        mjx_out = output_dir / 'mjx'
        mjx_summary = fidelity.evaluate(
            str(ref_csv_out), str(mjx_csv_out), str(mjx_out),
        )

    # Combined metrics JSON
    combined = {
        'experiment': experiment_name,
        'motion': motion_name,
        'n_frames': n_frames,
        'ctrl_dt': ctrl_dt,
        'mjx': mjx_summary if mjx_summary else None,
        'cpu': cpu_summary,
        'unity': unity_summary if unity_summary else None,
    }
    metrics_out = output_dir / 'fidelity_metrics.json'
    with open(metrics_out, 'w') as f:
        json.dump(combined, f, indent=2)
    print(f'\n  Metrics: {metrics_out}')

    return combined


def run_all(experiments: list[str], output_base: Path | None = None,
            force_scenes: bool = False) -> list[dict]:
    """Run comparison for multiple experiments, print summary table."""
    results = []
    for exp_path in experiments:
        log_dir = PROJECT_ROOT / exp_path
        if force_scenes and not log_dir.exists():
            print(f'WARNING: {log_dir} not found, skipping force-scenes')
            continue
        if force_scenes:
            ensure_unity_pipeline(log_dir, force=True)
        out = output_base / log_dir.name if output_base else None
        try:
            combined = run_comparison(log_dir, out)
        except Exception as e:
            print(f'WARNING: {log_dir.name} failed: {e}')
            continue
        if combined:
            results.append(combined)

    if not results:
        return results

    # Summary table
    print(f'\n\n{"=" * 100}')
    print(f'  DeepMimic Fidelity Summary ({len(results)} experiments)')
    print(f'{"=" * 100}')
    header = (f'{"Motion":<25} {"":>5} {"RotDist":>8} {"PosDist":>8} {"NPSS":>8} '
              f'{"Jitter":>8} {"AFI":>8} {"AFI_vel":>8} {"AFI_acc":>8} {"AFI_ee":>8} {"EE_diff":>8}')
    print(header)
    print('-' * 110)
    for r in results:
        motion = r.get('motion', '?')[:25]
        for source, label in [('mjx', 'MJX'), ('cpu', 'CPU'), ('unity', 'UNITY')]:
            s = r.get(source)
            if not s:
                continue
            rot = s.get('rotation_distance', 0)
            pos = s.get('position_distance', 0)
            npss = s.get('npss', 0)
            jitter = s.get('smooth_jitter', 0)
            afi = s.get('afi', 0)
            afi_v = s.get('afi_vel', 0)
            afi_a = s.get('afi_acc', 0)
            afi_e = s.get('afi_ee', 0)
            ee = s.get('ee_distance_diff_mean', 0)
            print(f'{motion:<25} {label:>5} {rot:>8.4f} {pos:>8.4f} '
                  f'{npss:>8.4f} {jitter:>8.4f} {afi:>8.4f} {afi_v:>8.4f} {afi_a:>8.4f} {afi_e:>8.4f} {ee:>8.4f}')
    print(f'{"=" * 110}')

    return results


_AFI_RECOMPUTE_KEYS = (
    # AFI7 (current): root, joints, ee, microvel, chain_lag, jitter, overlap +
    # the geomean.
    'afi', 'afi_arith', 'afi_vel_root', 'afi_vel_joints', 'afi_ee_vel',
    'afi_microvel', 'afi_chain_lag', 'afi_jitter', 'afi_overlap',
    # Migration tracking — the previous 5-mean (afi5) and 3-mean (afi_v3):
    'afi5', 'afi_v3',
    # Legacy AFI variants (afi_old_*):
    'afi_old', 'afi_old_vel_joints',
    'afi_old_ee', 'afi_old_ee_centered',
    'afi_old_acc_root', 'afi_old_acc_joints', 'afi_old_with_acc',
    # Back-compat aliases for figures that still use the short names:
    'afi_vel', 'afi_acc', 'afi_ee', 'afi_with_acc',
)

_MOTIONLIFE_RECOMPUTE_KEYS = (
    'motionlife', 'motionlife_kernel', 'motionlife_lag_seconds',
    'ml_pattern', 'ml_rhythm', 'ml_contact', 'ml_foot_slip',
    'ml_ee_position', 'ml_ee_orientation',
    'ml_overlap_followthrough', 'ml_anti_jitter',
)


def _recompute_afi_fields(exp_dir: Path) -> bool:
    """Recompute AFI fields in an existing fidelity_metrics.json.

    Uses the cached REF/CPU/UNITY/MJX CSVs already in the result dir — no
    retraining or re-running of the full fidelity pipeline needed. Only the
    AFI family is rewritten; all other metrics are kept. Stale per-dim AFI
    caches (afi_48d.json, afi_56d.json) are deleted so the cross-correlation
    heatmap regenerates at the new signal size.
    """
    metrics_path = exp_dir / 'fidelity_metrics.json'
    if not metrics_path.exists():
        return False
    ref_csv = next((p for p in exp_dir.glob('*_REF.csv')), None)
    cpu_csv = next((p for p in exp_dir.glob('*_CPU.csv')), None)
    unity_csv = next((p for p in exp_dir.glob('*_UNITY.csv')), None)
    mjx_csv = next((p for p in exp_dir.glob('*_MJX.csv')), None)
    if ref_csv is None or cpu_csv is None:
        return False

    def _load(path):
        raw = pd.read_csv(path)
        df, dt = _drop_metadata(raw)
        return _strip_prefix(df), dt

    combined = json.loads(metrics_path.read_text())
    ref_df, dt = _load(ref_csv)
    cpu_df, _ = _load(cpu_csv)

    cpu_afi = compute_afi(ref_df, cpu_df, dt)
    cpu_ml = compute_motionlife(ref_df, cpu_df, dt)
    cpu_block = combined.get('cpu') or {}
    cpu_block.update({k: cpu_afi[k] for k in _AFI_RECOMPUTE_KEYS})
    cpu_block.update({k: cpu_ml[k] for k in _MOTIONLIFE_RECOMPUTE_KEYS})
    combined['cpu'] = cpu_block

    if unity_csv is not None and combined.get('unity'):
        unity_df, _ = _load(unity_csv)
        unity_afi = compute_afi(ref_df, unity_df, dt)
        unity_ml = compute_motionlife(ref_df, unity_df, dt)
        unity_block = combined['unity']
        unity_block.update({k: unity_afi[k] for k in _AFI_RECOMPUTE_KEYS})
        unity_block.update({k: unity_ml[k] for k in _MOTIONLIFE_RECOMPUTE_KEYS})
        combined['unity'] = unity_block

    if mjx_csv is not None and combined.get('mjx'):
        mjx_df, _ = _load(mjx_csv)
        mjx_afi = compute_afi(ref_df, mjx_df, dt)
        mjx_ml = compute_motionlife(ref_df, mjx_df, dt)
        mjx_block = combined['mjx']
        mjx_block.update({k: mjx_afi[k] for k in _AFI_RECOMPUTE_KEYS})
        mjx_block.update({k: mjx_ml[k] for k in _MOTIONLIFE_RECOMPUTE_KEYS})
        combined['mjx'] = mjx_block

    metrics_path.write_text(json.dumps(combined, indent=2))

    for stale_name in ('afi_48d.json', 'afi_56d.json', 'afi_45d.json'):
        stale = exp_dir / stale_name
        if stale.exists():
            stale.unlink()  # force regeneration at the new signal size
    return True


def _regen_afi_figures() -> None:
    """Regenerate AFI-driven aggregate figures so they stay in sync with the
    just-rewritten ``fidelity_metrics.json`` files. Failures are logged and
    swallowed — metric recompute always succeeds even if plotting breaks."""
    try:
        from validation.generate_paper_figures import (
            _load_all_corr, fig3_phi, fig2b, fig2b_box,
            fig3_anim_fidelity_bar, fig3_box, OUTPUT_DIR, apply_style,
        )
    except Exception as e:
        print(f'  [figs] skipped (import failed: {e})')
        return
    apply_style()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f'\nRegenerating AFI figures in {OUTPUT_DIR}/')
    data = _load_all_corr()
    fig3_phi(data, OUTPUT_DIR / 'fig3_anim_fidelity.png')
    fig2b(data, OUTPUT_DIR / 'fig2b_anim_fidelity.png', metric='afi')
    fig2b_box(data, OUTPUT_DIR / 'fig2b_anim_fidelity_box.png', metric='afi')
    fig3_anim_fidelity_bar(data, OUTPUT_DIR / 'fig3_anim_fidelity_bar_afi.png',
                           metric='afi')
    fig3_box(data, OUTPUT_DIR / 'fig3_anim_fidelity_box_afi.png', metric='afi')
    afi_components = ('afi_vel_root', 'afi_vel_joints', 'afi_ee_vel',
                      'afi_microvel', 'afi_chain_lag')
    for sub in afi_components:
        fig2b(data, OUTPUT_DIR / f'fig2b_anim_fidelity_{sub}.png', metric=sub)
        fig2b_box(data, OUTPUT_DIR / f'fig2b_anim_fidelity_box_{sub}.png',
                  metric=sub)
        fig3_box(data, OUTPUT_DIR / f'fig3_anim_fidelity_box_{sub}.png',
                 metric=sub)
        fig3_anim_fidelity_bar(
            data, OUTPUT_DIR / f'fig3_anim_fidelity_bar_{sub}.png', metric=sub)


def recompute_afi_all(results_root: Path, regen_figures: bool = True) -> None:
    """Walk every result dir and recompute AFI fields from cached CSVs.

    When ``regen_figures`` is True (the default), the AFI-driven aggregate
    figures under ``validation/figures/`` are regenerated so they stay
    consistent with the freshly written metric values.
    """
    updated, skipped = 0, 0
    for exp_dir in sorted(p for p in results_root.iterdir() if p.is_dir()):
        if _recompute_afi_fields(exp_dir):
            updated += 1
            print(f'  [ok] {exp_dir.name}')
        else:
            skipped += 1
    print(f'\nUpdated {updated} fidelity_metrics.json files, skipped {skipped}.')
    if regen_figures and updated > 0:
        _regen_afi_figures()


def main():
    parser = argparse.ArgumentParser(
        description='Compare DeepMimic policy vs reference: REF, CPU, Unity CSVs + fidelity plots',
    )
    parser.add_argument('log_dir', nargs='?', type=Path,
                        help='Single experiment log directory')
    parser.add_argument('--all', action='store_true',
                        help='Run all best experiments (6 categories × 8 styles)')
    parser.add_argument('--category', choices=list(_BEST_EXPERIMENTS.keys()),
                        help='Run all experiments for a single category')
    parser.add_argument('--amp', action='store_true',
                        help='Run AMP-LL experiments (legacy alias for --category AMP-LL)')
    parser.add_argument('--dm', action='store_true',
                        help='Run DM-LL experiments (legacy alias for --category DM-LL)')
    parser.add_argument('--force-scenes', action='store_true',
                        help='Force-recreate Unity scenes and re-run headless tests')
    parser.add_argument('--output-dir', type=Path, default=None,
                        help='Output directory for plots and metrics')
    args = parser.parse_args()

    out = args.output_dir or (PROJECT_ROOT / 'validation' / 'deepmimic' / 'results')

    aggregate_run = False
    if args.all:
        for cat in _BEST_EXPERIMENTS:
            print(f'\n{"=" * 60}\n  {cat}\n{"=" * 60}')
            experiments = discover_experiments(cat)
            run_all(experiments, out, force_scenes=args.force_scenes)
        aggregate_run = True
    elif args.category:
        experiments = discover_experiments(args.category)
        run_all(experiments, out, force_scenes=args.force_scenes)
        aggregate_run = True
    elif args.amp:
        experiments = discover_experiments('AMP-LL')
        run_all(experiments, out, force_scenes=args.force_scenes)
        aggregate_run = True
    elif args.dm:
        experiments = discover_experiments('DM-LL')
        run_all(experiments, out, force_scenes=args.force_scenes)
        aggregate_run = True
    elif args.log_dir:
        if args.force_scenes:
            ensure_unity_pipeline(args.log_dir.resolve(), force=True)
        run_comparison(args.log_dir, args.output_dir)
    else:
        print(f'No target given — recomputing AFI fields from cached CSVs in {out}')
        recompute_afi_all(out)

    # Keep AFI-driven aggregate figures consistent with the freshly written
    # fidelity_metrics.json files. Skipped for the single-experiment path
    # since one row doesn't justify the aggregate refresh cost.
    if aggregate_run:
        _regen_afi_figures()


if __name__ == '__main__':
    main()
