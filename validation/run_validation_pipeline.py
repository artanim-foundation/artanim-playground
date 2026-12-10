#!/usr/bin/env python3
"""Full validation pipeline: trained checkpoint → ONNX → CPU assessment → Unity scene → headless test → report.

Orchestrates the 5-step validation flow with smart caching (skips steps whose output
already exists, --force to re-run everything). Each step invokes the appropriate script
or Unity batch mode command.

Steps:
  1. Export ONNX         → Assets/onnx/*.onnx + *_metadata.json (calls export_amp_onnx.py)
  2. CPU assessment      → checkpoints/eval_cpu_metrics.json (calls eval_policy.py)
  3. Create Unity scene  → Assets/Scenes/*.unity (Unity batch: CreateScenesFromMjcf.cs)
  4. Unity headless test → Exports/test_qpos_*.json (Unity batch: TestAMPMotion.cs)
  5. Validation report   → checkpoints/validation_report.json (calls validate_unity_metrics.py)

Also builds the _metadata.json sidecar for Unity scene creation, including mjcf_file,
ref_qpos, ref_qvel, keyframes, and control parameters extracted from the Hydra config.

Usage:
  uv run validation/run_validation_pipeline.py logs/{experiment}
  uv run validation/run_validation_pipeline.py logs/{experiment} --force
  uv run validation/run_validation_pipeline.py logs/{experiment} --skip-unity
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

from validation import find_unity_editor

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
UNITY_PROJECT = PROJECT_ROOT / 'unity_physics_controller'
EXPORTS_DIR = UNITY_PROJECT / 'Exports'
ONNX_DIR = UNITY_PROJECT / 'Assets' / 'onnx'
SCENES_DIR = UNITY_PROJECT / 'Assets' / 'Scenes'


# ---------------------------------------------------------------------------
# Experiment discovery from Assets/onnx/
# ---------------------------------------------------------------------------

RESULTS_DIR = PROJECT_ROOT / 'validation' / 'results'


def discover_experiments(prefix: str | None = None) -> list[dict]:
    """Scan Assets/onnx/ for pipeline-named ONNX models (AMP-*.onnx, DeepMimic-*.onnx).

    Returns list of dicts with 'experiment', 'onnx_path', 'metadata_path', 'prefix'.
    When prefix is given ('AMP' or 'DeepMimic'), filters to that type only.
    """
    if not ONNX_DIR.exists():
        return []
    prefixes = [prefix] if prefix else ['AMP', 'DeepMimic']
    experiments = []
    for pfx in prefixes:
        for onnx_path in sorted(ONNX_DIR.glob(f'{pfx}-*.onnx')):
            meta_path = onnx_path.with_name(onnx_path.stem + '_metadata.json')
            if not meta_path.exists():
                continue
            # Experiment name: strip the prefix ("AMP-" or "DeepMimic-")
            experiment = onnx_path.stem[len(pfx) + 1:]
            # Skip test/dummy entries
            if 'test-pipeline' in experiment:
                continue
            experiments.append({
                'experiment': experiment,
                'onnx_path': onnx_path,
                'metadata_path': meta_path,
                'prefix': pfx,
            })
    return experiments


def _experiment_results_dir(experiment_name: str) -> Path:
    """Results directory for a standalone experiment (no log_dir)."""
    return RESULTS_DIR / experiment_name


def _find_log_dir(experiment_name: str) -> Path | None:
    """Check if a training log_dir exists for this experiment."""
    log_dir = PROJECT_ROOT / 'logs' / experiment_name
    if log_dir.exists() and (log_dir / 'checkpoints').exists():
        return log_dir
    return None


# ---------------------------------------------------------------------------
# Step helpers
# ---------------------------------------------------------------------------

COMMANDS_JSON = PROJECT_ROOT / 'validation' / 'joystick_commands.json'


def _is_joystick_experiment(log_dir: Path | None = None, metadata_path: Path | None = None) -> bool:
    """Detect if experiment is a joystick policy from metadata or env name."""
    # Check metadata sidecar
    if metadata_path and metadata_path.exists():
        with open(metadata_path) as f:
            meta = json.load(f)
        if 'joystick' in meta.get('task_type', '').lower():
            return True
        if 'joystick' in meta.get('environment_name', '').lower():
            return True

    # Check Hydra config or training metadata in checkpoints
    if log_dir:
        for p in (log_dir / 'checkpoints').glob('*_metadata.json'):
            with open(p) as f:
                meta = json.load(f)
            if 'joystick' in meta.get('environment_name', '').lower():
                return True
            if 'joystick' in meta.get('task_type', '').lower():
                return True
            break
        # Check Hydra env_name
        for yaml_path in (log_dir / '.hydra' / 'config.yaml',
                          log_dir / 'checkpoints' / 'hydra_config.yaml'):
            if yaml_path.exists():
                env_name = _extract_yaml_value(yaml_path, 'env_name')
                if env_name and 'joystick' in env_name.lower():
                    return True
                break

    return False


def find_existing_onnx(experiment_name: str) -> Path | None:
    """Check if ONNX already exists in Assets/onnx/ for this experiment."""
    if not ONNX_DIR.exists():
        return None
    for p in sorted(ONNX_DIR.glob('*.onnx'), reverse=True):
        if experiment_name in p.stem:
            return p
    return None


def find_scene(experiment_name: str) -> Path | None:
    """Check if Unity scene exists for this experiment (AMP- or DeepMimic- prefix)."""
    for prefix in ('AMP-', 'DeepMimic-'):
        for p in SCENES_DIR.glob(f'{prefix}{experiment_name}.unity'):
            return p
    return None


def find_unity_qpos(experiment_name: str) -> Path | None:
    """Find test_qpos JSON for this experiment (AMP- or DeepMimic- prefix)."""
    for search_dir in (EXPORTS_DIR, UNITY_PROJECT):
        for prefix in ('AMP-', 'DeepMimic-'):
            for p in search_dir.glob(f'test_qpos_{prefix}{experiment_name}.json'):
                return p
    return None


def find_onnx_in_checkpoints(log_dir: Path) -> Path | None:
    """Check if ONNX already exists in checkpoints/ (from training-time export)."""
    ckpt_dir = log_dir / 'checkpoints'
    if ckpt_dir.exists():
        onnx_files = list(ckpt_dir.glob('*.onnx'))
        if onnx_files:
            return max(onnx_files, key=lambda p: p.stat().st_mtime)
    return None


def _extract_yaml_value(yaml_path: Path, key: str) -> str | None:
    """Extract the last occurrence of a key from a YAML file (line-based, no pyyaml needed)."""
    value = None
    for line in yaml_path.read_text().splitlines():
        stripped = line.strip()
        if stripped.startswith(f'{key}:'):
            val = stripped[len(key) + 1:].strip().strip("'\"")
            if val:
                value = val
    return value


def _detect_model_prefix(experiment_name: str, log_dir: Path | None = None) -> str:
    """AMP or DeepMimic prefix based on actual training method.

    Hydra config presence = trained with train_artichar_amp.py = AMP.
    No Hydra config = trained with train_artichar_ppo.py = DeepMimic.
    """
    if 'AMP' in experiment_name:
        return 'AMP'
    if log_dir is not None:
        hydra_cfg = log_dir / 'checkpoints' / 'hydra_config.yaml'
        if hydra_cfg.exists():
            return 'AMP'
    return 'DeepMimic'


def _parse_controller_cs(ckpt_dir: Path) -> dict:
    """Extract refQPos/refQVel arrays from the auto-generated Controller.cs in checkpoints/."""
    cs_files = list(ckpt_dir.glob('*_Controller.cs'))
    if not cs_files:
        return {}
    cs_text = cs_files[0].read_text()

    result = {}
    # Match: public double[] refQPos = new double[] { 0.000, 1.234, ... };
    for field in ('refQPos', 'refQVel'):
        pattern = rf'{field}\s*=\s*new\s+double\[\]\s*\{{([^}}]+)\}}'
        match = re.search(pattern, cs_text)
        if match:
            values = [v.strip().rstrip('f') for v in match.group(1).split(',') if v.strip()]
            result[field] = ', '.join(f'{float(v):.10f}' for v in values)
    return result


def _extract_ref_pose_from_csv(meta: dict, ckpt_dir: Path) -> None:
    """Fallback: read refQPos/refQVel from the reference motion CSV's first frame.

    Used for older checkpoints that don't have a Controller.cs with hardcoded values.
    The CSV path comes from the training metadata (DeepMimic runs) or env_config.json (AMP runs).
    """
    ref_csv_rel = meta.get('ref_data', '')
    env_cfg_path = ckpt_dir / 'env_config.json'
    if not ref_csv_rel and env_cfg_path.exists():
        with open(env_cfg_path) as f:
            ref_csv_rel = json.load(f).get('ref_data', '')
    if isinstance(ref_csv_rel, list):
        ref_csv_rel = ref_csv_rel[0] if ref_csv_rel else ''
    if not ref_csv_rel:
        return
    ref_csv = PROJECT_ROOT / ref_csv_rel
    if not ref_csv.exists():
        return

    import csv
    with open(ref_csv) as f:
        reader = csv.reader(f)
        rows = list(reader)

    # Skip header rows (non-numeric first column)
    data_rows = [r for r in rows if r and r[0].replace('.', '').replace('-', '').replace('e', '').isdigit()]
    if not data_rows:
        return

    nq = meta.get('nq', 54)
    nv = meta.get('nv', 53)
    values = [float(v) for v in data_rows[0]]

    # CSV columns: [frame, time, phase, qpos (nq), qvel (nv)]
    prefix_cols = 3
    if len(values) >= prefix_cols + nq + nv:
        qpos = values[prefix_cols:prefix_cols + nq]
        qvel = values[prefix_cols + nq:prefix_cols + nq + nv]
        # Zero out x/y position (walker placed at origin in scene)
        qpos[0] = 0.0
        qpos[1] = 0.0
        meta['ref_qpos'] = ', '.join(f'{v:.10f}' for v in qpos)
        meta['ref_qvel'] = ', '.join(f'{v:.10f}' for v in qvel)
        meta.setdefault('ref_nb_keyframes', len(data_rows))


def _compute_keyframes_from_config(meta: dict, log_dir: Path) -> None:
    """Compute ref_nb_keyframes from the reference CSV and ctrl_dt.

    For multi-motion AMP, the training metadata's nb_ref_data is the number of clips,
    not keyframes. We must compute the actual subsampled frame count from the CSV.
    """
    from validation.metrics import compute_ref_nb_keyframes

    ctrl_dt = meta.get('ctrl_dt') or 0.024

    # Try ref_data from meta directly (training-time metadata already has the path)
    ref_from_meta = meta.get('ref_data', '')
    if isinstance(ref_from_meta, list):
        ref_from_meta = ref_from_meta[0] if ref_from_meta else ''
    if ref_from_meta:
        csv_path = PROJECT_ROOT / ref_from_meta
        if csv_path.exists():
            meta['ref_nb_keyframes'] = compute_ref_nb_keyframes(csv_path, ctrl_dt)
            return

    # Find reference CSV path from config YAML (Hydra or DeepMimic)
    for hydra_path in (log_dir / '.hydra' / 'config.yaml',
                       log_dir / 'checkpoints' / 'hydra_config.yaml',
                       log_dir / 'config.yaml'):
        if not hydra_path.exists():
            continue
        ref_data = _extract_yaml_value(hydra_path, 'ref_data')
        if ref_data and not ref_data.startswith('['):
            csv_path = PROJECT_ROOT / ref_data
            if csv_path.exists():
                meta['ref_nb_keyframes'] = compute_ref_nb_keyframes(csv_path, ctrl_dt)
                return
        # Multi-motion: ref_data is a YAML list — parse first entry
        if ref_data and ref_data.startswith('['):
            first = ref_data.strip('[]').split(',')[0].strip().strip("'\"")
            csv_path = PROJECT_ROOT / first
            if csv_path.exists():
                meta['ref_nb_keyframes'] = compute_ref_nb_keyframes(csv_path, ctrl_dt)
                return
        break

    # Fallback from env_config.json
    env_cfg_path = log_dir / 'checkpoints' / 'env_config.json'
    if env_cfg_path.exists():
        with open(env_cfg_path) as f:
            env_cfg = json.load(f)
        ref_csv_rel = env_cfg.get('ref_data', '')
        if isinstance(ref_csv_rel, list):
            ref_csv_rel = ref_csv_rel[0] if ref_csv_rel else ''
        if ref_csv_rel:
            csv_path = PROJECT_ROOT / ref_csv_rel
            if csv_path.exists():
                meta['ref_nb_keyframes'] = compute_ref_nb_keyframes(csv_path, ctrl_dt)
                return


def _build_metadata_sidecar(log_dir: Path, experiment_name: str) -> dict:
    """Build a complete metadata dict for the ONNX sidecar from checkpoint sources.

    Reads training-time metadata JSON, env_config.json, and Controller.cs to produce
    a sidecar with all fields CreateScenesFromMjcf.cs needs — including refQPos/refQVel.
    """
    ckpt_dir = log_dir / 'checkpoints'
    prefix = _detect_model_prefix(experiment_name, log_dir)
    is_deepmimic = prefix == 'DeepMimic'

    # Start with training-time metadata if available
    meta = {}
    for pattern in ('*_metadata.json',):
        for p in ckpt_dir.glob(pattern):
            with open(p) as f:
                meta = json.load(f)
            break

    # Enrich from env_config.json
    env_cfg_path = ckpt_dir / 'env_config.json'
    if env_cfg_path.exists():
        with open(env_cfg_path) as f:
            env_cfg = json.load(f)
        if 'model_dimensions' not in meta and 'model_dimensions' in env_cfg:
            meta['model_dimensions'] = env_cfg['model_dimensions']

    # Detect joystick from env name in Hydra config
    is_joystick = False
    for yaml_path in (log_dir / '.hydra' / 'config.yaml', ckpt_dir / 'hydra_config.yaml'):
        if yaml_path.exists():
            env_name = _extract_yaml_value(yaml_path, 'env_name')
            if env_name and 'joystick' in env_name.lower():
                is_joystick = True
            break

    # Derive control_every_n_frames from ctrl_dt/sim_dt when available — the
    # hardcoded fallback (3 for AMP, 4 for DM) only matches conventional configs
    # (AMP at ctrl_dt=0.024, DM at ctrl_dt=0.032). Computing it ensures the Unity
    # policy runs at the same rate it was trained for.
    ctrl_dt = meta.get('ctrl_dt')
    sim_dt = meta.get('sim_dt')
    if isinstance(ctrl_dt, (int, float)) and isinstance(sim_dt, (int, float)) and sim_dt > 0:
        meta['control_every_n_frames'] = int(round(ctrl_dt / sim_dt))

    # DeepMimic: use correct Unity settings (different from training config)
    if is_deepmimic:
        meta['training_type'] = 'deepmimic'
        meta['task_type'] = 'deepmimic_imitation'
        meta.setdefault('control_every_n_frames', 4)
        meta['action_scale'] = 1.0
    else:
        meta.setdefault('training_type', 'amp')
        meta.setdefault('control_every_n_frames', 3)
        meta.setdefault('action_scale', 0.6)

    if is_joystick:
        meta['task_type'] = 'joystick'

    meta['experiment'] = experiment_name
    meta.setdefault('environment_name', 'ArticharDeepMimicImitationFlatTerrain' if is_deepmimic
                     else 'ArticharAMPImitationFlatTerrain')

    # Keyframes: convert training-time key (nb_ref_data) to Unity key (ref_nb_keyframes)
    if 'ref_nb_keyframes' not in meta and 'nb_ref_data' in meta:
        meta['ref_nb_keyframes'] = int(meta['nb_ref_data'])
    meta.pop('nb_ref_data', None)
    if 'ref_nb_keyframes' not in meta:
        _compute_keyframes_from_config(meta, log_dir)

    # Model dimensions
    dims = meta.get('model_dimensions', {})
    meta.setdefault('nq', dims.get('nq', 54))
    meta.setdefault('nv', dims.get('nv', 53))
    meta.setdefault('nu', dims.get('nu', 47))

    meta.setdefault('observed_bodies_names', meta.get('end_effector_bodies_names', [
        'MM.Hips', 'MM.Head', 'MM.RightHand', 'MM.LeftHand',
        'MM.RightFoot', 'MM.LeftFoot',
    ]))

    # Extract refQPos/refQVel: try Controller.cs first, fall back to reference CSV
    cs_data = _parse_controller_cs(ckpt_dir)
    if 'refQPos' in cs_data:
        meta['ref_qpos'] = cs_data['refQPos']
        meta['ref_qvel'] = cs_data.get('refQVel', '')
    else:
        _extract_ref_pose_from_csv(meta, ckpt_dir)

    # Ensure mjcf_file is present — source from Hydra config if not in training metadata
    if 'mjcf_file' not in meta:
        for hydra_path in (log_dir / '.hydra' / 'config.yaml',
                           ckpt_dir / 'hydra_config.yaml'):
            if hydra_path.exists():
                mjcf = _extract_yaml_value(hydra_path, 'mjcf_file')
                if mjcf:
                    meta['mjcf_file'] = mjcf
                break
    dm_cfg_path = ckpt_dir / 'config.json'  # DeepMimic trainer output
    if 'mjcf_file' not in meta and dm_cfg_path.exists():
        with open(dm_cfg_path) as f:
            mjcf = json.load(f).get('mjcf_file')
        if mjcf:
            meta['mjcf_file'] = mjcf

    # Compute default_pose from the MJCF A-pose keyframe (eliminates reliance
    # on hardcoded DEFAULT_POSE in CreateScenesFromMjcf.cs)
    if 'default_pose' not in meta and 'mjcf_file' in meta:
        try:
            import mujoco
            from validation.eval_policy import get_default_pose_euler
            mjcf_path = PROJECT_ROOT / meta['mjcf_file']
            if mjcf_path.exists():
                model = mujoco.MjModel.from_xml_path(str(mjcf_path))
                euler = get_default_pose_euler(model)
                # default_pose is ctrl offset: euler[7:] (skip freejoint)
                meta['default_pose'] = ', '.join(f'{v:.10f}' for v in euler[7:])
        except Exception:
            pass  # Non-critical — Unity falls back to hardcoded DEFAULT_POSE

    # Clean up fields that CreateScenesFromMjcf.cs doesn't use or that conflict with explicit values
    meta.pop('model_dimensions', None)
    meta.pop('observation_params', None)
    meta.pop('n_substeps', None)  # Would override control_every_n_frames in C# parser

    return meta


def _copy_onnx_to_assets(src: Path, experiment_name: str, log_dir: Path) -> Path:
    """Copy training-time ONNX to Assets/onnx/ with pipeline-compatible naming.

    Also writes a _metadata.json sidecar with correct settings (refQPos/refQVel/keyframes)
    so CreateScenesFromMjcf.cs can configure the controller properly.
    """
    ONNX_DIR.mkdir(parents=True, exist_ok=True)
    prefix = _detect_model_prefix(experiment_name, log_dir)
    dest = ONNX_DIR / f'{prefix}-{experiment_name}.onnx'
    if not dest.exists():
        shutil.copy2(src, dest)

    # Always (re)write the metadata sidecar from checkpoint sources
    meta = _build_metadata_sidecar(log_dir, experiment_name)
    meta_dest = dest.with_name(dest.stem + '_metadata.json')
    with open(meta_dest, 'w') as f:
        json.dump(meta, f, indent=2)

    return dest


def _ensure_metadata_sidecar(onnx_path: Path, log_dir: Path, experiment_name: str) -> None:
    """Write/overwrite the metadata JSON sidecar alongside an ONNX in Assets/onnx/."""
    meta = _build_metadata_sidecar(log_dir, experiment_name)
    meta_dest = onnx_path.with_name(onnx_path.stem + '_metadata.json')
    with open(meta_dest, 'w') as f:
        json.dump(meta, f, indent=2)
    print(f"  [meta] {meta_dest.name}")


def step_export_onnx(log_dir: Path, experiment_name: str, force: bool) -> Path:
    """Step 1: Ensure ONNX is available in Assets/onnx/.

    ONNX should already be exported by training (both DeepMimic and AMP).
    This step copies from checkpoints/ to Assets/onnx/ if needed.
    Also writes/updates the metadata JSON sidecar with correct settings.
    """
    existing = find_existing_onnx(experiment_name)
    if existing and not force:
        print(f"  [skip] ONNX exists: {existing.name}")
        return existing

    # Copy training-time ONNX from checkpoints/ to Assets/onnx/
    ckpt_onnx = find_onnx_in_checkpoints(log_dir)
    if ckpt_onnx:
        dest = _copy_onnx_to_assets(ckpt_onnx, experiment_name, log_dir)
        print(f"  [copy] {ckpt_onnx.name} -> Assets/onnx/{dest.name}")
        return dest

    # Fallback: use existing in Assets/onnx/ even with --force
    if existing:
        # Still regenerate the metadata sidecar
        _ensure_metadata_sidecar(existing, log_dir, experiment_name)
        print(f"  [ok] ONNX in Assets/onnx/: {existing.name}")
        return existing

    print(f"  [FAIL] No ONNX found -- was training completed?")
    sys.exit(1)


def step_cpu_assessment(
    log_dir: Path | None,
    duration: float,
    force: bool,
    onnx_path: Path | None = None,
    metadata_path: Path | None = None,
    output_dir: Path | None = None,
    commands_path: Path | None = None,
) -> Path:
    """Step 2: MuJoCo CPU + onnxruntime assessment.

    Runs from log_dir (original mode) or from explicit onnx_path + metadata_path
    (standalone mode for experiments without local training logs).
    For joystick models, pass commands_path for the command schedule.
    """
    if output_dir is not None:
        metrics_path = output_dir / 'eval_cpu_metrics.json'
    elif log_dir is not None:
        metrics_path = log_dir / 'checkpoints' / 'eval_cpu_metrics.json'
    else:
        raise ValueError("Either log_dir or output_dir must be provided")

    if metrics_path.exists() and not force:
        print(f"  [skip] CPU metrics exist: {metrics_path.name}")
        return metrics_path

    print(f"  [run] CPU assessment ({duration}s)...")
    # Build command: standalone mode or log_dir mode
    cmd = [sys.executable, str(PROJECT_ROOT / 'validation' / 'eval_policy.py')]
    if onnx_path and metadata_path:
        cmd += ['--onnx', str(onnx_path), '--metadata', str(metadata_path)]
    elif log_dir:
        cmd.append(str(log_dir))
    if output_dir:
        cmd += ['--output-dir', str(output_dir)]
    cmd += ['--duration', str(duration)]
    if commands_path:
        cmd += ['--commands', str(commands_path)]

    result = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  [FAIL] CPU assessment failed:\n{result.stderr[-2000:]}")
        sys.exit(1)
    print(f"  [done] {metrics_path.name}")
    return metrics_path


def step_create_scene(experiment_name: str, force: bool) -> Path | None:
    """Step 3: Create Unity scene via batch mode."""
    existing = find_scene(experiment_name)
    if existing and not force:
        print(f"  [skip] Scene exists: {existing.name}")
        return existing

    # Force mode: delete existing scene so Unity's C# code recreates it
    if existing and force:
        existing.unlink()
        meta_file = Path(str(existing) + '.meta')
        if meta_file.exists():
            meta_file.unlink()
        print(f"  [force] Deleted existing scene: {existing.name}")

    unity_path = find_unity_editor()
    if not unity_path:
        print("  [skip] Unity editor not found, skipping scene creation")
        return None

    print(f"  [run] Creating Unity scene for '{experiment_name}' (batch mode)...")
    log_file = UNITY_PROJECT / 'pipeline_create_scene.log'
    result = subprocess.run(
        [unity_path, '-batchmode', '-nographics',
         '-projectPath', str(UNITY_PROJECT),
         '-executeMethod', 'CreateScenesFromMjcf.CreateAllScenesBatch',
         '--create-scene', experiment_name,
         '-logFile', str(log_file), '-quit'],
        timeout=300, capture_output=True, text=True,
    )
    if result.returncode != 0:
        print(f"  [FAIL] Scene creation failed (exit {result.returncode}), see {log_file}")
        return None

    scene = find_scene(experiment_name)
    if scene:
        print(f"  [done] {scene.name}")
    else:
        print("  [warn] Scene not found after creation (may be a naming mismatch)")
    return scene


def step_unity_headless_test(experiment_name: str, force: bool, timeout: int) -> Path | None:
    """Step 4: Run Unity headless test to produce qpos trajectory."""
    existing = find_unity_qpos(experiment_name)
    if existing and not force:
        print(f"  [skip] Unity qpos exists: {existing.name}")
        return existing

    unity_path = find_unity_editor()
    if not unity_path:
        print("  [skip] Unity editor not found, skipping headless test")
        return None

    print(f"  [run] Unity headless test (timeout={timeout}s)...")
    log_file = UNITY_PROJECT / 'pipeline_test.log'
    try:
        result = subprocess.run(
            [unity_path, '-batchmode', '-nographics',
             '-projectPath', str(UNITY_PROJECT),
             '-executeMethod', 'TestAMPMotion.RunHeadlessTest',
             '--test-scene', experiment_name,
             '-logFile', str(log_file)],
            timeout=timeout, capture_output=True, text=True,
        )
        if result.returncode != 0:
            print(f"  [warn] Unity exited with code {result.returncode} (some scenes may have failed)")
    except subprocess.TimeoutExpired:
        print(f"  [warn] Unity timed out after {timeout}s -- try --unity-timeout <seconds>")

    qpos_path = find_unity_qpos(experiment_name)
    if qpos_path:
        print(f"  [done] {qpos_path.name}")
    else:
        print(f"  [warn] No qpos file found for {experiment_name}")
    return qpos_path


def step_copy_commands_to_exports(commands_path: Path) -> None:
    """Copy joystick_commands.json to Unity Exports/ so TestAMPMotion.cs can find it."""
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    dest = EXPORTS_DIR / 'joystick_commands.json'
    shutil.copy2(commands_path, dest)
    print(f"  [copy] {commands_path.name} -> Exports/{dest.name}")


def step_validation_report(
    log_dir: Path | None,
    skip_unity_compute: bool,
    is_joystick: bool = False,
    commands_path: Path | None = None,
) -> int:
    """Step 5: Generate validation report.

    For joystick experiments, uses validate_joystick.py (CPU vs Unity tracking comparison).
    For DeepMimic/AMP, uses validate_unity_metrics.py (three-way MJX/CPU/Unity comparison).
    """
    if log_dir is None:
        print("  [skip] No log_dir -- standalone mode, skipping report")
        return 0

    if is_joystick:
        print("  [run] Generating joystick validation report...")
        cmd = [sys.executable, str(PROJECT_ROOT / 'validation' / 'validate_joystick.py'), str(log_dir)]
        if commands_path:
            cmd += ['--commands', str(commands_path)]
        result = subprocess.run(cmd, cwd=PROJECT_ROOT)
        return result.returncode

    print("  [run] Generating validation report...")
    cmd = [sys.executable, str(PROJECT_ROOT / 'validation' / 'validate_unity_metrics.py'), str(log_dir)]
    if skip_unity_compute:
        cmd.append('--skip-unity-compute')

    result = subprocess.run(cmd, cwd=PROJECT_ROOT)
    return result.returncode


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_pipeline(
    log_dir: Path,
    duration: float = 10.0,
    force: bool = False,
    skip_unity: bool = False,
    unity_timeout: int = 300,
) -> int:
    """Run the full validation pipeline from a training log directory. Returns exit code (0=pass)."""
    log_dir = log_dir.resolve()
    if not log_dir.exists():
        print(f"ERROR: Log directory not found: {log_dir}")
        return 1

    experiment_name = log_dir.name
    ckpt_dir = log_dir / 'checkpoints'
    if not ckpt_dir.exists():
        print(f"ERROR: No checkpoints/ in {log_dir}")
        return 1

    is_joystick = _is_joystick_experiment(log_dir=log_dir)
    commands_path = COMMANDS_JSON if is_joystick else None

    print(f"\n{'=' * 70}")
    print(f"  Validation Pipeline: {experiment_name}")
    if is_joystick:
        print(f"  Mode: Joystick (command schedule: {COMMANDS_JSON.name})")
    print(f"{'=' * 70}\n")

    # Step 1: ONNX export
    print("Step 1/5: ONNX Export")
    step_export_onnx(log_dir, experiment_name, force)

    # Step 2: CPU assessment
    print("\nStep 2/5: CPU Assessment")
    step_cpu_assessment(log_dir, duration, force, commands_path=commands_path)

    if not skip_unity:
        # For joystick: copy command schedule to Exports/ before Unity test
        if is_joystick and COMMANDS_JSON.exists():
            step_copy_commands_to_exports(COMMANDS_JSON)

        # Step 3: Scene creation
        print("\nStep 3/5: Unity Scene Creation")
        step_create_scene(experiment_name, force)

        # Step 4: Headless test
        print("\nStep 4/5: Unity Headless Test")
        step_unity_headless_test(experiment_name, force, unity_timeout)
    else:
        print("\nStep 3/5: Unity Scene Creation [skipped --skip-unity]")
        print("Step 4/5: Unity Headless Test [skipped --skip-unity]")

    # Step 5: Validation report
    print("\nStep 5/5: Validation Report")
    skip_compute = skip_unity or find_unity_qpos(experiment_name) is None
    exit_code = step_validation_report(
        log_dir, skip_unity_compute=skip_compute,
        is_joystick=is_joystick, commands_path=commands_path,
    )

    print(f"\n{'=' * 70}")
    print(f"  Pipeline {'PASSED' if exit_code == 0 else 'FAILED'}")
    print(f"{'=' * 70}\n")
    return exit_code


def run_pipeline_standalone(
    experiment_info: dict,
    duration: float = 10.0,
    force: bool = False,
    skip_unity: bool = False,
    unity_timeout: int = 300,
) -> int:
    """Run validation pipeline from Assets/onnx/ metadata (no training log_dir needed).

    Uses the ONNX model and metadata sidecar directly. If a training log_dir
    exists for this experiment, delegates to the full pipeline instead.
    """
    experiment_name = experiment_info['experiment']
    onnx_path = experiment_info['onnx_path']
    metadata_path = experiment_info['metadata_path']

    # If we have a log_dir, use the full pipeline
    log_dir = _find_log_dir(experiment_name)
    if log_dir is not None:
        return run_pipeline(log_dir, duration, force, skip_unity, unity_timeout)

    is_joystick = _is_joystick_experiment(metadata_path=metadata_path)
    commands_path = COMMANDS_JSON if is_joystick else None

    results_dir = _experiment_results_dir(experiment_name)
    results_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'=' * 70}")
    print(f"  Validation Pipeline (standalone): {experiment_name}")
    print(f"  ONNX: {onnx_path.name}")
    if is_joystick:
        print(f"  Mode: Joystick (command schedule: {COMMANDS_JSON.name})")
    print(f"{'=' * 70}\n")

    # Step 1: ONNX already in Assets/onnx/
    print("Step 1/5: ONNX Export")
    print(f"  [ok] ONNX in Assets/onnx/: {onnx_path.name}")

    # Step 2: CPU assessment from metadata sidecar
    print("\nStep 2/5: CPU Assessment")
    step_cpu_assessment(
        log_dir=None, duration=duration, force=force,
        onnx_path=onnx_path, metadata_path=metadata_path,
        output_dir=results_dir, commands_path=commands_path,
    )

    if not skip_unity:
        # For joystick: copy command schedule to Exports/ before Unity test
        if is_joystick and COMMANDS_JSON.exists():
            step_copy_commands_to_exports(COMMANDS_JSON)
        # Step 3: Scene creation
        print("\nStep 3/5: Unity Scene Creation")
        step_create_scene(experiment_name, force)

        # Step 4: Headless test
        print("\nStep 4/5: Unity Headless Test")
        step_unity_headless_test(experiment_name, force, unity_timeout)
    else:
        print("\nStep 3/5: Unity Scene Creation [skipped --skip-unity]")
        print("Step 4/5: Unity Headless Test [skipped --skip-unity]")

    # Step 5: Standalone mode — no three-way MJX report, just print CPU summary
    print("\nStep 5/5: Validation Report")
    cpu_metrics_path = results_dir / 'eval_cpu_metrics.json'
    if cpu_metrics_path.exists():
        with open(cpu_metrics_path) as f:
            cpu_data = json.load(f)
        agg = cpu_data.get('aggregate', {})
        print(f"  CPU Assessment Summary:")
        print(f"    survival_rate:  {agg.get('survival_rate', 0):.3f}")
        print(f"    avg_height:     {agg.get('avg_height', 0):.3f}")
        for k in sorted(agg):
            if k.endswith('_mean') and 'imitation' in k:
                print(f"    {k}: {agg[k]:.4f} +/- {agg.get(k.replace('_mean', '_std'), 0):.4f}")

    print(f"\n{'=' * 70}")
    print(f"  Pipeline DONE (standalone -- CPU assessment only)")
    print(f"{'=' * 70}\n")
    return 0


def run_batch(
    prefix: str | None = None,
    duration: float = 10.0,
    force: bool = False,
    skip_unity: bool = False,
    unity_timeout: int = 300,
) -> int:
    """Run validation pipeline on all discovered experiments of the given type.

    Args:
        prefix: 'AMP', 'DeepMimic', or None (both).
    """
    experiments = discover_experiments(prefix)
    if not experiments:
        print(f"No {prefix or 'AMP/DeepMimic'} experiments found in {ONNX_DIR}")
        return 1

    print(f"\n{'#' * 70}")
    print(f"  Batch Validation: {len(experiments)} {prefix or 'AMP+DeepMimic'} experiments")
    print(f"{'#' * 70}")
    for e in experiments:
        print(f"  - [{e['prefix']}] {e['experiment']}")

    results = []
    for exp_info in experiments:
        exit_code = run_pipeline_standalone(
            exp_info, duration=duration, force=force,
            skip_unity=skip_unity, unity_timeout=unity_timeout,
        )
        results.append((exp_info['experiment'], exit_code))

    # Summary
    print(f"\n{'#' * 70}")
    print(f"  Batch Summary: {len(results)} experiments")
    print(f"{'#' * 70}")
    for name, code in results:
        status = 'PASS' if code == 0 else 'FAIL'
        print(f"  [{status}] {name}")

    failed = sum(1 for _, c in results if c != 0)
    return 1 if failed else 0


def main():
    parser = argparse.ArgumentParser(
        description='Full validation pipeline: checkpoint to ONNX to CPU to Unity to report'
    )
    parser.add_argument('log_dir', nargs='?', type=Path, default=None,
                        help='Hydra log directory with trained checkpoint')
    parser.add_argument('--all', action='store_true',
                        help='Run all AMP + DeepMimic experiments discovered in Assets/onnx/')
    parser.add_argument('--amp', action='store_true',
                        help='Run all AMP experiments discovered in Assets/onnx/')
    parser.add_argument('--deepmimic', action='store_true',
                        help='Run all DeepMimic experiments discovered in Assets/onnx/')
    parser.add_argument('--duration', type=float, default=10.0,
                        help='CPU assessment duration in seconds (default: 10)')
    parser.add_argument('--force', action='store_true',
                        help='Re-run all steps even if outputs exist')
    parser.add_argument('--skip-unity', action='store_true',
                        help='Skip Unity steps (scene creation + headless test)')
    parser.add_argument('--unity-timeout', type=int, default=300,
                        help='Unity batch mode timeout in seconds (default: 300)')
    args = parser.parse_args()

    common = dict(duration=args.duration, force=args.force,
                  skip_unity=args.skip_unity, unity_timeout=args.unity_timeout)

    if args.all:
        sys.exit(run_batch(prefix=None, **common))
    elif args.amp:
        sys.exit(run_batch(prefix='AMP', **common))
    elif args.deepmimic:
        sys.exit(run_batch(prefix='DeepMimic', **common))
    elif args.log_dir:
        sys.exit(run_pipeline(log_dir=args.log_dir, **common))
    else:
        parser.error('Provide log_dir or use --all, --amp, or --deepmimic')


if __name__ == '__main__':
    main()
