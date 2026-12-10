#!/usr/bin/env python3
"""Run AMP motion tests in Unity headless batch mode.

Invokes Unity in -batchmode -nographics, which runs each AMP scene for a few
seconds of MuJoCo simulation + ONNX inference, then writes results JSON.
This script reads the results, cross-validates the first obs/action pair
against Python onnxruntime, and reports pass/fail.

Usage:
  uv run validation/run_unity_tests.py              # run all
  uv run validation/run_unity_tests.py --skip-unity  # just validate existing results
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

from validation import find_unity_editor, windows_unity_env

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
UNITY_PROJECT = PROJECT_ROOT / 'unity_physics_controller'
EXPORTS_DIR = UNITY_PROJECT / 'Exports'
RESULTS_FILE = EXPORTS_DIR / 'test_motion_results.json'
ONNX_DIR = UNITY_PROJECT / 'Assets' / 'onnx'
LOG_FILE = UNITY_PROJECT / 'test_unity.log'

EXPECTED_OBS_SIZE = 191
EXPECTED_ACTION_SIZE = 47
ACTION_CROSS_VALIDATION_TOLERANCE = 1e-5  # Both sides use onnxruntime now — should be near-exact


def run_unity_batch(unity_path, timeout=300):
    """Run Unity in batch mode to execute the headless motion test."""
    cmd = [
        unity_path,
        '-batchmode',
        '-nographics',
        '-projectPath', str(UNITY_PROJECT),
        '-executeMethod', 'TestAMPMotion.RunHeadlessTest',
        '-logFile', str(LOG_FILE),
    ]

    print(f'Running Unity batch mode...')
    print(f'  Editor: {unity_path}')
    print(f'  Project: {UNITY_PROJECT}')
    print(f'  Timeout: {timeout}s')
    print()

    env = windows_unity_env(os.environ.copy())

    try:
        result = subprocess.run(cmd, timeout=timeout, capture_output=True, text=True, env=env)
        print(f'Unity exited with code {result.returncode}')
        return result.returncode
    except subprocess.TimeoutExpired:
        print(f'ERROR: Unity timed out after {timeout}s')
        return -1
    except FileNotFoundError:
        print(f'ERROR: Unity not found at {unity_path}')
        return -1


def find_onnx_for_scene(scene_name):
    """Match scene name to its ONNX model file."""
    # AMP scene:      AMP-20260205-150119-exp2-mimickit-full
    # AMP ONNX:       20260217-235053-AMP-20260205-150119-exp2-mimickit-full.onnx
    # DeepMimic scene: DeepMimic-20251007_WalkCycleAngry_MM_mink
    # DeepMimic ONNX:  20251219-191652-ArticharDeepMimicImitation...-20251007_WalkCycleAngry_MM_mink-...onnx
    exp_part = scene_name.replace('AMP_', '')
    for onnx_path in sorted(ONNX_DIR.glob('*AMP*.onnx')):
        if exp_part in onnx_path.stem:
            return onnx_path

    # DeepMimic: extract the motion identifier (e.g. "20251007_WalkCycleAngry_MM_mink")
    dm_prefix = 'DeepMimic-'
    if scene_name.startswith(dm_prefix):
        motion_id = scene_name[len(dm_prefix):]
        for onnx_path in sorted(ONNX_DIR.glob('*ArticharDeepMimic*.onnx')):
            if motion_id in onnx_path.stem:
                return onnx_path

    return None


def cross_validate_actions(first_obs, first_actions, onnx_path):
    """Compare Unity's first action against Python ONNX for the same observation.

    Returns (max_diff, python_actions) or (None, None) on error.
    """
    obs = np.array(first_obs, dtype=np.float32).reshape(1, -1)
    sess = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
    python_actions = sess.run(['continuous_actions'], {'obs': obs})[0][0]
    unity_actions = np.array(first_actions, dtype=np.float32)
    max_diff = float(np.max(np.abs(unity_actions - python_actions)))
    return max_diff, python_actions


def validate_results(results):
    """Validate Unity test results and cross-validate with Python ONNX."""
    total = 0
    passed = 0
    failed_scenes = []

    for r in results['results']:
        total += 1
        scene = r['scene_name']
        errors = []

        # Unity-side checks
        if not r['passed']:
            errors.append(f"Unity test failed: {r['errors']}")

        # Cross-validate obs → action with Python ONNX
        if r.get('first_obs') and r.get('first_actions'):
            onnx_path = find_onnx_for_scene(scene)
            if onnx_path:
                try:
                    max_diff, _ = cross_validate_actions(
                        r['first_obs'], r['first_actions'], onnx_path)
                    if max_diff > ACTION_CROSS_VALIDATION_TOLERANCE:
                        errors.append(
                            f"Sentis vs onnxruntime action mismatch: "
                            f"max_diff={max_diff:.2e} > {ACTION_CROSS_VALIDATION_TOLERANCE}")
                    else:
                        print(f"  Cross-validation: max_diff={max_diff:.2e} OK")
                except Exception as e:
                    errors.append(f"Cross-validation error: {e}")
            else:
                errors.append(f"No ONNX model found for cross-validation")
        else:
            errors.append("Missing first_obs or first_actions for cross-validation")

        if errors:
            status = 'FAIL'
            failed_scenes.append((scene, errors))
        else:
            status = 'PASS'
            passed += 1

        height_str = f"height={r.get('min_height', 0):.2f}..{r.get('max_height', 0):.2f}m"
        dist_str = f"dist={r.get('distance_traveled', 0):.2f}m"
        print(f"  [{status}] {scene} ({r['num_samples']} samples, {height_str}, {dist_str})")

    return total, passed, failed_scenes


def main():
    parser = argparse.ArgumentParser(description='Run AMP motion tests in Unity headless mode')
    parser.add_argument('--skip-unity', action='store_true',
                        help='Skip Unity invocation, just validate existing results')
    parser.add_argument('--timeout', type=int, default=300,
                        help='Unity batch mode timeout in seconds (default: 300)')
    args = parser.parse_args()

    os.chdir(PROJECT_ROOT)

    if not args.skip_unity:
        unity_path = find_unity_editor()
        if not unity_path:
            print('ERROR: Unity editor not found. Install Unity Hub or pass --skip-unity.')
            sys.exit(1)

        if RESULTS_FILE.exists():
            RESULTS_FILE.unlink()

        exit_code = run_unity_batch(unity_path, timeout=args.timeout)

        if not RESULTS_FILE.exists():
            print(f'\nERROR: Unity did not produce results file.')
            if LOG_FILE.exists():
                print(f'Unity log tail ({LOG_FILE}):')
                log_text = LOG_FILE.read_text(errors='replace')
                print(log_text[-3000:])
            sys.exit(1)
    else:
        if not RESULTS_FILE.exists():
            print(f'ERROR: No results file found at {RESULTS_FILE}')
            print('Run without --skip-unity first.')
            sys.exit(1)

    with open(RESULTS_FILE) as f:
        results = json.load(f)

    print(f"\nUnity test results ({results.get('timestamp', 'unknown')}):")
    print(f"  Unity version: {results.get('unity_version', 'unknown')}")
    print(f"  Scenes tested: {results.get('num_scenes', 0)}")
    print()

    total, passed, failed_scenes = validate_results(results)

    print(f'\n{"=" * 60}')
    print(f'Results: {passed}/{total} passed')

    if failed_scenes:
        print(f'\nFailed scenes:')
        for scene, errors in failed_scenes:
            for err in errors:
                print(f'  {scene}: {err}')
        print(f'{"=" * 60}')
        sys.exit(1)
    else:
        print(f'{"=" * 60}')
        sys.exit(0)


if __name__ == '__main__':
    main()
