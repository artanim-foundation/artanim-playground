#!/usr/bin/env python3
# Copyright 2025 Artanim, Pierre Nagorny
"""Export AMP/DeepMimic checkpoint to ONNX for Unity Sentis inference.

Builds a TF MLP matching the JAX policy architecture (from ppo_network_config.json),
copies weights from the Orbax checkpoint, exports via tf2onnx. No GPU or environment
instantiation needed — runs on macOS CPU with JAX CPU backend.

Also writes a _metadata.json sidecar with all controller settings Unity needs:
mjcf_file, action_scale, ctrl_dt, ref_qpos, ref_qvel, keyframes, observed bodies, etc.

Step 1 of the validation pipeline (run_validation_pipeline.py).

Input:
  logs/{experiment}/checkpoints/ — Orbax checkpoint + ppo_network_config.json + hydra config

Output:
  Assets/onnx/{timestamp}-{AMP|DeepMimic}-{experiment}.onnx
  Assets/onnx/{...}_metadata.json (controller settings sidecar for CreateScenesFromMjcf.cs)
  Assets/onnx/{...}_reference_metrics.json (copied from checkpoint if available)

Usage:
  uv run validation/export_amp_onnx.py logs/20260205-150119-exp2-mimickit-full
  uv run validation/export_amp_onnx.py logs/exp1 logs/exp2 logs/exp3  # batch
  uv run validation/export_amp_onnx.py --output-dir /path/to/output logs/exp2
"""

import argparse
import datetime
import json
import os
import sys
from pathlib import Path

import platform
if platform.system() == 'Linux':
    os.environ['MUJOCO_GL'] = 'egl'
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

from brax.training.agents.ppo import checkpoint as ppo_checkpoint
import numpy as np
import onnx
import onnxruntime as rt
import tensorflow as tf
from tensorflow.keras import layers
import tf2onnx
import yaml


UNITY_ONNX_DIR = PROJECT_ROOT / 'unity_physics_controller' / 'Assets' / 'onnx'


# -- ONNX conversion (inlined from utils.py to avoid GPU assertion) ----------

def convert_to_onnx(
    obs_size_int, act_size, policy_hidden_layer_sizes, params,
    output_path, metadata=None,
):
    """Convert Brax PPO checkpoint to ONNX.

    Builds a TF MLP matching the JAX policy architecture, copies weights from
    the Orbax checkpoint, then exports via tf2onnx. No environment needed.
    """
    # Normalization stats from running statistics
    mean = params[0].mean["state"]
    std = params[0].std["state"]
    mean_std = (tf.convert_to_tensor(mean), tf.convert_to_tensor(std))

    class MLP(tf.keras.Model):
        def __init__(self, layer_sizes, activation=tf.nn.relu, mean_std=None):
            super().__init__()
            self.mean = tf.Variable(mean_std[0], trainable=False, dtype=tf.float32) if mean_std else None
            self.std = tf.Variable(mean_std[1], trainable=False, dtype=tf.float32) if mean_std else None
            self.mlp_block = tf.keras.Sequential(name="MLP_0")
            for i, size in enumerate(layer_sizes):
                self.mlp_block.add(layers.Dense(size, activation=activation, kernel_initializer="lecun_uniform", name=f"hidden_{i}"))
            if self.mlp_block.layers and hasattr(self.mlp_block.layers[-1], 'activation'):
                self.mlp_block.layers[-1].activation = None

        def call(self, inputs):
            if isinstance(inputs, list):
                inputs = inputs[0]
            if self.mean is not None and self.std is not None:
                inputs = (inputs - self.mean) / self.std
            logits = self.mlp_block(inputs)
            # Policy outputs [loc, scale] concatenated; take only loc for deterministic inference
            loc, _ = tf.split(logits, 2, axis=-1)
            return tf.tanh(loc)

    tf_policy = MLP(
        layer_sizes=list(policy_hidden_layer_sizes) + [act_size * 2],
        activation=tf.nn.swish,
        mean_std=mean_std,
    )
    tf_policy(tf.zeros((1, obs_size_int)))

    # Transfer JAX weights to TensorFlow
    policy_params = params[1]
    if hasattr(policy_params, 'policy'):
        policy_params = policy_params.policy
    if isinstance(policy_params, dict) and 'params' in policy_params:
        policy_params = policy_params['params']

    for layer_name, layer_params in policy_params.items():
        try:
            tf_layer = tf_policy.get_layer("MLP_0").get_layer(name=layer_name)
        except ValueError:
            print(f"  WARNING: Layer {layer_name} not found, skipping")
            continue
        if isinstance(tf_layer, tf.keras.layers.Dense):
            kernel = np.array(layer_params['kernel'])
            bias = np.array(layer_params['bias'])
            tf_layer.set_weights([kernel, bias])

    # Convert to ONNX
    spec = [tf.TensorSpec(shape=(1, obs_size_int), dtype=tf.float32, name="obs")]
    tf_policy.output_names = ['continuous_actions']
    tf2onnx.convert.from_keras(tf_policy, input_signature=spec, opset=11, output_path=output_path)

    # Attach metadata to ONNX model
    if metadata:
        onnx_model = onnx.load(output_path)
        for key, value in metadata.items():
            meta = onnx_model.metadata_props.add()
            meta.key = key
            meta.value = str(value)
        onnx.save(onnx_model, output_path)

    print(f'  ONNX saved: {output_path}')

    # Quick validation: compare TF and ONNX outputs
    test_input = np.ones((1, obs_size_int), dtype=np.float32)
    tf_pred = tf_policy(test_input).numpy()[0]
    onnx_session = rt.InferenceSession(output_path, providers=['CPUExecutionProvider'])
    onnx_pred = onnx_session.run(['continuous_actions'], {'obs': test_input})[0][0]
    max_diff = np.max(np.abs(tf_pred - onnx_pred))
    print(f'  TF vs ONNX max diff: {max_diff:.2e} (should be < 1e-5)')

    return output_path


# -- Checkpoint helpers -------------------------------------------------------

def load_hydra_config(log_dir: Path) -> dict:
    config_path = log_dir / 'hydra_config.yaml'
    if not config_path.exists():
        config_path = log_dir / '.hydra' / 'config.yaml'
    if not config_path.exists():
        raise FileNotFoundError(f'No hydra config found in {log_dir}')
    with open(config_path) as f:
        return yaml.safe_load(f)


def find_latest_checkpoint(ckpt_dir: Path) -> Path:
    ckpt_dirs = [d for d in ckpt_dir.iterdir() if d.is_dir() and d.name.isdigit()]
    if not ckpt_dirs:
        raise FileNotFoundError(f'No checkpoints found in {ckpt_dir}')
    return max(ckpt_dirs, key=lambda d: int(d.name))


def load_network_config(ckpt_path: Path) -> dict:
    """Load ppo_network_config.json from a checkpoint directory."""
    config_path = ckpt_path / 'ppo_network_config.json'
    if not config_path.exists():
        raise FileNotFoundError(f'No ppo_network_config.json in {ckpt_path}')
    with open(config_path) as f:
        return json.load(f)


# -- Unity metadata sidecar ---------------------------------------------------

def write_unity_metadata(onnx_path: Path, cfg: dict, net_cfg: dict, log_dir: Path):
    """Write JSON metadata sidecar for Unity CreateScenesFromMjcf.cs to consume.

    Placed alongside the ONNX file with _metadata.json suffix. Contains all
    controller settings needed to configure an ArticharController in Unity.
    """
    import mujoco
    from validation.metrics import find_end_effector_bodies, compute_ref_nb_keyframes

    ctrl_dt = cfg['env']['ctrl_dt']
    sim_dt = cfg['env']['sim_dt']

    # Enrich from env_config.json if available (has model dimensions)
    ckpt_dir = log_dir / 'checkpoints'
    env_config = {}
    if (ckpt_dir / 'env_config.json').exists():
        with open(ckpt_dir / 'env_config.json') as f:
            env_config = json.load(f)

    obs_size_raw = net_cfg['observation_size']
    if isinstance(obs_size_raw, dict):
        obs_size_int = obs_size_raw['state']['shape'][0]
    else:
        obs_size_int = int(obs_size_raw)

    env_name = cfg['env']['name']
    task_type = 'joystick' if 'Joystick' in env_name else 'amp_imitation'

    # Resolve MJCF and ref motion to compute model dimensions and keyframe count
    mjcf_file = cfg.get('motion', {}).get('mjcf_file') or cfg['env'].get('mjcf_file')
    ref_data_csv = cfg.get('motion', {}).get('ref_data') or cfg['env'].get('ref_data', '')
    if isinstance(ref_data_csv, list):
        ref_data_csv = ref_data_csv[0]

    # Load MJCF to get actual nq/nv/nu and observed body names
    mjcf_path = PROJECT_ROOT / mjcf_file if mjcf_file else None
    if mjcf_path and mjcf_path.exists():
        mj_model = mujoco.MjModel.from_xml_path(str(mjcf_path))
        nq, nv, nu = mj_model.nq, mj_model.nv, mj_model.nu
        ee_names, _ = find_end_effector_bodies(mj_model)
    else:
        nq, nv, nu = 54, 53, 47
        ee_names = ['MM.Hips', 'MM.Head', 'MM.RightHand', 'MM.LeftHand',
                     'MM.RightFoot', 'MM.LeftFoot']
        print(f'  WARNING: MJCF not found at {mjcf_path}, using hardcoded defaults')

    # Compute subsampled keyframe count matching training
    ref_csv_path = PROJECT_ROOT / ref_data_csv if ref_data_csv else None
    if ref_csv_path and ref_csv_path.exists():
        ref_nb_keyframes = compute_ref_nb_keyframes(ref_csv_path, ctrl_dt)
    else:
        ref_nb_keyframes = 251
        print(f'  WARNING: Ref CSV not found at {ref_csv_path}, using default ref_nb_keyframes={ref_nb_keyframes}')

    meta = {
        'training_type': 'amp',
        'task_type': task_type,
        'environment_name': env_name,
        'experiment': log_dir.name,
        'action_scale': cfg['env']['action_scale'],
        'ctrl_dt': ctrl_dt,
        'sim_dt': sim_dt,
        'control_every_n_frames': int(round(ctrl_dt / sim_dt)),
        'nq': nq,
        'nv': nv,
        'nu': nu,
        'observation_size': obs_size_int,
        'action_size': net_cfg['action_size'],
        'ref_nb_keyframes': ref_nb_keyframes,
        'observed_bodies_names': ee_names,
        'include_cvel': cfg.get('env', {}).get('include_cvel', True),
    }

    if mjcf_file:
        meta['mjcf_file'] = mjcf_file
    if ref_data_csv:
        meta['ref_data'] = ref_data_csv

    # ref_qpos/ref_qvel from first frame of reference CSV (zeroed root x,y)
    if ref_csv_path and ref_csv_path.exists():
        with open(ref_csv_path) as f:
            first_line = f.readline()
        skip = 1 if first_line.startswith('frame') else 0
        ref_raw = np.loadtxt(ref_csv_path, delimiter=',', skiprows=skip)
        prefix_cols = 3  # frame, time, phase
        if ref_raw.shape[1] >= prefix_cols + nq + nv:
            ref_qpos = ref_raw[0, prefix_cols:prefix_cols + nq]
            ref_qvel = ref_raw[0, prefix_cols + nq:prefix_cols + nq + nv]
            ref_qpos[0] = 0.0  # zero root x
            ref_qpos[1] = 0.0  # zero root y
            meta['ref_qpos'] = ', '.join(f'{v:.10f}' for v in ref_qpos)
            meta['ref_qvel'] = ', '.join(f'{v:.10f}' for v in ref_qvel)

    # default_pose from A-pose keyframe (Euler angles, skip freejoint)
    if mjcf_path and mjcf_path.exists():
        try:
            from validation.eval_policy import get_default_pose_euler
            euler = get_default_pose_euler(mj_model)
            meta['default_pose'] = ', '.join(f'{v:.10f}' for v in euler[7:])
        except Exception:
            pass

    if 'command_config' in env_config:
        meta['command_config'] = env_config['command_config']

    json_path = onnx_path.with_name(onnx_path.stem + '_metadata.json')
    with open(json_path, 'w') as f:
        json.dump(meta, f, indent=2)
    print(f'  Metadata JSON: {json_path} (nq={nq}, nv={nv}, nu={nu}, ref_nb_keyframes={ref_nb_keyframes})')


# -- Main export --------------------------------------------------------------

def export_one(log_dir: Path, output_dir: Path) -> Path:
    """Export a single AMP checkpoint to ONNX. No environment instantiation needed."""
    print(f'\n{"=" * 60}')
    print(f'Exporting: {log_dir.name}')
    print(f'{"=" * 60}')

    cfg = load_hydra_config(log_dir)
    ckpt_dir = log_dir / 'checkpoints'
    latest_ckpt = find_latest_checkpoint(ckpt_dir)
    print(f'  Checkpoint: {latest_ckpt.name} ({int(latest_ckpt.name):,} timesteps)')

    # Read dimensions from saved network config (no env needed)
    net_cfg = load_network_config(latest_ckpt)
    obs_size_int = net_cfg['observation_size']['state']['shape'][0]
    act_size = net_cfg['action_size']
    policy_layers = tuple(net_cfg['network_factory_kwargs']['policy_hidden_layer_sizes'])
    print(f'  obs_size={obs_size_int}, act_size={act_size}, policy={list(policy_layers)}')

    # Load Orbax checkpoint (normalizer + policy + value params)
    params = ppo_checkpoint.load(str(latest_ckpt))
    print(f'  Params loaded: normalizer + policy + value')

    # Build output filename — prefix matches CreateScenesFromMjcf.cs DetectModelType logic
    timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    env_name = cfg['env']['name']
    if 'DeepMimic' in env_name and 'AMP' not in env_name:
        prefix = "DeepMimic"
    else:
        prefix = "AMP"
    output_path = str(Path(output_dir) / f"{timestamp}-{prefix}-{log_dir.name}.onnx")

    # Collect metadata for ONNX file
    metadata = {
        'date': datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'environment_name': cfg['env']['name'],
        'observation_size': str(obs_size_int),
        'action_size': str(act_size),
        'action_scale': str(cfg['env']['action_scale']),
        'policy_layers': str(list(policy_layers)),
        'normalize_observations': str(cfg['ppo']['normalize_observations']),
        'training_type': 'amp',
        'task_type': 'joystick' if 'Joystick' in cfg['env']['name'] else 'amp_imitation',
        'amp_style_reward_scale': str(cfg['amp']['style_reward_scale']),
        'amp_task_weight': str(cfg['amp']['task_reward_weight']),
        'amp_style_weight': str(cfg['amp']['style_reward_weight']),
        'amp_disc_dims': str(cfg['amp']['discriminator_hidden_dims']),
        'amp_use_mimickit_reward': str(cfg['amp']['use_mimickit_reward']),
        'amp_use_mimickit_loss': str(cfg['amp']['use_mimickit_loss']),
        'experiment': log_dir.name,
    }

    convert_to_onnx(
        obs_size_int=obs_size_int,
        act_size=act_size,
        policy_hidden_layer_sizes=policy_layers,
        params=params,
        output_path=output_path,
        metadata=metadata,
    )

    write_unity_metadata(Path(output_path), cfg, net_cfg, log_dir)

    # Copy reference_metrics.json alongside ONNX for validation pipeline
    ref_metrics_src = ckpt_dir / 'reference_metrics.json'
    if ref_metrics_src.exists():
        import shutil
        ref_metrics_dst = Path(output_path).with_name(
            Path(output_path).stem + '_reference_metrics.json'
        )
        shutil.copy2(ref_metrics_src, ref_metrics_dst)
        print(f'  Reference metrics: {ref_metrics_dst}')
    else:
        print(f'  WARNING: No reference_metrics.json found in {ckpt_dir}')

    return Path(output_path)


def main():
    parser = argparse.ArgumentParser(description='Export AMP checkpoints to ONNX for Unity')
    parser.add_argument('log_dirs', nargs='+', type=Path,
                        help='Hydra log directories with trained AMP checkpoints')
    parser.add_argument('--output-dir', type=Path, default=UNITY_ONNX_DIR,
                        help=f'Output directory (default: {UNITY_ONNX_DIR})')
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    exported = []
    for log_dir in args.log_dirs:
        log_dir = log_dir.resolve()
        if not log_dir.exists():
            print(f'WARNING: {log_dir} does not exist, skipping')
            continue
        try:
            onnx_path = export_one(log_dir, args.output_dir)
            if onnx_path:
                exported.append(onnx_path)
        except Exception as e:
            print(f'ERROR exporting {log_dir.name}: {e}')
            import traceback
            traceback.print_exc()

    print(f'\n{"=" * 60}')
    print(f'Exported {len(exported)}/{len(args.log_dirs)} models to {args.output_dir}')
    for p in exported:
        print(f'  {p.name}')
    print(f'{"=" * 60}')


if __name__ == '__main__':
    main()
