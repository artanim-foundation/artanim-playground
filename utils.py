# Copyright 2025 Artanim, Pierre Nagorny

from absl import logging
import ast
import copy
import cv2
import datetime
import inspect
import json
import mediapy as media
import numpy as np
import os
import platform
import re
# import textwrap
from typing import Callable, Sequence, Union
import warnings


# XLA flags
xla_flags = os.environ.get("XLA_FLAGS", "")
xla_flags += ' --xla_gpu_triton_gemm_any=True'  # Tell XLA to use Triton GEMM, this improves steps/sec by ~30% on some GPUs
# xla_flags += ' --xla_gpu_enable_triton_softmax_fusion=True'  # Deprecated, no longer used
# Todo: fix `ptxas warning : Registers are spilled to local memory gemm_fusion_dot` for XLA with Triton GEMM

# Fix jax>=0.7 slowdown  https://github.com/jax-ml/jax/issues/33761#issuecomment-3629801993
xla_flags += ' --xla_backend_extra_options=xla_cpu_disable_new_fusion_emitters=true'

## For deterministic results.
# xla_flags += " --xla_gpu_deterministic_ops=true --xla_gpu_autotune_level=0"

# https://github.com/google/jax/blob/main/docs/gpu_performance_tips.md#xla-performance-flags
# xla_flags += ' --xla_gpu_enable_async_collectives=True'
# xla_flags += ' --xla_gpu_enable_latency_hiding_scheduler=True'
# xla_flags += ' --xla_gpu_enable_highest_priority_async_stream=True'

xla_flags += ' --xla_force_host_platform_device_count=16'  # Limit the number of CPU devices to 16

# xla_flags += ' --xla_gpu_graph_level=0'  # Disable cuda graph https://github.com/NVIDIA/JAX-Toolbox/blob/main/rosetta/rosetta/projects/pax/README.md#xla-flags
# xla_flags += ' --xla_gpu_enable_command_buffer='  # Disable cuda graph  https://github.com/google/jax/issues/18663#issuecomment-1897355308

xla_flags += ' --xla_gpu_graph_min_graph_size=1'  # brax/brax/training/learner.py

# Limit ourselves to single-threaded jax/xla operations to avoid thrashing. See
# https://github.com/google/jax/issues/743.
# xla_flags += ' --xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1'

os.environ["XLA_FLAGS"] = xla_flags

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"  # Don't preallocate GPU
# os.environ['XLA_PYTHON_CLIENT_ALLOCATOR'] = 'cuda_async'  # platform or cuda_async

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # avoid `E external/local_xla/xla/stream_executor/cuda/cuda_fft.cc:485] Unable to register cuFFT factory`

# Setting environment variable for GPU rendering before importing brax & mujoco

# if platform.system() == 'Darwin':
#   os.environ['MUJOCO_GL'] = "cgl"
if platform.system() == 'Linux':
  os.environ['MUJOCO_GL'] = "egl"
  os.environ['PYOPENGL_PLATFORM'] = "egl"
# for egl: sudo nano /usr/share/glvnd/egl_vendor.d/10_nvidia.json
# for glx: sudo apt install libglfw3
# for osmesa: sudo apt install libgl1-mesa-glx libosmesa6
# for osmesa: conda install -c conda-forge mesalib

# https://github.com/google-deepmind/mujoco_playground/issues/86
# https://github.com/google-deepmind/mujoco_playground/blob/main/mujoco_playground/_src/dm_control_suite/swimmer.py
# Similar issue as https://github.com/google/brax/issues/386
# os.environ['JAX_DEFAULT_MATMUL_PRECISION'] = 'highest'  # Ampere architectures

# Nvidia NCCL flag values may be useful for single-host multi-device computations on Nvidia GPUs:
# https://github.com/google/jax/blob/main/docs/gpu_performance_tips.md#nccl-flags
# os.environ.update({
#   "NCCL_LL128_BUFFSIZE": "-2",
#   "NCCL_LL_BUFFSIZE": "-2",
#   "NCCL_PROTO": "SIMPLE,LL,LL128",
# })

os.environ["OPENBLAS_NUM_THREADS"] = "16"
os.environ["MKL_NUM_THREADS"] = "16"
os.environ["OMP_NUM_THREAD"] = "16"

# Mandatory jax import after XLA_PYTHON_CLIENT_MEM_FRACTION sets
import jax
from jax import numpy as jp
import mujoco
from mujoco_playground import State, registry
import warp

# NOTE: onnx / onnxruntime / tensorflow / tf2onnx are deliberately NOT imported
# here. They are only needed by `convert_brax_to_onnx()` (the ONNX export step)
# and are imported lazily inside that function.
#
# Why: `learning/train_artichar_ppo.py` does `from utils import *`, so an eager
# import made *every* training run depend on the whole TF/ONNX export stack.
# A mismatched TF/protobuf pair (e.g. a protoc-5 generated TF against
# protobuf 3.20.3 -> "cannot import name 'runtime_version'") then blocked
# training entirely, even though training never touches TensorFlow.
# `train_artichar_amp.py` already imports the exporter lazily; this matches it.

# Ignore the info logs from brax
logging.set_verbosity(logging.WARNING)

# Disable Warp module initialization messages
warp.config.quiet = True

# Suppress warnings

# Suppress RuntimeWarnings from JAX
warnings.filterwarnings("ignore", category=RuntimeWarning, module="jax")
# Suppress DeprecationWarnings from JAX
warnings.filterwarnings("ignore", category=DeprecationWarning, module="jax")
# Suppress UserWarnings from absl (used by JAX and TensorFlow)
warnings.filterwarnings("ignore", category=UserWarning, module="absl")
# TODO: suppress UserWarnings from orbax checkpointing (used by Brax)
# https://github.com/google/orbax/blob/main/checkpoint/orbax/checkpoint/_src/futures/future.py#L319
# warnings.filterwarnings("ignore", message="CommitFuture")
# warnings.filterwarnings("ignore", message="SignalingThread")

# Remove `Unable to initialize backend` for `rocm` and `tpu` which are not present on the machine
# jax.config.update("jax_platforms", "cpu,cuda")

# https://docs.jax.dev/en/latest/config_options.html#jax_num_cpu_devices
jax.config.update("jax_num_cpu_devices", 16)  # Limit the number of CPU devices to 16

# Fix precision issue with
# https://github.com/google-deepmind/mujoco_playground/issues/18
# https://github.com/google-deepmind/mujoco_playground/issues/86
# https://github.com/google-deepmind/mujoco_playground/blob/main/mujoco_playground/_src/dm_control_suite/swimmer.py
# Similar issue as https://github.com/google/brax/issues/386
# jax.config.update('jax_default_matmul_precision', 'highest')  # > 15 links model

# Set jax compilation cache directory to a local directory
jax.config.update('jax_compilation_cache_dir', '.cache/jax')
jax.config.update('jax_persistent_cache_min_entry_size_bytes', 0)  # Default: 0, Mujoco Playground: -1
jax.config.update('jax_persistent_cache_min_compile_time_secs', 1.0)  # Default: 1.0, Mujoco Playground: 0.0
jax.config.update("jax_persistent_cache_enable_xla_caches", "xla_gpu_per_fusion_autotune_cache_dir")  # Default: xla_gpu_per_fusion_autotune_cache_dir, Mujoco Playground: none

# Set warp kernel cache directory to a local directory instead of ~/.cache
warp.config.kernel_cache_dir = ".cache/warp"

# Set print precision for jax and numpy
jp.set_printoptions(precision=3, suppress=True, linewidth=150)
np.set_printoptions(precision=3, suppress=True, linewidth=150)

# warp only support a single GPU (a CPU-only machine trains with impl=jax)
if jax.default_backend() == "gpu":
  assert jax.device_count("gpu") == 1, "Warp only supports a single GPU: set CUDA_VISIBLE_DEVICES=<id>"

# Global scene option
scene_option = mujoco.MjvOption()
# scene_option.frame = mujoco.mjtFrame.mjFRAME_GEOM  # render geom frames
scene_option.frame = mujoco.mjtFrame.mjFRAME_SITE  # render site frames
scene_option.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = True
scene_option.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
scene_option.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = True
# scene_option.flags[mujoco.mjtVisFlag.mjVIS_ACTIVATION] = True
# scene_option.flags[mujoco.mjtVisFlag.mjVIS_JOINT] = True
scene_option.flags[mujoco.mjtVisFlag.mjVIS_PERTFORCE] = True

# Register Artichar environments
# registry.locomotion.register_environment("Artichar", MyEnvironmentClass, default_config_of_my_environment)
# registry.locomotion.ALL.append("Artichar")

# equivalent to icecream.install()
try:
  builtins = __import__('__builtin__')
except ImportError:
  builtins = __import__('builtins')

try:
# equivalent to icecream.install()
  from icecream import ic, argumentToString

  def arrayAwareToString(obj):
    # https://github.com/gruns/icecream/issues/1#issuecomment-372210938
    s = argumentToString(obj)
    if isinstance(obj, jax.Array):
      if isinstance(obj, jax.core.Tracer):
        jax.debug.print('<jax.Array Traced: type {x}, shape {y}>\nval:{z}', x=obj.dtype, y=obj.shape, z=obj)
      return f'<jax.Array: type {obj.dtype}, shape {obj.shape}>\n{s}'
    elif isinstance(obj, np.ndarray):
      return f'<ndarray: type {obj.dtype}, shape {obj.shape}>\n{s}'
    return s

  ic.configureOutput(
    includeContext=True, contextAbsPath=True,
    argToStringFunction=arrayAwareToString
  )
  setattr(builtins, 'ic', ic)
except ImportError:  # Graceful fallback if IceCream isn't installed.
  ic = lambda *a: None if not a else (a[0] if len(a) == 1 else a)  # noqa
  setattr(builtins, 'ic', ic)


# https://eli.thegreenplace.net/2015/redirecting-all-kinds-of-stdout-in-python/
from contextlib import contextmanager
import ctypes
import io
import os, sys
import tempfile
import platform


libc = ctypes.CDLL(None)
if platform.system() == 'Darwin':
  c_stdout = ctypes.c_void_p.in_dll(libc, '__stdoutp')
else:
  c_stdout = ctypes.c_void_p.in_dll(libc, 'stdout')

@contextmanager
def stdout_redirector(stream=io.BytesIO()):
  # The original fd stdout points to. Usually 1 on POSIX systems.
  original_stdout_fd = sys.stdout.fileno()

  def _redirect_stdout(to_fd):
    """Redirect stdout to the given file descriptor."""
    # Flush the C-level buffer stdout
    libc.fflush(c_stdout)
    # Flush and close sys.stdout - also closes the file descriptor (fd)
    sys.stdout.close()
    # Make original_stdout_fd point to the same file as to_fd
    os.dup2(to_fd, original_stdout_fd)
    # Create a new sys.stdout that points to the redirected fd
    sys.stdout = io.TextIOWrapper(os.fdopen(original_stdout_fd, 'wb'))

  # Save a copy of the original stdout fd in saved_stdout_fd
  saved_stdout_fd = os.dup(original_stdout_fd)
  try:
    # Create a temporary file and redirect stdout to it
    tfile = tempfile.TemporaryFile(mode='w+b')
    _redirect_stdout(tfile.fileno())
    # Yield to caller, then redirect stdout back to the saved fd
    yield
    _redirect_stdout(saved_stdout_fd)
    # Copy contents of temporary file to the given stream
    tfile.flush()
    tfile.seek(0, io.SEEK_SET)
    stream.write(tfile.read())
  finally:
    tfile.close()
    os.close(saved_stdout_fd)


def _detect_task_type(env_name: str) -> str:
    """Detect task type from environment name for code generation."""
    name_lower = env_name.lower()
    if 'gototarget' in name_lower:
        return 'go_to_target'
    if 'joystick' in name_lower:
        return 'joystick'
    return 'imitation'


def _generate_task_obs_csharp(task_type: str) -> str:
    """Generate C# observation code for task-specific extra dimensions.

    Returns C# code that appends task-specific observations after the base obs.
    These extra dims match what the Python _get_obs() appends beyond get_obs_state().
    """
    if task_type == 'joystick':
        return """
            // Joystick command: 3 dims [lin_vel_x, lin_vel_y, ang_vel_yaw]
            // Must be provided externally (e.g. from Unity Input or NavMesh agent)
            obs[idx++] = joystickCommand[0];
            obs[idx++] = joystickCommand[1];
            obs[idx++] = joystickCommand[2];
"""
    elif task_type == 'go_to_target':
        return """
            // GoToTarget: relative target in root-local frame (3 dims)
            // Compute relative position and yaw from world-frame target
            unsafe
            {
                double rootX = data.qpos[0];
                double rootY = data.qpos[1];
                // Extract root yaw from quaternion [w,x,y,z] = qpos[3:7]
                double w = data.qpos[3], qx = data.qpos[4], qy = data.qpos[5], qz = data.qpos[6];
                double sinyCosp = 2.0 * (w * qz + qx * qy);
                double cosyCosp = 1.0 - 2.0 * (qy * qy + qz * qz);
                double rootYaw = System.Math.Atan2(sinyCosp, cosyCosp);

                // World-frame offset
                double dx = targetPosition.x - rootX;
                double dy = targetPosition.z - rootY;  // Unity Z = MuJoCo Y

                // Rotate to local frame (rotate by -rootYaw)
                double cosY = System.Math.Cos(rootYaw);
                double sinY = System.Math.Sin(rootYaw);
                double localX = cosY * dx + sinY * dy;
                double localY = -sinY * dx + cosY * dy;

                obs[idx++] = (float)localX;
                obs[idx++] = (float)localY;

                // Relative yaw normalized to [-pi, pi]
                double relYaw = targetYaw - rootYaw;
                relYaw = ((relYaw + System.Math.PI) % (2 * System.Math.PI)) - System.Math.PI;
                obs[idx++] = (float)relYaw;
            }
"""
    return ""


def _get_task_extra_params(task_type: str) -> str:
    """Get extra C# method parameters for task-specific observations."""
    if task_type == 'joystick':
        return ", float[] joystickCommand"
    elif task_type == 'go_to_target':
        return ", Vector3 targetPosition, float targetYaw"
    return ""


def _get_task_extra_param_docs(task_type: str) -> str:
    """Get C# XML doc for task-specific extra parameters."""
    if task_type == 'joystick':
        return '\n        /// <param name="joystickCommand">Velocity command [lin_x, lin_y, ang_yaw]</param>'
    elif task_type == 'go_to_target':
        return ('\n        /// <param name="targetPosition">World-space target position</param>'
                '\n        /// <param name="targetYaw">Target yaw angle in radians</param>')
    return ""


def _get_task_controller_fields(task_type: str) -> str:
    """Get C# serialized fields for task-specific controller inputs."""
    if task_type == 'joystick':
        return """
        [Header("Joystick Command")]
        [SerializeField, Tooltip("Velocity command [lin_vel_x, lin_vel_y, ang_vel_yaw]")]
        public float[] joystickCommand = new float[] { 0f, 0f, 0f };
"""
    elif task_type == 'go_to_target':
        return """
        [Header("GoToTarget")]
        [SerializeField, Tooltip("Target position in world space")]
        public Transform targetTransform;

        [SerializeField, Tooltip("Target yaw angle in radians (auto-computed from targetTransform if set)")]
        public float targetYaw = 0f;
"""
    return ""


def _get_task_obs_call_extra_args(task_type: str) -> str:
    """Get extra arguments passed to GetObs() in the controller."""
    if task_type == 'joystick':
        return ", joystickCommand"
    elif task_type == 'go_to_target':
        return ", GetTargetPosition(), GetTargetYaw()"
    return ""


def _get_task_controller_methods(task_type: str) -> str:
    """Get task-specific helper methods for the controller."""
    if task_type == 'go_to_target':
        return """
        #region GoToTarget Helpers

        private Vector3 GetTargetPosition()
        {
            if (targetTransform != null)
                return targetTransform.position;
            return Vector3.zero;
        }

        private float GetTargetYaw()
        {
            if (targetTransform != null)
            {
                // Convert Unity euler Y rotation to MuJoCo yaw (radians)
                return targetTransform.eulerAngles.y * Mathf.Deg2Rad;
            }
            return targetYaw;
        }

        #endregion
"""
    return ""


def _parse_obs_state_regex(source: str, result: dict) -> dict:
    """
    Fallback regex-based parser for get_obs_state function.
    Used when AST parsing fails.
    """
    # Extract function parameters from signature
    sig_match = re.search(r'def\s+get_obs_state\s*\([^)]*\)', source)
    if sig_match:
        sig = sig_match.group(0)
        # Extract parameter names (skip self and data)
        param_matches = re.findall(r'(\w+)\s*:', sig)
        for param in param_matches:
            if param not in ('self', 'data'):
                result['params'].append(param)
    
    # Find jp.hstack or jp.concatenate content
    # Match: jp.hstack([ ... ]) or jp.concatenate([ ... ])
    hstack_match = re.search(r'jp\.(hstack|concatenate)\s*\(\s*\[([^\]]+)\]', source, re.DOTALL)
    if hstack_match:
        content = hstack_match.group(2)
        # Split by commas at the top level (not inside brackets)
        elements = _split_top_level_commas(content)
        
        for elt in elements:
            elt = elt.strip()
            if not elt:
                continue
                
            comp = {'type': 'unknown', 'code': elt, 'comment': ''}
            
            # Parse common patterns
            if 'data.qpos' in elt:
                comp['type'] = 'qpos'
                slice_match = re.search(r'data\.qpos\[([^\]]*)\]', elt)
                if slice_match:
                    comp['slice'] = slice_match.group(1)
            elif 'data.qvel' in elt:
                comp['type'] = 'qvel'
                slice_match = re.search(r'data\.qvel\[([^\]]*)\]', elt)
                if slice_match:
                    comp['slice'] = slice_match.group(1)
            elif 'data.cvel' in elt:
                comp['type'] = 'cvel'
                slice_match = re.search(r'data\.cvel\[([^\]]*)\]', elt)
                if slice_match:
                    comp['slice'] = slice_match.group(1)
                if '.ravel()' in elt or '.flatten()' in elt:
                    comp['ravel'] = True
            elif 'data.cinert' in elt:
                comp['type'] = 'cinert'
                slice_match = re.search(r'data\.cinert\[([^\]]*)\]', elt)
                if slice_match:
                    comp['slice'] = slice_match.group(1)
                if '.ravel()' in elt or '.flatten()' in elt:
                    comp['ravel'] = True
            elif 'data.actuator_force' in elt:
                comp['type'] = 'actuator_force'
            elif 'data.sensordata' in elt:
                comp['type'] = 'sensordata'
                slice_match = re.search(r'data\.sensordata\[([^\]]*)\]', elt)
                if slice_match:
                    comp['slice'] = slice_match.group(1)
            elif 'data.site_xpos' in elt:
                comp['type'] = 'site_xpos'
            elif 'data.site_xmat' in elt:
                comp['type'] = 'site_xmat'
            elif 'data.xpos' in elt:
                comp['type'] = 'xpos'
            elif 'data.xquat' in elt:
                comp['type'] = 'xquat'
            elif re.match(r'^[a-z_][a-z0-9_]*$', elt, re.IGNORECASE):
                # Simple variable name
                comp['type'] = 'variable'
                comp['name'] = elt
            
            result['components'].append(comp)
    
    return result


def _split_top_level_commas(s: str) -> list:
    """Split string by commas, but only at the top level (not inside brackets)."""
    result = []
    current = []
    depth = 0
    
    for char in s:
        if char in '([{':
            depth += 1
            current.append(char)
        elif char in ')]}':
            depth -= 1
            current.append(char)
        elif char == ',' and depth == 0:
            result.append(''.join(current).strip())
            current = []
        else:
            current.append(char)
    
    if current:
        result.append(''.join(current).strip())
    
    return result


def _parse_obs_state_function(get_obs_state_func) -> dict:
    """
    Parse the get_obs_state function to extract observation components.

    Returns a dict with:
        - 'source': original Python source
        - 'components': list of observation component dictionaries
        - 'params': function parameters (excluding self and data)
    """
    result = {
        'source': '',
        'components': [],
        'params': [],
        'end_effector_indices': [],
    }

    try:
        source = inspect.getsource(get_obs_state_func)
        result['source'] = source
    except (OSError, TypeError) as e:
        logging.warning(f"Could not get source for get_obs_state: {e}")
        return result
    
    # Parse AST to extract components
    try:
        # Handle indentation from class methods
        # First, find the minimum indentation of non-empty lines
        lines = source.split('\n')
        min_indent = float('inf')
        for line in lines:
            stripped = line.lstrip()
            if stripped:  # non-empty line
                indent = len(line) - len(stripped)
                min_indent = min(min_indent, indent)
        
        # Remove the common indentation
        if min_indent > 0 and min_indent != float('inf'):
            dedented_lines = []
            for line in lines:
                if line.strip():  # non-empty
                    dedented_lines.append(line[min_indent:] if len(line) >= min_indent else line)
                else:
                    dedented_lines.append('')
            dedented_source = '\n'.join(dedented_lines)
        else:
            dedented_source = source
        
        tree = ast.parse(dedented_source)
    except SyntaxError as e:
        logging.warning(f"SyntaxError parsing get_obs_state source: {e}")
        logging.debug(f"Source that failed to parse:\n{source[:500]}")
        # Fall back to regex-based parsing
        result = _parse_obs_state_regex(source, result)
        return result

    # Find the function definition
    func_def = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == 'get_obs_state':
            func_def = node
            break

    if not func_def:
        logging.warning("Could not find get_obs_state function definition in AST")
        # Fall back to regex-based parsing
        result = _parse_obs_state_regex(source, result)
        return result

    # Extract parameters (excluding self and data)
    for arg in func_def.args.args:
        if arg.arg not in ('self', 'data'):
            result['params'].append(arg.arg)
    
    # Helper to convert AST slice to string representation
    def slice_to_str(slice_node, source_lines=None):
        if isinstance(slice_node, ast.Constant):
            return str(slice_node.value)
        elif isinstance(slice_node, ast.Slice):
            lower = slice_to_str(slice_node.lower) if slice_node.lower else ''
            upper = slice_to_str(slice_node.upper) if slice_node.upper else ''
            return f"{lower}:{upper}"
        elif isinstance(slice_node, ast.Name):
            return slice_node.id
        elif isinstance(slice_node, ast.Attribute):
            return ast.unparse(slice_node)
        elif isinstance(slice_node, ast.BinOp):
            return ast.unparse(slice_node)
        elif isinstance(slice_node, ast.UnaryOp):
            return ast.unparse(slice_node)
        elif slice_node is None:
            return ''
        else:
            return ast.unparse(slice_node)
    
    # Find jp.hstack or jp.concatenate calls to identify observation components
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            # Check if it's jp.hstack, jp.concatenate, or np.concatenate
            func_name = ''
            if isinstance(node.func, ast.Attribute):
                func_name = node.func.attr
            elif isinstance(node.func, ast.Name):
                func_name = node.func.id

            if func_name in ('hstack', 'concatenate', 'stack'):
                # Get the list of arrays being concatenated
                if node.args and isinstance(node.args[0], ast.List):
                    for elt in node.args[0].elts:
                        comp = {'type': 'unknown', 'code': ast.unparse(elt), 'comment': ''}
                        
                        # Analyze the element
                        if isinstance(elt, ast.Subscript):
                            # data.qpos[start:end], data.qvel[start:end], etc.
                            if isinstance(elt.value, ast.Attribute):
                                attr_chain = []
                                current = elt.value
                                while isinstance(current, ast.Attribute):
                                    attr_chain.insert(0, current.attr)
                                    current = current.value
                                if isinstance(current, ast.Name):
                                    attr_chain.insert(0, current.id)
                                
                                full_attr = '.'.join(attr_chain)
                                slice_str = slice_to_str(elt.slice)
                                
                                if 'data.qpos' in full_attr or full_attr == 'data.qpos':
                                    comp['type'] = 'qpos'
                                    comp['slice'] = slice_str
                                elif 'data.qvel' in full_attr or full_attr == 'data.qvel':
                                    comp['type'] = 'qvel'
                                    comp['slice'] = slice_str
                                elif 'data.cvel' in full_attr or full_attr == 'data.cvel':
                                    comp['type'] = 'cvel'
                                    comp['slice'] = slice_str
                                elif 'data.cinert' in full_attr or full_attr == 'data.cinert':
                                    comp['type'] = 'cinert'
                                    comp['slice'] = slice_str
                                elif 'data.actuator_force' in full_attr:
                                    comp['type'] = 'actuator_force'
                                    comp['slice'] = slice_str
                                elif 'data.sensordata' in full_attr:
                                    comp['type'] = 'sensordata'
                                    comp['slice'] = slice_str
                                elif 'data.site_xpos' in full_attr:
                                    comp['type'] = 'site_xpos'
                                    comp['slice'] = slice_str
                                elif 'data.site_xmat' in full_attr:
                                    comp['type'] = 'site_xmat'
                                    comp['slice'] = slice_str
                                elif 'data.xpos' in full_attr:
                                    comp['type'] = 'xpos'
                                    comp['slice'] = slice_str
                                elif 'data.xquat' in full_attr:
                                    comp['type'] = 'xquat'
                                    comp['slice'] = slice_str
                        
                        elif isinstance(elt, ast.Call):
                            # Check for .ravel() or .flatten() calls
                            if isinstance(elt.func, ast.Attribute):
                                if elt.func.attr in ('ravel', 'flatten'):
                                    inner = elt.func.value
                                    if isinstance(inner, ast.Subscript):
                                        if isinstance(inner.value, ast.Attribute):
                                            attr = inner.value.attr
                                            slice_str = slice_to_str(inner.slice)
                                            if attr == 'cvel':
                                                comp['type'] = 'cvel'
                                                comp['slice'] = slice_str
                                                comp['ravel'] = True
                                            elif attr == 'cinert':
                                                comp['type'] = 'cinert'
                                                comp['slice'] = slice_str
                                                comp['ravel'] = True
                        
                        elif isinstance(elt, ast.Name):
                            # Variable reference (e.g., phase, last_act)
                            comp['type'] = 'variable'
                            comp['name'] = elt.id
                        
                        result['components'].append(comp)
                break  # only take the first one found
    
    return result


def _generate_csharp_obs_code(parsed: dict, env, env_name: str, obs_size: int) -> str:
    """Generate C# observation code from parsed get_obs_state function."""
    
    lines = []
    idx_offset = 0
    
    # Extract environment metadata for index resolution
    nq = env.mjx_model.nq if hasattr(env, 'mjx_model') else (env.mj_model.nq if hasattr(env, 'mj_model') else 0)
    nv = env.mjx_model.nv if hasattr(env, 'mjx_model') else (env.mj_model.nv if hasattr(env, 'mj_model') else 0)
    nu = env.mjx_model.nu if hasattr(env, 'mjx_model') else (env.mj_model.nu if hasattr(env, 'mj_model') else 0)
    nbody = env.mjx_model.nbody if hasattr(env, 'mjx_model') else (env.mj_model.nbody if hasattr(env, 'mj_model') else 0)

    # Get end effector indices if available
    end_effector_indices = []
    if hasattr(env, 'end_effector_bodies_index'):
        end_effector_indices = list(env.end_effector_bodies_index)

    for i, comp in enumerate(parsed['components']):
      # comment = f"// Component {i}: {comp['code']}"
      # lines.append(f"            {comment}")
      if comp['type'] == 'qpos':
          slice_str = comp.get('slice', '')
          start, end = _parse_slice(slice_str, nq)
          count = end - start
          lines.append(f"            // qpos[{start}:{end}] -> {count} values")
          lines.append(f"            for (int i = {start}; i < {end}; i++)")
          lines.append(f"            {{")
          lines.append(f"                obs[idx++] = (float)data.qpos[i];")
          lines.append(f"            }}")
          idx_offset += count

      elif comp['type'] == 'qvel':
          slice_str = comp.get('slice', '')
          start, end = _parse_slice(slice_str, nv)
          count = end - start
          lines.append(f"            // qvel[{start}:{end}] -> {count} values")
          lines.append(f"            for (int i = {start}; i < {end}; i++)")
          lines.append(f"            {{")
          lines.append(f"                obs[idx++] = (float)data.qvel[i];")
          lines.append(f"            }}")
          idx_offset += count
          
      elif comp['type'] == 'cvel':
          slice_str = comp.get('slice', '')
          # cvel is 6 values per body (3 angular + 3 linear)
          if 'end_effector' in comp['code'].lower() or 'self.' in slice_str:
              if end_effector_indices:
                  num_bodies = len(end_effector_indices)
                  count = num_bodies * 6
                  lines.append(f"            // cvel for end effector bodies -> {count} values (6 per body)")
                  lines.append(f"            int[] endEffectorIndices = new int[] {{ {', '.join(map(str, end_effector_indices))} }};")
                  lines.append(f"            foreach (int bodyIdx in endEffectorIndices)")
                  lines.append(f"            {{")
                  lines.append(f"                // Angular velocity (3) + Linear velocity (3)")
                  lines.append(f"                for (int j = 0; j < 6; j++)")
                  lines.append(f"                {{")
                  lines.append(f"                    obs[idx++] = (float)data.cvel[bodyIdx * 6 + j];")
                  lines.append(f"                }}")
                  lines.append(f"            }}")
                  idx_offset += count
              else:
                  lines.append(f"            // TODO: cvel with self.end_effector_bodies_index - configure indices")
                  lines.append(f"            // int[] endEffectorIndices = new int[] {{ /* body indices */ }};")
          else:
              lines.append(f"            // TODO: cvel access - {comp['code']}")
              
      elif comp['type'] == 'cinert':
          # cinert excluded from observations — constant derived from model mass
          # properties, Unity float32 serialization causes divergence.
          lines.append(f"            // cinert excluded — constant, causes Unity divergence")
              
      elif comp['type'] == 'actuator_force':
          count = nu
          lines.append(f"            // actuator_force -> {count} values")
          lines.append(f"            for (int i = 0; i < {count}; i++)")
          lines.append(f"            {{")
          lines.append(f"                obs[idx++] = (float)data.actuator_force[i];")
          lines.append(f"            }}")
          idx_offset += count
          
      elif comp['type'] == 'variable':
          var_name = comp.get('name', 'unknown')
          if var_name == 'phase':
              lines.append(f"            // Phase input - passed as parameter")
              lines.append(f"            obs[idx++] = phase;")
              idx_offset += 1
          elif var_name == 'last_act':
              lines.append(f"            // Last action -> {nu} values")
              lines.append(f"            for (int i = 0; i < lastAction.Length; i++)")
              lines.append(f"            {{")
              lines.append(f"                obs[idx++] = lastAction[i];")
              lines.append(f"            }}")
              idx_offset += nu
          else:
              lines.append(f"            // TODO: Variable '{var_name}' - implement as needed")
      else:
          lines.append(f"            // TODO: Unrecognized component - {comp['code']}")
      
      lines.append("")

    return '\n'.join(lines)


def _parse_slice(slice_str: str, max_val: int) -> tuple:
    """Parse a Python slice string and return (start, end) indices."""
    if not slice_str or slice_str == ':':
        return (0, max_val)
    
    # Handle simple integer
    if slice_str.isdigit():
        idx = int(slice_str)
        return (idx, idx + 1)
    
    # Handle slice notation
    if ':' in slice_str:
        parts = slice_str.split(':')
        start_str = parts[0].strip() if parts[0].strip() else '0'
        end_str = parts[1].strip() if len(parts) > 1 and parts[1].strip() else str(max_val)
        
        # Try to evaluate start
        try:
            start = int(start_str)
        except ValueError:
            # Could be an expression like "7"
            try:
                start = eval(start_str)
            except Exception:
                start = 0
        
        # Try to evaluate end
        try:
            end = int(end_str)
        except ValueError:
            try:
                end = eval(end_str)
            except Exception:
                end = max_val
        
        return (start, end)
    
    return (0, max_val)


def _generate_unity_controller_script(
    env_name: str,
    env,
    ckpt_path,
    safe_name: str,
    obs_size: int,
    nq: int,
    nv: int,
    nu: int,
    nbody: int,
    end_effector_indices: list,
    parsed: dict,
    timestamp: str,
    task_type: str = 'imitation',
):
    """
    Generate a complete Unity MonoBehaviour controller script that combines
    the observation computation with ONNX inference using InferenceController.

    This generates a ready-to-use Unity controller.

    Args:
        env_name: Name of the environment
        env: Environment instance
        ckpt_path: Path to save the C# file
        safe_name: Safe version of env_name for C# identifiers
        obs_size: Size of the observation vector
        nq: Number of generalized positions
        nv: Number of generalized velocities
        nu: Number of actuators
        nbody: Number of bodies
        end_effector_indices: List of end effector body indices
        parsed: Parsed observation function data
        timestamp: Generation timestamp
    """
    # Get config values
    action_scale = env._config.action_scale if env and hasattr(env, '_config') else 1.0
    n_substeps = env.n_substeps if env and hasattr(env, 'n_substeps') else 4
    ref_data_len = len(env._config.ref_data) if env and hasattr(env, '_config') and env._config.ref_data else 100
    
    # Build phase computation if needed
    has_phase = 'phase' in parsed.get('params', [])
    has_last_act = 'last_act' in parsed.get('params', [])
    
    # Build GetObs call parameters
    obs_call_params = "MjScene.Instance.Data, MjScene.Instance.Model"
    if has_phase:
        obs_call_params += ", GetPhase()"
    if has_last_act:
        obs_call_params += ", _previousActions"
    # Task-specific extra args
    obs_call_params += _get_task_obs_call_extra_args(task_type)

    # Task-specific controller fields and methods
    task_controller_fields = _get_task_controller_fields(task_type)
    task_controller_methods = _get_task_controller_methods(task_type)
    
    # Determine reference pose array from env's ref_data (A-pose keyframe) or use zeros
    if env and hasattr(env, 'ref_data') and env.ref_data is not None:
        ref_qpos_values = [f"{float(v):.10f}f" for v in env.ref_data[0, :nq]]
        ref_qpos_str = ", ".join(ref_qpos_values)
    else:
        ref_qpos_str = ", ".join(["0.0f"] * nq) if nq > 0 else "0.0f"

    # Determine reference velocity array from env's ref_data (A-pose keyframe) or use zeros
    if env and hasattr(env, 'ref_data') and env.ref_data is not None:
        ref_qvel_values = [f"{float(v):.10f}f" for v in env.ref_data[0, nq:nq+nv]]
        ref_qvel_str = ", ".join(ref_qvel_values)
    else:
        ref_qvel_str = ", ".join(["0.0f"] * nv) if nv > 0 else "0.0f"

    # Determine default pose array from env's init_q (A-pose keyframe) or use zeros
    if env and hasattr(env, '_init_q') and env._init_q is not None:
        default_pose_values = [f"{float(v):.10f}f" for v in env._init_q[7:]]
        default_pose_str = ", ".join(default_pose_values)
    elif env and hasattr(env, '_default_pose') and env._default_pose is not None:
        default_pose_values = [f"{float(v):.10f}f" for v in env._default_pose[7:]]
        default_pose_str = ", ".join(default_pose_values)
    else:
        default_pose_str = ", ".join(["0.0f"] * (nq - 7)) if (nq - 7) > 0 else "0.0f"
    
    controller_code = f"""// Auto-generated Unity controller for {env_name}
// Generated on: {timestamp}
// Environment: {env_name}
// Model dimensions: nq={nq}, nv={nv}, nu={nu}, nbody={nbody}
// Action scale: {action_scale}
// Control every N frames: {n_substeps}
// Reference animation nb keyframes: {ref_data_len}
//
// This controller combines observation computation with ONNX inference
// using Unity's InferenceEngine (Sentis). Attach this MonoBehaviour to a
// GameObject that has access to a MuJoCo scene.

using Mujoco;
using System;
using System.Collections.Generic;
using System.Linq;
using UnityEngine;
using UnityEngine.Assertions;

namespace {safe_name}Controller
{{
    /// <summary>
    /// Auto-generated controller for {env_name} environment.
    /// Combines observation computation with neural network inference.
    /// </summary>
    public class {safe_name}Controller : MonoBehaviour
    {{
        #region Configuration Fields
        
        [Header("Mujoco Scene Control")]
        [SerializeField, Tooltip("Reset the scene")]
        private bool reset = false;
        
        [SerializeField, Tooltip("Reset the scene every N control steps (0 = never)")]
        private int resetEveryNSteps = 0;
        
        [Header("Observations")]
        [SerializeField, Tooltip("The root transform of the observed bodies")]
        protected Transform rootTransform;
        
        [SerializeField, Tooltip("Observation noise added to qpos")]
        private float observationQPosNoise = 0.0f;
        
        [SerializeField, Tooltip("Observation noise added to qvel")]
        private float observationQVelNoise = 0.0f;
        
        [SerializeField, Tooltip("Print observations to console")]
        public bool printObservations = false;
        
        [SerializeField, Tooltip("Number of keyframes in reference animation")]
        public int referenceAnimationNbKeyframes = {ref_data_len};
        
        [Tooltip("Names of bodies to observe (matching MuJoCo model)")]
        public string[] observedBodiesNames = new string[] {{
            {', '.join([f'"{name}"' for name in env.end_effector_bodies_names]) if env and hasattr(env, 'end_effector_bodies_names') else '"root"'}
        }};
        
        [Header("Controller")]
        [SerializeField, Tooltip("Enable neural network control")]
        private bool controlActuators = true;
        
        [SerializeField, Tooltip("Control every N simulation frames")]
        private int controlEveryNFrames = {n_substeps};
        
        [SerializeField, Tooltip("Print actions to console")]
        public bool printActions = false;
        
        [SerializeField, Tooltip("Use residual control (add actions to previous)")]
        public bool residualCtrl = false;
        
        [Header("Neural Network")]
        [SerializeField, Tooltip("ONNX model asset")]
        private Unity.InferenceEngine.ModelAsset m_Model;
        
        [SerializeField, Tooltip("Input tensor name in ONNX model")]
        public string modelInputName = "obs";
        
        [SerializeField, Tooltip("Output tensor name in ONNX model")]
        public string modelOutputName = "continuous_actions";
        
        [SerializeField, Tooltip("Scale factor for actions")]
        public double actionScale = {action_scale};
        
        [Header("Reset Configuration")]
        [SerializeField, Tooltip("Reset to reference pose on start")]
        private bool resetReferencePose = true;
        
        [SerializeField, Tooltip("Noise added to qpos on reset")]
        private float resetQPosNoise = 0.0f;
        
        [SerializeField, Tooltip("Noise added to qvel on reset")]
        private float resetQVelNoise = 0.0f;
{task_controller_fields}
        #endregion

        #region Private Fields
        
        private bool _initialized = false;
        private float _currentFrame = 0;
        private float _currentCtrlStep = 0;
        private float[] _previousActions;
        private MjBody[] _observedBodies;
        private MjFreeJoint _observedFreeJoint;
        
        // Inference controller
        private InferenceController m_InferenceController = new InferenceController();
        
        // Default pose (qpos values for neutral stance)
        private double[] _defaultPose = new double[] {{ {default_pose_str} }};
        
        // Reference pose for reset (set via Inspector or code)
        public double[] refQPos = new double[] {{ {ref_qpos_str} }};
        public double[] refQVel = new double[] {{ {ref_qvel_str} }};
        
        #endregion
        
        #region Public Properties
        
        /// <summary>
        /// The ONNX model asset. Setting this will reinitialize the inference engine.
        /// </summary>
        public Unity.InferenceEngine.ModelAsset Model
        {{
            get {{ return m_Model; }}
            set {{ m_Model = value; m_InferenceController.SetupInferenceEngine(); }}
        }}
        
        #endregion
        
        #region Unity Lifecycle
        
        private unsafe void Awake()
        {{
            // Initialize inference controller
            m_InferenceController.m_Model = m_Model;
            m_InferenceController.m_inputName = modelInputName;
            m_InferenceController.m_outputName = modelOutputName;
            m_InferenceController.SetupInferenceEngine();
            
            // Initialize default arrays if not set
            if (refQPos == null || refQPos.Length == 0)
            {{
                refQPos = new double[{nq}];
            }}
            if (refQVel == null || refQVel.Length == 0)
            {{
                refQVel = new double[{nv}];
            }}
            
            if (MjScene.InstanceExists)
            {{
                MjScene.Instance.postInitEvent += (_, _) => OnPostInit();
            }}
            else
            {{
                throw new Exception("No MjScene.Instance found. Ensure MuJoCo scene is set up.");
            }}
        }}
        
        private void OnValidate()
        {{
            if (_initialized && reset)
            {{
                ResetSimulation();
            }}
        }}
        
        #endregion
        
        #region Initialization
        
        private unsafe void OnPostInit()
        {{
            if (MjScene.Instance.Model == null)
            {{
                throw new Exception("MjScene.Instance.Model is null");
            }}
            
            if (MjScene.Instance.Data == null)
            {{
                throw new Exception("MjScene.Instance.Data is null");
            }}
            
            // Filter and cache observed bodies
            _observedBodies = FilterBodies(observedBodiesNames);
            _observedFreeJoint = rootTransform?.GetComponentInChildren<MjFreeJoint>();
            
            // Initialize previous actions array
            _previousActions = new float[MjScene.Instance.Model->nu];
            
            // Perform initial reset
            ResetSimulation();
            
            // Validate observation size
            if (controlActuators)
            {{
                var testObs = GetObs();
                Assert.AreEqual({safe_name}Observation.ObservationSize, testObs.Length,
                    $"Observation size mismatch: expected {{{safe_name}Observation.ObservationSize}}, got {{testObs.Length}}");
                
                var testActions = m_InferenceController.Infer(testObs);
                Assert.AreEqual(MjScene.Instance.Model->nu, testActions.Length,
                    $"Action size mismatch: expected {{MjScene.Instance.Model->nu}}, got {{testActions.Length}}");
            }}
            
            // Subscribe to control callback
            MjScene.Instance.preUpdateEvent += (_, _) => OnPreUpdate();
            MjScene.Instance.ctrlCallback += (_, _) => OnCtrl();
            
            _initialized = true;
            Debug.Log($"{safe_name}Controller initialized successfully.");
        }}
        
        #endregion
        
        #region Body Filtering
        
        protected MjBody[] FilterBodies(string[] names)
        {{
            if (rootTransform == null)
            {{
                Debug.LogWarning("rootTransform is not set. Cannot filter bodies.");
                return new MjBody[0];
            }}
            
            MjBody[] candidates = rootTransform.GetComponentsInChildren<MjBody>()
                .Where(mjb => !mjb.GetComponentInDirectChildren<MjFreeJoint>())
                .ToArray();
            
            List<MjBody> bodies = new List<MjBody>();
            
            foreach (string bodyname in names)
            {{
                if (bodyname == "root")
                {{
                    var rootBody = rootTransform.GetComponent<MjBody>();
                    if (rootBody != null)
                        bodies.Add(rootBody);
                }}
                else
                {{
                    var match = candidates.FirstOrDefault(x => x.name.Contains(bodyname));
                    if (match != null)
                        bodies.Add(match);
                    else
                        Debug.LogWarning($"Body '{{bodyname}}' not found in model.");
                }}
            }}
            
            return bodies.OrderBy(x => x.MujocoId).ToArray();
        }}
        
        #endregion
        
        #region Phase Computation
        
        /// <summary>
        /// Compute phase observation with positional encoding.
        /// </summary>
        protected float[] GetPhase()
        {{
            if (_currentCtrlStep >= referenceAnimationNbKeyframes)
                _currentCtrlStep = 0;
            
            float phase = _currentCtrlStep / referenceAnimationNbKeyframes;
            int numPhaseEncoding = 4;
            
            float[] phaseObs = new float[1 + 2 * numPhaseEncoding];
            phaseObs[0] = phase;
            
            for (int i = 0; i < numPhaseEncoding; i++)
            {{
                float peScale = 2.0f * Mathf.PI * Mathf.Pow(2.0f, i);
                float peVal = phase * peScale;
                phaseObs[1 + i] = Mathf.Sin(peVal);
                phaseObs[1 + numPhaseEncoding + i] = Mathf.Cos(peVal);
            }}
            
            return phaseObs;
        }}
        
        #endregion
        
        #region Observation
        
        /// <summary>
        /// Compute the observation vector for neural network input.
        /// </summary>
        private unsafe float[] GetObs()
        {{
            // Use the auto-generated observation function
            return {safe_name}Observation.GetObs({obs_call_params});
        }}
        
        #endregion
        
        #region Control
        
        private unsafe void OnPreUpdate()
        {{
            if (!_initialized) return;
            
            // Check for periodic reset
            if (resetEveryNSteps > 0 && (_currentFrame % (controlEveryNFrames * resetEveryNSteps) == 0))
            {{
                ResetSimulation();
            }}
        }}
        
        private unsafe void OnCtrl()
        {{
            if (!_initialized) return;
            
            if (controlActuators && (_currentFrame % controlEveryNFrames == 0))
            {{
                // Get observations and run inference
                float[] obs = GetObs();
                float[] actions = m_InferenceController.Infer(obs);
                
                // Apply actions to actuators
                for (int i = 0; i < actions.Length; i++)
                {{
                    double ctrl = _defaultPose[i] + actionScale * actions[i];
                    
                    if (residualCtrl && _previousActions != null)
                    {{
                        ctrl += _previousActions[i];
                    }}
                    
                    MjScene.Instance.Data->ctrl[i] = ctrl;
                }}
                
                // Update actuator GameObjects
                foreach (var actuator in FindObjectsByType<MjActuator>(FindObjectsSortMode.None))
                {{
                    actuator.Control = (float)MjScene.Instance.Data->ctrl[actuator.MujocoId];
                }}
                
                if (printActions)
                {{
                    Debug.Log($"Step {{_currentCtrlStep}}: actions = {{string.Join(", ", actions.Take(10))}}...");
                }}
                
                if (printObservations)
                {{
                    Debug.Log($"Step {{_currentCtrlStep}}: obs = {{string.Join(", ", obs.Take(10))}}...");
                }}
                
                _previousActions = actions;
                _currentCtrlStep++;
            }}
            
            _currentFrame++;
        }}
        
        #endregion
        
        #region Reset
        
        private unsafe void SetMjKeyframe(double[] qpos, double[] qvel)
        {{
            for (int i = 0; i < qpos.Length && i < MjScene.Instance.Model->nq; i++)
            {{
                MjScene.Instance.Data->qpos[i] = qpos[i] + UnityEngine.Random.Range(-resetQPosNoise, resetQPosNoise);
            }}
            
            for (int i = 0; i < qvel.Length && i < MjScene.Instance.Model->nv; i++)
            {{
                MjScene.Instance.Data->qvel[i] = qvel[i] + UnityEngine.Random.Range(-resetQVelNoise, resetQVelNoise);
            }}
            
            // Set ctrl from qpos (skip free joint positions)
            for (int i = 7; i < qpos.Length && (i - 7) < MjScene.Instance.Model->nu; i++)
            {{
                MjScene.Instance.Data->ctrl[i - 7] = MjScene.Instance.Data->qpos[i];
            }}
        }}
        
        public unsafe void SetRefPose()
        {{
            SetMjKeyframe(refQPos, refQVel);
            MujocoLib.mj_forward(MjScene.Instance.Model, MjScene.Instance.Data);
        }}
        
        public unsafe void ResetSimulation()
        {{
            if (MjScene.Instance.Data == null)
            {{
                Debug.LogWarning("MjScene.Instance.Data is null, skipping reset");
                return;
            }}
            
            MujocoLib.mj_resetData(MjScene.Instance.Model, MjScene.Instance.Data);
            
            // Reset actuators
            foreach (var actuator in FindObjectsByType<MjActuator>(FindObjectsSortMode.None))
            {{
                MjScene.Instance.Data->ctrl[actuator.MujocoId] = 0.0;
                actuator.Control = 0.0f;
            }}
            
            // Reset previous actions
            if (_previousActions != null)
            {{
                for (int i = 0; i < _previousActions.Length; i++)
                    _previousActions[i] = 0.0f;
            }}
            
            if (resetReferencePose && refQPos != null && refQPos.Length > 0)
            {{
                SetRefPose();
            }}
            else
            {{
                MujocoLib.mj_kinematics(MjScene.Instance.Model, MjScene.Instance.Data);
            }}
            
            _currentFrame = 0;
            _currentCtrlStep = 0;
            MjScene.Instance.SyncUnityToMjState();
            reset = false;
        }}
        
        #endregion
{task_controller_methods}
    }}
}}

/*
SETUP INSTRUCTIONS:
===================

1. Add InferenceController.cs to your Unity project (same folder or Scripts folder)

2. Add this controller script to a GameObject in your scene

3. Configure the following in the Inspector:
   - Root Transform: Drag the root body of your MuJoCo model
   - M_Model: Assign your exported ONNX model asset
   - Model Input Name: Usually "obs" or "obs_0"  
   - Model Output Name: Usually "continuous_actions" or "deterministic_continuous_actions"
   - Action Scale: {action_scale}
   - Control Every N Frames: {n_substeps}
   
4. Set refQPos and refQVel arrays in code or via a custom editor for reset pose

5. Ensure MjScene is configured in your Unity scene with the matching MJCF model

DEPENDENCIES:
- Unity MuJoCo plugin (Mujoco namespace)
- Unity InferenceEngine/Sentis (Unity.InferenceEngine namespace)
- InferenceController.cs script
- {safe_name}Observation.cs (generated observation class)
*/
"""

    # Save controller file
    controller_path = ckpt_path / f"{env_name}_Controller.cs"
    with open(controller_path, 'w', encoding='utf-8') as f:
        f.write(controller_code)
    
    logging.info(f"C# controller saved to {controller_path}")


def generate_unity_controller(env_name: str, env, ckpt_path, obs_size: int):
    """
    Generate a C# controller for Unity by parsing env.get_obs_state().
    
    This function parses the Python get_obs_state function and generates equivalent
    C# code that accesses MuJoCo data structures in the same way.
    
    Args:
        env_name: Name of the environment
        env: Environment instance
        ckpt_path: Path to save the C# file
        obs_size: Size of the observation vector
    """
    # Parse the get_obs_state function
    parsed = _parse_obs_state_function(env.get_obs_state)
    
    # Get environment metadata
    nq = nv = nu = nbody = 0
    end_effector_indices = []
    if env is not None:
        model = getattr(env, 'mjx_model', None) or getattr(env, 'mj_model', None)
        if model is not None:
            nq = model.nq
            nv = model.nv
            nu = model.nu
            nbody = model.nbody
        if hasattr(env, 'end_effector_bodies_index'):
            end_effector_indices = list(env.end_effector_bodies_index)
    
    # Generate source comments
    obs_comments = []
    if parsed['source']:
        obs_comments.append("        // Source get_obs_state function from Python:")
        for line in parsed['source'].split('\n'):
            obs_comments.append(f"        // {line}")
    
    # Generate the observation computation code
    if parsed['components'] and env is not None:
        obs_computation = _generate_csharp_obs_code(parsed, env, env_name, obs_size)
    else:
        obs_computation = """            // Could not auto-generate observation code.
            // Please implement based on the Python source above.
            // Common MuJoCo data fields:
            // - data.qpos: generalized positions (nq values)
            // - data.qvel: generalized velocities (nv values)
            // - data.cvel: body cartesian velocities (nbody * 6 values: 3 angular + 3 linear)
            // - data.cinert: body composite inertias (nbody * 10 values)
            // - data.actuator_force: actuator forces (nu values)
            // - data.sensordata: sensor outputs"""

    # Detect task type for extra observation dimensions
    task_type = _detect_task_type(env_name)

    # Build parameter string for additional inputs
    extra_params = ""
    extra_param_docs = ""
    for param in parsed['params']:
        if param == 'phase':
            extra_params += ", float[] phase"
            extra_param_docs += "\n        /// <param name=\"phase\">Phase value for gait cycle</param>"
        elif param == 'last_act':
            extra_params += ", float[] lastAction"
            extra_param_docs += "\n        /// <param name=\"lastAction\">Previous action array</param>"
        else:
            extra_params += f", float[] {param}"
            extra_param_docs += f"\n        /// <param name=\"{param}\">{param} parameter</param>"

    # Task-specific extra params (Joystick command, GoToTarget target)
    extra_params += _get_task_extra_params(task_type)
    extra_param_docs += _get_task_extra_param_docs(task_type)
    task_obs_code = _generate_task_obs_csharp(task_type)

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    safe_name = env_name.replace('-', '_').replace('.', '_')
    csharp_code = f"""// Auto-generated observation function for {env_name}
// Generated on: {timestamp}
// Environment: {env_name}
// Observation size: {obs_size}
// Model dimensions: nq={nq}, nv={nv}, nu={nu}, nbody={nbody}
// End effector body indices: [{', '.join(map(str, end_effector_indices))}]
// Reference animation: {env._config.ref_data}
// Reference animation nb keyframes: {len(env._config.ref_data)}
// Action scale: {env._config.action_scale}
// Control every N frames: {env.n_substeps if env and hasattr(env, 'n_substeps') else 1}

using UnityEngine;
using Mujoco;
using System;

namespace {safe_name}Controller
{{
    /// <summary>
    /// Controller for {env_name} environment.

    /// </summary>
    public class {safe_name}Observation
    {{
        /// This function computes the observation vector used as input to the neural network policy.
        /// Generated from Python get_obs_state function.

        // Model dimensions
        public const int NQ = {nq};  // Number of generalized positions
        public const int NV = {nv};  // Number of generalized velocities
        public const int NU = {nu};  // Number of actuators
        public const int NBODY = {nbody};  // Number of bodies
        
        // Observation size
        public const int ObservationSize = {obs_size};
        
        // End effector body indices
        public static readonly int[] EndEffectorIndices = new int[] {{ {', '.join(map(str, end_effector_indices))} }};
        
        {chr(10).join(obs_comments)}
        
        /// <summary>
        /// Compute the observation vector from MuJoCo data.
        /// </summary>
        /// <param name="data">MuJoCo MjData instance</param>
        /// <param name="model">MuJoCo MjModel instance</param>{extra_param_docs}
        /// <returns>Observation vector of size {obs_size}</returns>
        public static float[] GetObs(MjData data, MjModel model{extra_params})
        {{
            float[] obs = new float[ObservationSize];
            int idx = 0;
            
{obs_computation}
{task_obs_code}
            // Verify observation size
            if (idx != ObservationSize)
            {{
                Debug.LogWarning($"Observation size mismatch: expected {{ObservationSize}}, got {{idx}}");
            }}
            
            return obs;
        }}
    }}
}}

/*
USAGE IN UNITY:
===============

1. Add this script to your Unity project alongside the MuJoCo plugin
2. Call GetObs() with MuJoCo data to compute the observation vector
3. Feed the observation to Unity Sentis ONNX model for inference

Example Controller:
-------------------
using UnityEngine;
using Unity.Sentis;
using Mujoco;

public class {safe_name}Controller : MonoBehaviour
{{
    public ModelAsset modelAsset;
    private IWorker worker;
    private MjScene mjScene;
    
    // State for observation
    private float phase = 0f;
    private float[] lastAction;
    
    void Start()
    {{
        // Load ONNX model with Unity Sentis
        var model = ModelLoader.Load(modelAsset);
        worker = WorkerFactory.CreateWorker(BackendType.GPUCompute, model);
        
        // Get MuJoCo scene
        mjScene = FindObjectOfType<MjScene>();
        
        // Initialize last action
        lastAction = new float[{safe_name}Observation.NU];
    }}
    
    void FixedUpdate()
    {{
        unsafe
        {{
            // Get MuJoCo data pointers
            var data = mjScene.Data;
            var model = mjScene.Model;
            
        // Get observation
            float[] obs = {safe_name}Observation.GetObservation(data, model, phase, lastAction);
        
        // Create tensor for Sentis
        using var input = new TensorFloat(new TensorShape(1, obs.Length), obs);
        
        // Run inference
        worker.Execute(input);
        var output = worker.PeekOutput() as TensorFloat;
            output.CompleteOperationsAndDownload();
            
            // Apply actions to MuJoCo actuators
            for (int i = 0; i < {safe_name}Observation.NU; i++)
            {{
                data->ctrl[i] = defaultPose[i] + output[i] * actionScale;
                lastAction[i] = output[i];
            }}
            
            // Update phase (adjust rate based on your gait)
            phase = (phase + Time.fixedDeltaTime) % 1.0f;
        }}
    }}
    
    void OnDestroy()
    {{
        worker?.Dispose();
    }}
}}

MUJOCO DATA FIELDS REFERENCE:
-----------------------------
- data.qpos[nq]: Generalized positions (joint angles + free joint positions/orientations)
- data.qvel[nv]: Generalized velocities
- data.cvel[nbody*6]: Body cartesian velocities (3 angular + 3 linear per body)
- data.cinert[nbody*10]: Body composite inertias (mass + 3 center + 6 inertia per body)
- data.actuator_force[nu]: Actuator forces
- data.sensordata[nsensordata]: Sensor outputs
- data.site_xpos[nsite*3]: Site positions
- data.site_xmat[nsite*9]: Site rotation matrices (3x3 row-major)
- data.xpos[nbody*3]: Body positions
- data.xquat[nbody*4]: Body orientations (quaternion w,x,y,z)
*/
"""
    
    # Save C# observation file
    cs_path = ckpt_path / f"{env_name}_Observation.cs"
    with open(cs_path, 'w', encoding='utf-8') as f:
        f.write(csharp_code)
    
    logging.info(f"C# observation function saved to {cs_path}")

    # Generate the full Unity controller
    _generate_unity_controller_script(
        env_name=env_name,
        env=env,
        ckpt_path=ckpt_path,
        safe_name=safe_name,
        obs_size=obs_size,
        nq=nq,
        nv=nv,
        nu=nu,
        nbody=nbody,
        end_effector_indices=end_effector_indices,
        parsed=parsed,
        timestamp=timestamp,
        task_type=task_type,
    )

    # Reference / default-pose strings for Unity scene creation.
    # Without these, CreateScenesFromMjcf.FillStringDefaults silently substitutes
    # hardcoded WalkCycleNeutral_MM_mink values — wrong skeleton and wrong motion
    # for every non-MM-Neutral run.
    if env and hasattr(env, 'ref_data') and env.ref_data is not None:
        ref_qpos_csv = ", ".join(f"{float(v):.6f}" for v in env.ref_data[0, :nq])
        ref_qvel_csv = ", ".join(f"{float(v):.6f}" for v in env.ref_data[0, nq:nq+nv])
    else:
        ref_qpos_csv = ""
        ref_qvel_csv = ""

    if env and hasattr(env, '_init_q') and env._init_q is not None:
        default_pose_csv = ", ".join(f"{float(v):.6f}" for v in env._init_q[7:])
    elif env and hasattr(env, '_default_pose') and env._default_pose is not None:
        default_pose_csv = ", ".join(f"{float(v):.6f}" for v in env._default_pose[7:])
    else:
        default_pose_csv = ""

    n_substeps_val = env.n_substeps if env and hasattr(env, 'n_substeps') else 1

    # Detect training type for Unity scene creation (amp / deepmimic / joystick).
    # Falls back to task_type when env name doesn't disambiguate.
    if 'AMP' in env_name:
        training_type = 'amp'
    elif 'Joystick' in env_name:
        training_type = 'joystick'
    elif 'DeepMimic' in env_name:
        training_type = 'deepmimic'
    else:
        training_type = task_type

    # Save metadata as JSON
    metadata_dict = {
        'date': str(datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        'environment_name': env_name,
        'task_type': task_type,
        'training_type': training_type,
        'ctrl_dt': env.dt if env and hasattr(env, 'dt') else 0.02,
        'sim_dt': env.sim_dt if env and hasattr(env, 'sim_dt') else 0.02,
        'n_substeps': n_substeps_val,
        'control_every_n_frames': n_substeps_val,
        'impl': env._config.impl if env and hasattr(env, '_config') else 'mjtSIM_DEFAULT',
        'mjcf_file': env._config.mjcf_file if env and hasattr(env, '_config') else 'unknown',
        'ref_data': env._config.ref_data if env and hasattr(env, '_config') else 'unknown',
        'ref_nb_keyframes': len(env.ref_data) if env and hasattr(env, 'ref_data') else 0,
        'ref_qpos': ref_qpos_csv,
        'ref_qvel': ref_qvel_csv,
        'default_pose': default_pose_csv,
        'model_dimensions': {
            'nq': nq,
            'nv': nv,
            'nu': nu,
            'nbody': nbody,
        },
        'nq': nq,
        'nv': nv,
        'nu': nu,
        'nbody': nbody,
        'observation_size': obs_size,
        'end_effector_bodies_names': env.end_effector_bodies_names,
        'observed_bodies_names': env.end_effector_bodies_names,
        'observation_params': parsed['params'],
        'action_scale': env._config.action_scale if env and hasattr(env, '_config') else 1.0,
    }
    
    json_path = ckpt_path / f"{env_name}_metadata.json"
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(metadata_dict, f, indent=2)
    
    logging.info(f"Metadata JSON saved to {json_path}")


def convert_brax_to_onnx(
    env_name: str,
    env,
    ppo_params,
    params,
    ckpt_path: str,
    validate: bool = True,
    extra_metadata: dict = None,
):
    """
    Convert a Brax PPO network to ONNX format.

    Args:
        env_name: Name of the environment
        env_cfg: The Brax environment configuration
        ppo_params: PPO configuration parameters
        params: Trained policy parameters
        ckpt_path: Path to save the ONNX model
        validate: Whether to validate the conversion with a video rollout
    """
    # Lazy import: the TF/ONNX export stack is only required here, so a broken
    # or absent TensorFlow install cannot block training (see note at the top
    # of this module). Keep these local to the function.
    import onnx  # noqa: PLC0415
    import onnxruntime as rt  # noqa: PLC0415
    import tensorflow as tf  # noqa: PLC0415
    import tf2onnx  # noqa: PLC0415
    from tensorflow.keras import layers  # noqa: PLC0415

    logging.info(" === EXPORT ONNX === ")

    obs_size = env.observation_size
    act_size = env.action_size
    logging.info(f'Observation size: {obs_size}')
    logging.info(f'Action size: {act_size}')

    # Handle dict vs int obs_size
    if isinstance(obs_size, dict):
        obs_size_int = obs_size["state"][0]
    else:
        obs_size_int = obs_size

    # Extract mean and std for normalization
    mean = params[0].mean["state"]
    std = params[0].std["state"]
    mean_std = (tf.convert_to_tensor(mean), tf.convert_to_tensor(std))
    
    # Define TensorFlow MLP model
    class MLP(tf.keras.Model):
        def __init__(
            self,
            layer_sizes,
            activation=tf.nn.relu,
            kernel_init="lecun_uniform",
            activate_final=False,
            bias=True,
            layer_norm=False,
            mean_std=None,
        ):
            super().__init__()

            self.layer_sizes = layer_sizes
            self.activation = activation
            self.kernel_init = kernel_init
            self.activate_final = activate_final
            self.bias = bias
            self.layer_norm = layer_norm

            if mean_std is not None:
                self.mean = tf.Variable(mean_std[0], trainable=False, dtype=tf.float32)
                self.std = tf.Variable(mean_std[1], trainable=False, dtype=tf.float32)
            else:
                self.mean = None
                self.std = None

            self.mlp_block = tf.keras.Sequential(name="MLP_0")
            for i, size in enumerate(self.layer_sizes):
                dense_layer = layers.Dense(
                    size,
                    activation=self.activation,
                    kernel_initializer=self.kernel_init,
                    name=f"hidden_{i}",
                    use_bias=self.bias,
                )
                self.mlp_block.add(dense_layer)
                if self.layer_norm:
                    self.mlp_block.add(layers.LayerNormalization(name=f"layer_norm_{i}"))
            if not self.activate_final and self.mlp_block.layers:
                if hasattr(self.mlp_block.layers[-1], 'activation') and self.mlp_block.layers[-1].activation is not None:
                    self.mlp_block.layers[-1].activation = None

            self.submodules = [self.mlp_block]

        def call(self, inputs):
            if isinstance(inputs, list):
                inputs = inputs[0]
            if self.mean is not None and self.std is not None:
                inputs = (inputs - self.mean) / self.std
            logits = self.mlp_block(inputs)
            loc, _ = tf.split(logits, 2, axis=-1)
            return tf.tanh(loc)

    def make_policy_network(
        param_size,
        mean_std,
        hidden_layer_sizes=[256, 256],
        activation=tf.nn.relu,
        kernel_init="lecun_uniform",
        layer_norm=False,
    ):
        policy_network = MLP(
            layer_sizes=list(hidden_layer_sizes) + [param_size],
            activation=activation,
            kernel_init=kernel_init,
            layer_norm=layer_norm,
            mean_std=mean_std,
        )
        return policy_network

    # Create TensorFlow policy network
    tf_policy_network = make_policy_network(
        param_size=act_size * 2,
        mean_std=mean_std,
        hidden_layer_sizes=ppo_params.network_factory.policy_hidden_layer_sizes,
        activation=tf.nn.swish,
    )

    # Build the model with example input
    example_input = tf.zeros((1, obs_size_int))
    example_output = tf_policy_network(example_input)
    logging.info(f"TF model output shape: {example_output.shape}")

    # Transfer weights from JAX to TensorFlow
    def transfer_weights(jax_params, tf_model):
        """
        Transfer weights from a JAX parameter dictionary to the TensorFlow model.

        Parameters:
        - jax_params: dict
          Nested dictionary with structure {block_name: {layer_name: {params}}}.
        - tf_model: tf.keras.Model
          An instance of the adapted MLP model containing named submodules and layers.
        """
        for layer_name, layer_params in jax_params.items():
            try:
                tf_layer = tf_model.get_layer("MLP_0").get_layer(name=layer_name)
            except ValueError:
                logging.warning(f"Layer {layer_name} not found in TensorFlow model.")
                continue
            if isinstance(tf_layer, tf.keras.layers.Dense):
                kernel = np.array(layer_params['kernel'])
                bias = np.array(layer_params['bias'])
                logging.info(f"Transferring Dense layer {layer_name}, kernel shape {kernel.shape}, bias shape {bias.shape}")
                tf_layer.set_weights([kernel, bias])
            else:
                logging.warning(f"Unhandled layer type in {layer_name}: {type(tf_layer)}")
        logging.info("Weights transferred successfully.")

    def extract_policy_params(p):
        """Extract policy parameters from params structure."""
        policy = getattr(p, 'policy', p)
        return policy.get('params') if isinstance(policy, dict) else None

    # Transfer weights - try different parameter extraction methods
    policy_params = extract_policy_params(params[1])
    if policy_params is None:
        # Fallback to direct params access
        policy_params = params[1].get('params', params[1])

    transfer_weights(policy_params, tf_policy_network)

    # Test the TensorFlow model
    test_input = [np.ones((1, obs_size_int), dtype=np.float32)]
    tensorflow_pred = tf_policy_network(test_input)[0]
    logging.info(f"TensorFlow prediction: {tensorflow_pred}")

    # Define input signature and convert to ONNX
    # Batch dim is None → tf2onnx exports it as symbolic ('batch'), so the
    # runtime can batch all controlled characters into a single session.run().
    # See docs/architecture/MULTI_INFERENCE_SCALING.md for why this matters.
    spec = [tf.TensorSpec(shape=(None, obs_size_int), dtype=tf.float32, name="obs")]
    tf_policy_network.output_names = ['continuous_actions']

    # Save ONNX model with environment name
    # Extract mjcf and ref_data names for filename
    mjcf_name = env._config.mjcf_file.split('/')[-1].replace('.xml', '') if env and hasattr(env, '_config') else 'unknown'
    ref_data_cfg = env._config.ref_data if env and hasattr(env, '_config') else None
    if isinstance(ref_data_cfg, (list, tuple)):
        ref_name = f"diverse_{len(ref_data_cfg)}motions"
    elif ref_data_cfg:
        ref_name = ref_data_cfg.split('/')[-1].replace('.csv', '')
    else:
        ref_name = 'noref'
    timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    output_path = str(ckpt_path / f"{timestamp}-{env_name}-{mjcf_name}-{ref_name}.onnx")
    model_proto, _ = tf2onnx.convert.from_keras(
        tf_policy_network,
        input_signature=spec,
        opset=11,
        output_path=output_path
    )

    # Add metadata for Unity Sentis
    onnx_model = onnx.load(output_path)

    # Extract environment metadata
    metadata = {
        'date': datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'environment_name': env_name,
        'sim_dt': str(env.sim_dt),
        'ctrl_dt': str(env.dt),
        'n_substeps': str(env.n_substeps if env and hasattr(env, 'n_substeps') else 1),
        'impl': env._config.impl,
        'mjcf_file': env._config.mjcf_file,
        'ref_data': str(env._config.ref_data),
        'ref_nb_keyframes': str(len(env.ref_data)) if env and hasattr(env, 'ref_data') else '0',
        'observation_size': str(obs_size_int),
        'end_effector_bodies_names': str(env.end_effector_bodies_names),
        # 'GetObs': get_obs,  # TODO: C# observation function in ONNX metadata
        'action_size': str(act_size),
        'action_scale': str(env._config.action_scale) if env and hasattr(env, '_config') else '1.0',
        'action_repeat': str(ppo_params.action_repeat),
        'num_training_steps': str(ppo_params.num_timesteps),
        'episode_length': str(ppo_params.episode_length),
        'policy_layers': str(ppo_params.network_factory.policy_hidden_layer_sizes),
        'normalize_observations': str(ppo_params.normalize_observations),
    }

    if extra_metadata:
        for key, value in extra_metadata.items():
            metadata[key] = str(value)

    for key, value in metadata.items():
        meta = onnx_model.metadata_props.add()
        meta.key = key
        meta.value = value

    onnx.save(onnx_model, output_path)
    logging.warning(f"ONNX model with metadata saved to {output_path}")

    # Also save as ONNX.onnx for compatibility
    # generic_path = str(ckpt_path / "ONNX.onnx")
    # onnx.save(onnx_model, generic_path)
    # logging.info(f"ONNX model also saved to {generic_path}")

    # Generate C# controller
    # generate_unity_getobs(env_name, env, ckpt_path, obs_size_int)
    generate_unity_controller(env_name, env, ckpt_path, obs_size_int)

    if validate:
      env = registry.load(env_name, config=env._config)
      logging.info("Validating ONNX conversion with video rollout...")

      # Test ONNX prediction
      output_names = ['continuous_actions']
      providers = ['CPUExecutionProvider']
      onnx_session = rt.InferenceSession(output_path, providers=providers)

      # Compare predictions
      onnx_input = {'obs': np.ones((1, obs_size_int), dtype=np.float32)}
      onnx_pred = onnx_session.run(output_names, onnx_input)[0][0]
      logging.info(f"ONNX prediction: {onnx_pred}")

      # Run a test rollout with ONNX model
      jit_reset = jax.jit(env.reset)
      jit_step = jax.jit(env.step)

      states = [state := jit_reset(jax.random.PRNGKey(42))]
      for _ in range(ppo_params.episode_length):
          empty_data = state.data.__class__(
              **{k: None for k in state.data.__annotations__}
          )  # pytype: disable=attribute-error
          empty_traj = state.__class__(**{k: None for k in state.__annotations__})  # pytype: disable=attribute-error
          empty_traj = empty_traj.replace(data=empty_data)

          # Handle dict observations
          if isinstance(state.obs, dict):
              obs_array = state.obs["state"].reshape(1, -1)
          else:
              obs_array = state.obs.reshape(1, -1)

          onnx_input = {'obs': np.array(obs_array, dtype=np.float32)}
          action = onnx_session.run(output_names, onnx_input)[0][0]
          state = jit_step(state, jp.array(action))

          traj_data = empty_traj.tree_replace({
            "data.qpos": state.data.qpos,
            "data.qvel": state.data.qvel,
            "data.time": state.data.time,
            "data.ctrl": state.data.ctrl,
            "data.mocap_pos": state.data.mocap_pos,
            "data.mocap_quat": state.data.mocap_quat,
            "data.xfrc_applied": state.data.xfrc_applied,
            "data.site_xpos": state.data.site_xpos,  # for drawing joystick command
            "data.site_xmat": state.data.site_xmat,  # for drawing joystick command
            "done": state.done,
            "info": state.info,
            "reward": state.reward,
          })

          # states.append(state)
          states.append(traj_data)
          if state.done:
              logging.info(f"Rollout terminated early at step {len(states)}")
              break

      # Render video
      video_path = str(ckpt_path / f"{env_name}_onnx_validation.mp4")

      # Determine available cameras
      cameras = []
      if hasattr(env, '_mj_model'):
          for i in range(env._mj_model.ncam):
              cameras.append(env._mj_model.camera(i).name)

      # Prefer 'track' camera if available, otherwise use first camera, otherwise use free camera
      if 'track' in cameras:
          cameras = ['track']
      elif len(cameras) > 0:
          cameras = [cameras[0]]
      else:
          cameras = [-1]  # Use free camera

      frames = create_mj_video(
          env.mj_model,
          states,
          render_every=1,
          _scene_option=scene_option,
          cameras=cameras[:1],  # Use first camera only
          height=480, 
          width=640,
      )
      fps = 1.0 / env.dt
      media.write_video(video_path, frames, fps=fps, qp=26)  # crf=26
      logging.warning(f"ONNX validation video saved to {video_path}")

      # Log episode reward
      total_reward = sum([s.reward for s in states])
      logging.info(f"ONNX validation rollout total reward: {total_reward:.3f}")

    return output_path


def create_mj_video(
    mj_model: mujoco.MjModel,  #  mj_model_path: str,
    state_history: list[State],
    ref_data: Union[np.ndarray, None] = None,
    motion_files: Union[list[str], str, None] = None,
    render_every: int = 1,
    _scene_option: Union[mujoco.MjvOption, None] = scene_option,
    modify_scene_fns: Union[Sequence[Callable[[mujoco.MjvScene], None]], Callable[[mujoco.MjvScene], None], None] = None,
    cameras: Union[list[str], str] = ['global', 'front', 'side'],
    width: int = 640, height: int = 360,
    absolute_root_xy: bool = False,
  ):
    """
    Create a comparison video showing result animation vs reference animation side by side.

    Args:
      mj_model : mujoco.MjModel
      mj_data_history: list[mujoco.MjData]
      ref_data: Reference animation qpos, qvel
      motion_files: list[str] or str just to display str on the frames, None to not display
      _scene_option: Union[mujoco.MjvOption, None]
      modify_scene_fns: Mainly for joystick command, list of functions.
      width: int. width is divided by 3 for global, side, front cams
      height: int. height is the same for all cams
      absolute_root_xy: ref_data root xy is in world frame (env config absolute_root_xy, clips
        bound to world props): draw the ghost at its world xy, not shifted to the episode start
    Returns:
      list[np.ndarray] frames
    """
    # Render settings
    cam0 = cameras[0]
    render_configs = [
        {'cam': cam0, 'track_com': False, 'width': width//2, 'height': height},
    ]
    for cam in cameras[1:]:
      render_configs.append({'cam': cam, 'track_com': True, 'width': width//(2 * len(cameras[1:])), 'height': height})

    if ref_data is not None:
      assert motion_files is not None, "motion_files is required when ref_data is not None"
    if isinstance(motion_files, str):
      motion_files = [motion_files]

    if ref_data is not None:
      # Visual options for the reference "ghost" model.
      vopt_ref = mujoco.MjvOption()
      vopt_ref.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = False
      vopt_ref.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = False
      vopt_ref.flags[mujoco.mjtVisFlag.mjVIS_JOINT] = True
      vopt_ref.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = True
      vopt_ref.flags[mujoco.mjtVisFlag.mjVIS_STATIC] = False
      pert = mujoco.MjvPerturb()  # Empty MjvPerturb object
      # We only want dynamic objects (the humanoid). Static objects (the floor)
      # should not be re-drawn. The mjtCatBit flag lets us do that, though we could
      # equivalently use mjtVisFlag.mjVIS_STATIC
      # catmask = mujoco.mjtCatBit.mjCAT_DYNAMIC
      catmask = mujoco.mjtCatBit.mjCAT_ALL

    cam_frames = dict()
    # Render result animation from multiple cameras
    for c, config in enumerate(render_configs):
      cam_frames[config['cam']] = []
      renderer = mujoco.Renderer(mj_model, height=config['height'], width=config['width'])
      cam_frames[config['cam']] = []

      if ref_data is not None:
        # Add reference as a ghost https://colab.research.google.com/github/deepmind/mujoco/blob/main/python/tutorial.ipynb#scrollTo=T4b_8n6t1ASk
        _mj_model = copy.deepcopy(mj_model)
        ghost_rgba = np.array([0.8, 0.6, 0.4, 1.0])
        if _mj_model.nmat:
          _mj_model.mat_rgba[0] = ghost_rgba
        else:
          # No materials (e.g. MJCF exported by the MuJoCo Unity plugin): tint the body geoms
          _mj_model.geom_rgba[_mj_model.geom_bodyid > 0] = ghost_rgba

      ref_loop = 0
      for i in range(len(state_history)):
        if i % render_every != 0:
          continue
        state = state_history[i]

        d = mujoco.MjData(mj_model)
        d.qpos, d.qvel = state.data.qpos, state.data.qvel
        d.mocap_pos, d.mocap_quat = state.data.mocap_pos, state.data.mocap_quat
        d.xfrc_applied = state.data.xfrc_applied
        d.cam_xpos = state.data.cam_xpos

        mujoco.mj_forward(mj_model, d)
        # Track COM and fix camera position height: camera follows xy of qpos[0]
        if config['track_com']:
          cam_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_CAMERA, config['cam'])
          d.cam_xpos[cam_id, :2] = mj_model.cam_pos0[cam_id, :2] + d.qpos[:2]

        renderer.update_scene(d, camera=config['cam'], scene_option=_scene_option)

        if modify_scene_fns is not None:
          if isinstance(modify_scene_fns, list):
            modify_scene_fn = modify_scene_fns[i]
          else:
            modify_scene_fn = modify_scene_fns
          modify_scene_fn(renderer.scene)

        if ref_data is not None:
          ref_qpos = ref_data[:, :mj_model.nq]
          initial_ref_index = state_history[0].info["initial_ref_index"]
          ref_index = state_history[i].info["ref_index"]
          # print(f'initial_ref_index: {initial_ref_index}, ref_index: {ref_index}, i {i}')
          _ref_data = mujoco.MjData(_mj_model)
          _ref_data.qpos = ref_qpos[ref_index]
          if not absolute_root_xy:
            _ref_data.qpos[:2] -= ref_qpos[initial_ref_index, :2]

          # Support different length of ref_qpos < mj_data_history
          # loop ref data for initial_ref_index + i > len(ref_qpos)
          # The loopable range is len(ref_qpos) - 1 (from index 0 to len-1, then back to 1)
          # We use len(ref_qpos) - 1 as the period because index 0 and len-1 are the same pose
          loop_length = len(ref_qpos) - 1  # number of unique frames in one loop
          ref_loop = (i + initial_ref_index - ref_loop) // loop_length  # number of reference loops based on actual ref_index
          if ref_loop and not absolute_root_xy:  # absolute (non-looping) refs end the episode instead
            # print(f'loop (i + initial_ref_index - ref_loop): {(i + initial_ref_index - ref_loop)} >= len(ref_qpos): {len(ref_qpos)}, * {ref_loop}')
            # Each loop adds the displacement from frame 0 to frame (len-1), which equals frame 0 of next cycle
            # The displacement per loop is: ref_qpos[-1, :2] - ref_qpos[0, :2]
            _ref_data.qpos[:2] += ref_loop * (ref_qpos[-1, :2] - ref_qpos[0, :2] + ref_qpos[1, :2])

          mujoco.mj_forward(_mj_model, _ref_data)
          mujoco.mj_camlight(_mj_model, _ref_data)  # move light https://github.com/google-deepmind/mujoco/issues/1806#issuecomment-2226095425
          mujoco.mjv_addGeoms(_mj_model, _ref_data, vopt_ref, pert, catmask, renderer.scene)
        cam_frames[config['cam']].append(renderer.render())
        i += 1

    # Create side-by-side comparison frames
    frames = []
    for i in range(len(cam_frames[cameras[0]])):
      # Combine multiple camera angles for result
      frame = cam_frames[cameras[0]][i]
      for cam in cameras[1:]:
        frame = cv2.hconcat([frame, cam_frames[cam][i]])
      frame = cv2.putText(
        frame, text=f'frame {i:04d} / {len(state_history):04d}', org=(0, 12),
        fontFace=1, fontScale=1, color=(0,0,0), thickness=1
      )
      if motion_files is not None:
        for m, motion_file in enumerate(motion_files):
          frame = cv2.putText(
              frame, text=f'{m}: {motion_file}', org=(0, height - len(motion_files) * 12 + m * 12),
              fontFace=1, fontScale=1, color=[int(0.6*255), int(0.4*255), int(0.2*255)], thickness=1
            )

      frame = cv2.putText(frame, text=f'reward: {state_history[i].reward:.3f}', org=(0, 24), fontFace=1, fontScale=1, color=(0,0,0), thickness=1)
      if state_history[i].done:
        frame = cv2.putText(frame, text=f'TERMINATED', org=(width//2-100, height - 24), fontFace=1, fontScale=2, color=(0.8*255,0,0), thickness=2)

      frames.append(frame)
    return frames
