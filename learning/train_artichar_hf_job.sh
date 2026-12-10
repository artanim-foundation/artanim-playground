#!/usr/bin/env bash
# Trains one DeepMimic policy on a Hugging Face Job and pushes it to your
# Hugging Face account, ready for the web viewer. The Job runs on your account
# and is billed to it (PRO credits count). The web viewer's train.html, on the
# Space, writes the command for a clip; web_viewer/deploy_space.py publishes this
# file there.
#
#   hf jobs run --flavor l4x1 --timeout 4h --secrets HF_TOKEN ghcr.io/astral-sh/uv:bookworm \
#     bash -c 'curl -fsSL -H "Authorization: Bearer $HF_TOKEN" <URL of this file> | bash -s -- MM Happy 100000000'
#
# Arguments: skeleton (MM or LL), motion (Neutral, Angry, ...), steps (default 100M).
set -euo pipefail
skeleton=${1:-MM}
motion=${2:-Neutral}
steps=${3:-100000000}
name="artanim_dm_${skeleton,,}_${motion,,}"

# git-lfs for the converted clips; OSMesa for the ONNX check video at the end.
apt-get update -qq && apt-get install -y -qq git-lfs libosmesa6 > /dev/null
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 https://github.com/artanim-foundation/artanim-playground.git
cd artanim-playground
git lfs install --local
git lfs pull --include="checkpoints/dm_${skeleton,,}_${motion,,}/*.xml,checkpoints/dm_${skeleton,,}_${motion,,}/*.csv"

uv sync --extra cuda --extra artichar --extra export
# The Artanim environments do not use MuJoCo Menagerie: skip its 2 GB download.
mkdir -p mujoco_playground/external_deps/mujoco_menagerie

clip="checkpoints/dm_${skeleton,,}_${motion,,}"
MUJOCO_GL=osmesa JAX_DEFAULT_MATMUL_PRECISION=highest uv run --no-sync learning/train_artichar_ppo.py \
  --env_name=ArticharDeepMimicImitationFlatTerrain \
  --mjcf_file="$(ls "$clip"/*.xml)" --ref_data="$(ls "$clip"/*.csv)" \
  --num_timesteps="$steps" --num_envs=512 --num_videos=0 --seed=42 --suffix="DM-$skeleton-$motion"

run=$(ls -d logs/*-"DM-$skeleton-$motion" | tail -1)
uv run --no-sync validation/eval_policy.py "$run" --output-dir /tmp/eval | grep -E "survival_rate|imitation_pos_mean"
uv run --no-sync python web_viewer/package_run.py "$run" "$name" --upload
