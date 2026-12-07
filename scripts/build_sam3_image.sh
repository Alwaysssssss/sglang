#!/usr/bin/env bash
# Send only the runtime to Docker, even in a workspace with large checkpoints.
set -euo pipefail
cd "$(dirname "$0")/.."
args=(-t "${SAM3_IMAGE:-sglang-sam3:local}" -f docker/sam3/Dockerfile)
if [[ -n "${SAM3_BASE_IMAGE:-}" ]]; then
  args+=(--build-arg "SAM3_BASE_IMAGE=$SAM3_BASE_IMAGE")
fi
if [[ "${NO_CACHE:-0}" == 1 ]]; then
  args+=(--no-cache)
fi
tar --exclude='__pycache__' --exclude='*.pyc' -cf - \
  docker/sam3/{Dockerfile,serve.sh} LICENSE python/sglang scripts/{sam3_alignment,sam3_get_task}.py |
  docker build "${args[@]}" -
