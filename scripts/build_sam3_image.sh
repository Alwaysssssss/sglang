#!/usr/bin/env bash
# Send only the runtime to Docker, even in a workspace with large checkpoints.
set -euo pipefail
cd "$(dirname "$0")/.."
tar --exclude='__pycache__' --exclude='*.pyc' -cf - \
  docker/sam3/{Dockerfile,serve.sh} LICENSE python/sglang scripts/sam3_alignment.py \
  .local/sam3-gpu/{torch29,compat,deps} .local/sam3-test/deps |
  docker build --build-arg "SAM3_BASE_IMAGE=${SAM3_BASE_IMAGE:-vsr3:20261117}" \
    -t "${SAM3_IMAGE:-sglang-sam3:local}" -f docker/sam3/Dockerfile -
