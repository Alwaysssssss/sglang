#!/usr/bin/env bash
# Build a small storage layer without changing either inference environment.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
context=$(mktemp -d)
trap 'rm -rf -- "$context"' EXIT
uv --no-config pip install --target "$context/deps" --python-version 3.11 \
    --only-binary :all: -r "$here/storage-requirements.txt"
docker build --build-arg "BASE_IMAGE=${BASE_IMAGE:-faceswap-l40s:vsr-zy-v1}" \
    -t "${FACESWAP_IMAGE:-faceswap-l40s:service}" -f "$here/Dockerfile" "$context"
