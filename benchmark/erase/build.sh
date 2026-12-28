#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
controller=${SGLANG_CONTROLLER_ROOT:-${XDG_CACHE_HOME:-$HOME/.cache}/sglang/faceswap-controller-py312}
if [[ ! -x "$controller/bin/python3" ]]; then
    bash benchmark/faceswap/prepare_controller.sh "$controller"
fi
cmp benchmark/faceswap/controller-py312.lock "$controller/controller-py312.lock"
deps=$(mktemp -d)
trap 'rm -rf -- "$deps"' EXIT
uv --no-config pip install --python "$controller/bin/python3" --target "$deps" \
    --no-deps --only-binary :all: -r benchmark/erase/storage-requirements.txt
docker build --network none --build-context "controller=$controller" \
    --build-context "storage=$deps" -f benchmark/erase/Dockerfile \
    -t "${IMAGE:-hub.imgo.tv/argon/video_inpainting:0.2.7-slim-sglang}" .
