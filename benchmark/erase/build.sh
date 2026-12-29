#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
controller=${SGLANG_CONTROLLER_ROOT:-${XDG_CACHE_HOME:-$HOME/.cache}/sglang/faceswap-controller-py312}
if [[ ! -x "$controller/bin/python3" ]]; then
    bash benchmark/faceswap/prepare_controller.sh "$controller"
fi
cmp benchmark/faceswap/controller-py312.lock "$controller/controller-py312.lock"
ffmpeg=${ERASE_FFMPEG_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/sglang/ffmpeg-7.1}
for tool in ffmpeg ffprobe; do
    [[ -x "$ffmpeg/$tool" ]] || {
        echo "Set ERASE_FFMPEG_DIR to a directory with standalone FFmpeg 7.1 and ffprobe binaries" >&2
        exit 2
    }
done
deps=$(mktemp -d)
trap 'rm -rf -- "$deps"' EXIT
uv --no-config pip install --python "$controller/bin/python3" --target "$deps/storage" \
    --no-deps --only-binary :all: -r benchmark/erase/storage-requirements.txt
uv --no-config pip install --python "$controller/bin/python3" --target "$deps/dmd" \
    --no-deps --only-binary :all: -r benchmark/erase/dmd-requirements.txt
docker build --network none --build-context "controller=$controller" \
    --build-context "ffmpeg=$ffmpeg" --build-context "storage=$deps/storage" \
    --build-context "dmd=$deps/dmd" -f benchmark/erase/Dockerfile \
    -t "${IMAGE:-hub.imgo.tv/argon/video_inpainting:0.2.7-slim-sglang}" .
