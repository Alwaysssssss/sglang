#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd -P)
root=${ERASE_WORKSPACE:-$(dirname "$repo")}
mode=${1:?Usage: run.sh replay|serve|smoke|native|reference|clips wan2.2|ltx|dmd|dmd-try4}
model=${2:?Expected wan2.2, ltx, dmd or dmd-try4}
weights=code_online/checkpoint-step00105000
version=$model
seed=42
steps=50
extra=(-e "PIN_MEMORY=${PIN_MEMORY:-true}" -e QUANT_ATTN_PROCESSOR)
case "$model" in
    wan2.2) gpu=0,3 ;;
    ltx) version=ltx0.9.5; weights=LTX-Video-0.9.5; gpu=6,7 ;;
    dmd|dmd-try4)
        gpu=0
        seed=24
        steps=4
        variant=database_onlygen_step600
        if [[ $model == dmd-try4 ]]; then
            variant=try4_step600
            gpu=3
        fi
        generator=${DMD_ROOT:-$root/code_online/dmd}/$variant
        [[ -f "$generator/generator.safetensors" ]] || {
            echo "Missing $generator/generator.safetensors" >&2; exit 2;
        }
        [[ ${GPU:-$gpu} != *,* && ${NUM_INFERENCE_STEPS:-4} == 4 ]] || {
            echo "Wan DMD requires one GPU and four steps" >&2; exit 2;
        }
        extra=(-v "$generator:/dmd:ro" -e QUANT_ATTN_PROCESSOR=false -e PIN_MEMORY=false)
        case "$mode" in
            native|clips) OUT=${OUT:-$root/output/dmd/$mode/$variant} ;;
            reference) OUT=${OUT:-$root/output/origin_$model} ;;
        esac
        ;;
    *) echo "Expected wan2.2, ltx, dmd or dmd-try4" >&2; exit 2 ;;
esac
gpu=${GPU:-$gpu}
IFS=, read -ra cards <<<"$gpu"
name=${NAME:-sglang-erase-$model}
if [[ $mode != serve ]]; then
    name=${NAME:-sglang-erase-$model-$mode-$$}
fi
image=${IMAGE:-hub.imgo.tv/argon/video_inpainting:0.2.7-slim-sglang}
weights=${WEIGHTS:-$root/$weights}
out=${OUT:-$root/output/sglang_$model}
[[ -f "$weights/model_index.json" ]] || {
    echo "Missing $weights/model_index.json" >&2; exit 2;
}
mkdir -p "$out"
args=(--name "$name" --init --shm-size 8g --gpus "\"device=$gpu\""
    -v "$weights:/weights:ro"
    -v "$out:/results" -e MODEL_VERSION="$version" -e ERASE_WORLD_SIZE="${#cards[@]}"
    -e HOST_GPUS="$gpu" -e "SEED=${SEED:-$seed}"
    -e "NUM_INFERENCE_STEPS=${NUM_INFERENCE_STEPS:-$steps}" -e EXTRA_ARGS -e ENVIRONMENT
    -e EARSE_PERF=false "${extra[@]}")
if [[ $mode == serve && -n ${ERASE_CONFIG_DIR:-} ]]; then
    [[ -d "$ERASE_CONFIG_DIR" ]] || { echo "Missing $ERASE_CONFIG_DIR" >&2; exit 2; }
    args+=(-v "$ERASE_CONFIG_DIR:/etc/sglang/erase:ro")
fi
if [[ ${MOUNT_SOURCE:-0} == 1 ]]; then
    args+=(-v "$repo/python:/sglang/python:ro" -v "$repo/benchmark/erase:/sglang/benchmark/erase:ro")
fi
case "$mode" in
    native|reference|clips)
        [[ -n ${variant:-} ]] || { echo "Use $mode with DMD" >&2; exit 2; }
        project=${DMD_PROJECT:-/afs-mt/shanhai-ai/jyutong/final/train6_1}
        offload=thirdparty/utils_inference/src
        [[ -f "$project/examples/wan_eraser_dmd/infer.py" &&
           -d "$project/zuma" && -d "$project/$offload/utils_inference" ]] || {
            echo "Missing DMD project at $project" >&2; exit 2;
        }
        deps=$(mktemp -d)
        trap 'rm -rf -- "$deps"' EXIT
        uv --no-config pip install --target "$deps" --python-version 3.12 --no-deps \
            --only-binary :all: -r "$repo/benchmark/erase/dmd-reference-requirements.txt"
        docker run --rm "${args[@]}" --network none -v "$root/data_online:/data:ro" \
            -v "$project/examples:/train/examples:ro" -v "$project/zuma:/train/zuma:ro" \
            -v "$project/$offload:/train/$offload:ro" \
            -v "$deps:/ref_deps:ro" -v "$repo/benchmark/erase/dmd_reference.py:/reference.py:ro" \
            --user "$(id -u):$(id -g)" -e HOME=/tmp -e CASES -e MODE="$mode" \
            -e LAZY_IMPORT=1 -e LOGGER_ROOT=zuma -e PYTORCH_ALLOC_CONF=backend:cudaMallocAsync \
            -e RANK=0 -e WORLD_SIZE=1 -e MASTER_PORT=22500 -e MASTER_ADDR=127.0.0.1 \
            -e PYTHONPATH=/ref_deps:/sglang/dmd_deps:/train:/sglang/python/sglang/multimodal_gen/runtime \
            --entrypoint /sglang/controller/bin/python3 "$image" -sP -u /reference.py
        exit
        ;;
    replay)
        args+=(--network none -v "$root/data_online:/data:ro" -e ERASE_ARCHIVE=/data -e CASES -e REPLAY_TIMEOUT)
        ;;
    smoke)
        [[ $model == ltx || -n ${variant:-} ]] || { echo "Use smoke with ltx or DMD" >&2; exit 2; }
        args+=(--network none -v "$root/data_online:/data:ro")
        if [[ $model == ltx ]]; then args+=(-e NUM_INFERENCE_STEPS=3); fi
        ;;
    serve)
        args+=(-p "${BIND:-127.0.0.1}:${PORT:-7785}:7785")
        ;;
    *) echo "Unknown erase mode: $mode" >&2; exit 2 ;;
esac
if [[ $mode == serve ]]; then
    exec docker run -d "${args[@]}" "$image"
fi
mkdir -p "$root/output/logs"
docker run -d "${args[@]}" "$image"
finish_erase_run() {
    docker stop -t 15 "$name" >/dev/null
    docker logs "$name" >"$root/output/logs/$name.log" 2>&1
    docker rm "$name" >/dev/null
}
trap finish_erase_run EXIT
docker exec "$name" /sglang/controller/bin/python3 -u "/sglang/benchmark/erase/$mode.py"
