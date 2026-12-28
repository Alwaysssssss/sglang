#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd -P)
root=${ERASE_WORKSPACE:-$(dirname "$repo")}
mode=${1:?Usage: run.sh replay|serve|smoke wan2.2|ltx}
model=${2:?Expected wan2.2 or ltx}
case "$model" in
    wan2.2) version=wan2.2; weights=code_online/checkpoint-step00105000; gpu=0,3 ;;
    ltx) version=ltx0.9.5; weights=LTX-Video-0.9.5; gpu=6,7 ;;
    *) echo "Expected wan2.2 or ltx" >&2; exit 2 ;;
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
    -e HOST_GPUS="$gpu" -e "SEED=${SEED:-42}"
    -e "NUM_INFERENCE_STEPS=${NUM_INFERENCE_STEPS:-50}" -e EXTRA_ARGS -e ENVIRONMENT
    -e "PIN_MEMORY=${PIN_MEMORY:-true}" -e EARSE_PERF=false -e QUANT_ATTN_PROCESSOR)
if [[ $mode == serve && -n ${ERASE_CONFIG_DIR:-} ]]; then
    [[ -d "$ERASE_CONFIG_DIR" ]] || { echo "Missing $ERASE_CONFIG_DIR" >&2; exit 2; }
    args+=(-v "$ERASE_CONFIG_DIR:/etc/sglang/erase:ro")
fi
if [[ ${MOUNT_SOURCE:-0} == 1 ]]; then
    args+=(-v "$repo/python:/sglang/python:ro" -v "$repo/benchmark/erase:/sglang/benchmark/erase:ro")
fi
case "$mode" in
    replay)
        args+=(--network none -v "$root/data_online:/data:ro" -e ERASE_ARCHIVE=/data -e CASES -e REPLAY_TIMEOUT)
        ;;
    smoke)
        [[ $model == ltx ]] || { echo "Use smoke ltx" >&2; exit 2; }
        args+=(--network none -v "$root/data_online:/data:ro" -e NUM_INFERENCE_STEPS=3)
        ;;
    serve)
        args+=(-p "${BIND:-127.0.0.1}:${PORT:-7785}:7785")
        ;;
    *) echo "Expected replay, smoke or serve" >&2; exit 2 ;;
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
