#!/usr/bin/env bash
# Run in sglang/. Example: GPU=0,1 bash docs_always/add_new_mode/add_faceswap/cli/serve.sh C4 ring
set -euo pipefail
usage() {
    echo "Usage: GPU=... $0 [--print] MODE [ALGORITHM [TRANSPORT]]" >&2
    exit 2
}
preview=false
if [[ ${1:-} == --print ]]; then preview=true; shift; fi
(( $# >= 1 && $# <= 3 )) || usage
mode=$1
algo=${2:-ulysses}
transport=${3:-torch}
base=$mode
if [[ $mode == F2 ]]; then
    base=${F2_SOURCE:?Set F2_SOURCE to the winning multi-GPU fast row}
    case $base in B2|B3|C2|C4|D2|E2|F1) ;; *) usage ;; esac
fi
case $base in
    A1|A2|A3|A4) tp=1; sp=1 ;;
    B1|B2|B3) tp=2; sp=1 ;;
    C1|C2|C3|C4) tp=1; sp=2 ;;
    D1|D2) tp=1; sp=4 ;;
    E1|E2) tp=1; sp=8 ;;
    F1) tp=2; sp=2 ;;
    *) usage ;;
esac
profile=exact
steps=(--no-faster-steps)
case $mode in
    A4|B2|B3|C2|C4|D2|E2|F1) profile=fast ;;
    F2) profile=faster; steps=(--faster-steps 9) ;;
esac
case "$algo" in
    ulysses) ;;
    kv|ring|hidden) [[ $base =~ ^(C2|C4|D2|E2)$ ]] || usage ;;
    usp) [[ $base == D2 ]] || usage ;;
    *) usage ;;
esac
[[ $transport == torch || ( $transport == p2p && $sp == 8 ) ]] || usage
: "${GPU:?Set GPU to the physical device list}"
IFS=, read -ra devices <<< "$GPU"
(( ${#devices[@]} == tp * sp )) || usage

server=(--no-reference --preload --optimize)
cache=(--cache --adaln --cache-guide)
case $base in
    A1) server=(--reference --no-preload --no-optimize)
        cache=(--no-cache --no-adaln --no-cache-guide) ;;
    B1|C1) cache=(--no-cache --no-adaln --no-cache-guide) ;;
    B2|C2) cache=(--cache --no-adaln --no-cache-guide) ;;
esac
case $base in
    A1|A2|B1|B2|C1|C2)
        transfer=(--no-pin-before-merge --no-stage-conditioner)
        media=(--no-parallel-prepare --no-gpu-guide --no-overlap-encoders
               --no-exact-vae-encoder --no-fused-vae-encoder --no-fused-vae-decoder --no-parallel-post) ;;
    *)
        transfer=(--pin-before-merge --stage-conditioner)
        media=(--parallel-prepare --gpu-guide --overlap-encoders
               --exact-vae-encoder --fused-vae-encoder --fused-vae-decoder --parallel-post) ;;
esac
case $base in
    A2|A3|A4)
        dit=(--event-offload --no-contiguous-blocks --resident-blocks 16 --reuse-invariants
             --exact-rope --exact-modulation --exact-block-norm --exact-qk-norm --exact-qk-rope --exact-swiglu) ;;
    *)
        dit=(--no-event-offload --no-contiguous-blocks --resident-blocks 0 --no-reuse-invariants
             --no-exact-rope --no-exact-modulation --no-exact-block-norm --no-exact-qk-norm --no-exact-qk-rope --no-exact-swiglu) ;;
esac
conditions=--no-reuse-conditions
fusion=(--no-fused-norm --no-target-only-last-block --no-operator-fusion)
if [[ $base == A3 || $base == A4 ]]; then
    conditions=--reuse-conditions
    fusion=(--fused-norm --target-only-last-block --operator-fusion)
fi
head=(--no-precompute-head)
case ${WARM_HEAD:-0} in
    0) ;;
    90|362) printf -v head_path 'case2_%03df/input/2.png' "$WARM_HEAD"
        head=(--precompute-head "$head_path" 1024 576 42) ;;
    *) usage ;;
esac
trace=--no-trace-latents
if [[ ${TRACE:-0} == 1 ]]; then trace=--trace-latents; fi

shared=${SHARED_ROOT:-/afs-mt/shanhai-ai/zhouyang}
export GPU PORT=${PORT:-30000}
export FACESWAP_PUBLISH_IP=${FACESWAP_PUBLISH_IP:-127.0.0.1}
export FACESWAP_IMAGE=${FACESWAP_IMAGE:-faceswap-l40s:service}
export FACESWAP_CPU_THREADS=8 FACESWAP_ALLOWED_ORIGINS='' FACESWAP_MAX_INPUT_BYTES=2147483648 FACESWAP_MAX_USED_MIB=1024
export SERVER_CONTAINER=${SERVER_CONTAINER:-fs-${mode,,}-$algo-$transport-$PORT}
export OUT_ROOT=${OUT_ROOT:-$PWD/outputs/faceswap/$SERVER_CONTAINER}
export FACESWAP_ROOT=${FACESWAP_ROOT:-$PWD/../faceswap}
export DATA_DIR=${DATA_DIR:-$PWD/../faceswap/datas/frame_lengths}
export MODEL_PATH=${MODEL_PATH:-$shared/model_weights/MiniMax-H3}
export QWEN_PATH=${QWEN_PATH:-$shared/model_weights/Qwen3-VL-4B-Instruct}
export LORA=${LORA:-$shared/test/faceswap/weights/pytorch_lora_weights.safetensors}
export SGLANG_CONTROLLER_ROOT=${SGLANG_CONTROLLER_ROOT:-${XDG_CACHE_HOME:-$HOME/.cache}/sglang/faceswap-controller-py312}
unset SGLANG_DEPS SGLANG_CLOUD_STORAGE_TYPE SGLANG_S3_BUCKET_NAME SGLANG_S3_ACCESS_KEY_ID
unset SGLANG_S3_SECRET_ACCESS_KEY SGLANG_S3_ENDPOINT_URL SGLANG_S3_REGION_NAME
command=(bash benchmark/faceswap/run.sh service --runtime sglang --denoise-profile "$profile"
    --dit-tp "$tp" --dit-sp "$sp" --dit-sp-algorithm "$algo" --dit-sp-transport "$transport"
    "${steps[@]}" "${server[@]}" "${cache[@]}" "${transfer[@]}" "$conditions"
    "${head[@]}" --no-precompute-frames --no-precompute-video "$trace"
    "${media[@]}" "${dit[@]}" "${fusion[@]}" --no-gpu-ffn --no-gpu-adaln --no-adaptive-ffn
    --no-bf16-gemm --no-verify-bf16-gemm --no-split-prefetch --no-fp8-projections --no-sage-attention)
if [[ $preview == true ]]; then
    printf 'unset SGLANG_DEPS SGLANG_CLOUD_STORAGE_TYPE SGLANG_S3_BUCKET_NAME SGLANG_S3_ACCESS_KEY_ID SGLANG_S3_SECRET_ACCESS_KEY SGLANG_S3_ENDPOINT_URL SGLANG_S3_REGION_NAME\n'
    for key in GPU PORT FACESWAP_PUBLISH_IP SERVER_CONTAINER OUT_ROOT FACESWAP_IMAGE FACESWAP_ROOT DATA_DIR MODEL_PATH QWEN_PATH LORA \
        SGLANG_CONTROLLER_ROOT FACESWAP_CPU_THREADS FACESWAP_ALLOWED_ORIGINS FACESWAP_MAX_INPUT_BYTES FACESWAP_MAX_USED_MIB; do
        printf 'export %s=%q\n' "$key" "${!key}"
    done
    printf '%q ' "${command[@]}"
    printf '\n'
else
    exec "${command[@]}"
fi
