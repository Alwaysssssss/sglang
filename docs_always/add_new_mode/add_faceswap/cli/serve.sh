#!/usr/bin/env bash
# Run in sglang/. Example: GPU=0,1 bash docs_always/add_new_mode/add_faceswap/cli/serve.sh C4 ring
set -euo pipefail
usage() {
    echo "Usage: GPU=... $0 [--print] MODE [ALGORITHM [TRANSPORT]]" >&2
    echo "P2/P4/P8: SP_TUNED=1 selects L40S Ulysses attention with torch on P2 and p2p on P4/P8" >&2
    echo "P1: QKV_BMM=1 batches BF16 projections with INPLACE_QK=1 (on in DIT_OPT=extended)" >&2
    echo "P1: DIT_OPT=0|1|tuned|extended, SM89_STATIC=0|1, SM89_WIDE_KV=auto|tuned|0|32|64, SM89_VARIANT=base|no_lse|head_major|prefetch|grouped, FFN_EPILOGUE_TUNED=0|1, FFN_EPILOGUE_MIN_ROWS=16384..98304, FFN_EPILOGUE_TILE_ROWS=0|4096..65536, TARGET_OUTPUT=0|1, CACHE_ENTRIES=1..32" >&2
    echo "P1: INPLACE_QK, RELAXED_NORM, FFN_EPILOGUE_MID, FUSED_RESIDUAL_GEMM, DYNAMIC_PREFIX, STATIC_ATTENTION, EARLY_DESCRIPTION, RETAIN_DESCRIBER, CONTENT_CACHE (0|1), RESULT_CACHE_ENTRIES=0..32, STARTUP_CACHE=off|adaln|lora|all" >&2
    exit 2
}
preview=false
if [[ ${1:-} == --print ]]; then preview=true; shift; fi
(( $# >= 1 && $# <= 3 )) || usage
mode=$1
algo=${2:-ulysses}
transport=${3:-torch}
base=$mode
# P modes use all available stages at full precision. Preserve the original
# A-F benchmark configurations, including their request override behavior.
pipeline=(--vae-parallel-size 1 --no-exact-only --no-pin-conditioner)
case $mode in
    P1) base=A3 ;;
    P2) base=C3 ;;
    P4) base=D1 ;;
    P8) base=E1; transport=${3:-p2p} ;;
esac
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
sp_options=(--no-dit-sp-tuned)
case ${SP_TUNED:-0} in
    0) ;;
    1) [[ $mode == P[248] && $algo == ulysses ]] || usage
       if [[ $sp == 2 ]]; then
           [[ $transport == torch ]] || usage
       else
           transport=${3:-p2p}
           [[ $transport == p2p ]] || usage
       fi
       sp_options=(--dit-sp-tuned) ;;
    *) usage ;;
esac
[[ $transport == torch || ( $transport == p2p && ( $sp == 8 || $mode == P4 ) ) ]] || usage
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
if [[ $mode == P1 ]]; then
    pipeline=(--vae-parallel-size 1 --exact-only --no-pin-conditioner)
elif [[ $mode == P[248] ]]; then
    vae=$sp
    if [[ $mode == P8 ]]; then vae=auto; fi
    vae=${VAE_GPUS:-$vae}
    if [[ $vae != auto ]]; then
        [[ $vae =~ ^[1-8]$ ]] && (( vae <= sp )) || usage
    fi
    pipeline=(--vae-parallel-size "$vae" --exact-only --no-pin-conditioner)
    case ${VL_PIN:-0} in
        0) ;;
        1) transfer=(--pin-before-merge --no-stage-conditioner)
           pipeline=(--vae-parallel-size "$vae" --exact-only --pin-conditioner) ;;
        *) usage ;;
    esac
fi
flow=()
attention=--no-sm89-attention
static=--no-sm89-static
epilogue=--no-ffn-epilogue
tuned_ffn=--no-ffn-epilogue-tuned
target_output=--no-target-output
wide_kv=0
min_rows=98304
fused_tile=0
tile_rows=0
extended=0
variant=base
new_options=()
if [[ $mode == P1 && ${DIT_OPT:-} != 0 ]]; then
    # Expand this preset into ordinary, independently reproducible worker flags.
    # Explicit 0 restores P1 even if individual overrides are still exported.
    opt=${DIT_OPT:-0}
    tune=0
    if [[ $opt == extended ]]; then opt=tuned; extended=1; fi
    if [[ $opt == tuned ]]; then opt=1; tune=1; fi
    [[ $opt == 0 || $opt == 1 ]] || usage
    case ${SM89_ATTENTION:-$opt} in
        0) ;;
        1) attention=--sm89-attention
           if [[ $opt == 1 ]]; then wide_kv=auto; fi
           if [[ $tune == 1 ]]; then wide_kv=tuned; static=--sm89-static; fi ;;
        *) usage ;;
    esac
    wide_kv=${SM89_WIDE_KV:-$wide_kv}
    case ${SM89_STATIC:-} in
        '') ;;
        0) static=--no-sm89-static ;;
        1) [[ $attention == --sm89-attention ]] || usage
           static=--sm89-static ;;
        *) usage ;;
    esac
    [[ $wide_kv == 0 || ( $attention == --sm89-attention && $wide_kv =~ ^(auto|tuned|32|64)$ ) ]] || usage
    case ${TARGET_OUTPUT:-$opt} in
        0) ;;
        1) target_output=--target-output ;;
        *) usage ;;
    esac
    case ${FFN_EPILOGUE:-$opt} in
        0) ;;
        1) epilogue=--ffn-epilogue
           if [[ $opt == 1 ]]; then min_rows=32768; fi
           if [[ $tune == 1 ]]; then tuned_ffn=--ffn-epilogue-tuned; fi ;;
        *) usage ;;
    esac
    min_rows=${FFN_EPILOGUE_MIN_ROWS:-$min_rows}
    case ${FFN_EPILOGUE_TUNED:-} in
        '') ;;
        0) tuned_ffn=--no-ffn-epilogue-tuned ;;
        1) [[ $epilogue == --ffn-epilogue ]] || usage
           tuned_ffn=--ffn-epilogue-tuned ;;
        *) usage ;;
    esac
    fused_tile=${FFN_EPILOGUE_TILE_ROWS:-0}
    tile_rows=${FFN_TILE_ROWS:-0}
    [[ $min_rows =~ ^[1-9][0-9]{4}$ ]] && (( min_rows >= 16384 && min_rows <= 98304 )) || usage
    for value in "$tile_rows" "$fused_tile"; do
        [[ $value =~ ^(0|[1-9][0-9]{3,4})$ ]] || usage
        (( value == 0 || (value >= 4096 && value <= 65536 && value % 256 == 0) )) || usage
    done
    if [[ $epilogue == --ffn-epilogue ]]; then
        (( tile_rows == 0 )) || usage
    else
        (( min_rows == 98304 && fused_tile == 0 )) || usage
    fi
    if [[ $extended == 1 && $static == --sm89-static ]]; then variant=no_lse; fi
    variant=${SM89_VARIANT:-$variant}
    [[ $variant == base || ( $static == --sm89-static && $variant =~ ^(no_lse|head_major|prefetch|grouped)$ ) ]] || usage
elif [[ ${DIT_OPT:-0} != 0 ]]; then
    echo "DIT_OPT requires single-GPU P1" >&2
    exit 2
fi
startup=off
results=0
if [[ $mode == P1 ]]; then
    startup=${STARTUP_CACHE:-off}
    results=${RESULT_CACHE_ENTRIES:-0}
    [[ $startup =~ ^(off|adaln|lora|all)$ && $results =~ ^(0|[1-9]|[12][0-9]|3[0-2])$ ]] || usage
fi
new_options=(--sm89-variant "$variant" --startup-cache "$startup" --result-cache-entries "$results")
for flag in FFN_EPILOGUE_MID FUSED_RESIDUAL_GEMM RELAXED_NORM INPLACE_QK QKV_BMM DYNAMIC_PREFIX STATIC_ATTENTION RETAIN_DESCRIBER EARLY_DESCRIPTION CONTENT_CACHE; do
    switch=0
    if [[ $mode == P1 ]]; then
        case "$flag" in
            RETAIN_DESCRIBER|EARLY_DESCRIPTION|CONTENT_CACHE) switch=${!flag:-0} ;;
            *) if [[ ${DIT_OPT:-} != 0 ]]; then
                   default=0
                   case "$flag" in
                       INPLACE_QK) default=$extended; if [[ ${QKV_BMM:-0} == 1 ]]; then default=1; fi ;;
                       DYNAMIC_PREFIX) default=$extended ;;
                       FFN_EPILOGUE_MID) if [[ $epilogue == --ffn-epilogue ]]; then default=$extended; fi ;;
                   esac
                   switch=${!flag:-$default}
               fi ;;
        esac
    fi
    name=${flag,,}
    case $switch in
        1) new_options+=("--${name//_/-}") ;;
        0) new_options+=("--no-${name//_/-}") ;;
        *) usage ;;
    esac
done
if [[ $mode == P[248] ]]; then
    flow+=(--pipeline-cache-entries "${CACHE_ENTRIES:-1}" --vae-decode-size "${VAE_DECODE_GPUS:-0}"
           --vae-windows "${VAE_WINDOWS:-1}" --vl-prefetch-layers "${VL_PREFETCH_LAYERS:-8}")
    for opt in EARLY_GUIDE PREFETCH_VL SPLIT_VAE STREAM_MEDIA; do
        flag=${opt,,}
        case ${!opt:-0} in
            1) flow+=("--${flag//_/-}") ;;
            0) flow+=("--no-${flag//_/-}") ;;
            *) usage ;;
        esac
    done
else
    capacity=1
    if [[ $mode == P1 ]]; then
        capacity=${CACHE_ENTRIES:-1}
        [[ $capacity =~ ^([1-9]|[12][0-9]|3[0-2])$ ]] || usage
    fi
    flow=(--pipeline-cache-entries "$capacity" --vae-decode-size 0 --vae-windows 1 --vl-prefetch-layers 8
          --no-early-guide --no-prefetch-vl --no-split-vae --no-stream-media)
fi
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
command=(bash benchmark/faceswap/run.sh service --runtime "${FACESWAP_RUNTIME:-sglang}" --denoise-profile "$profile"
    --dit-tp "$tp" --dit-sp "$sp" --dit-sp-algorithm "$algo" --dit-sp-transport "$transport"
    "${sp_options[@]}"
    "${steps[@]}" "${server[@]}" "${pipeline[@]}" "${flow[@]}" "${cache[@]}" "${transfer[@]}" "$conditions"
    "${head[@]}" --no-precompute-frames --no-precompute-video "$trace" "${new_options[@]}"
    "${media[@]}" "${dit[@]}" "${fusion[@]}" "$attention" "$static" --sm89-wide-kv "$wide_kv" "$target_output"
    "$epilogue" "$tuned_ffn" --ffn-epilogue-min-rows "$min_rows" --ffn-epilogue-tile-rows "$fused_tile" --ffn-tile-rows "$tile_rows"
    --no-gpu-ffn --no-gpu-adaln --no-adaptive-ffn
    --no-bf16-gemm --no-verify-bf16-gemm --no-split-prefetch --no-fp8-projections --no-sage-attention)
if [[ $preview == true ]]; then
    if [[ -n ${FACESWAP_STARTUP_DIR:-} ]]; then printf 'export FACESWAP_STARTUP_DIR=%q\n' "$FACESWAP_STARTUP_DIR"; fi
    if [[ -n ${FACESWAP_SM89_LIB:-} ]]; then printf 'export FACESWAP_SM89_LIB=%q\n' "$FACESWAP_SM89_LIB"; fi
    if [[ -v FACESWAP_PIPELINE ]]; then printf 'export FACESWAP_PIPELINE=%q\n' "$FACESWAP_PIPELINE"; fi
    printf 'unset SGLANG_DEPS SGLANG_CLOUD_STORAGE_TYPE SGLANG_S3_BUCKET_NAME SGLANG_S3_ACCESS_KEY_ID SGLANG_S3_SECRET_ACCESS_KEY SGLANG_S3_ENDPOINT_URL SGLANG_S3_REGION_NAME\n'
    for key in GPU PORT SERVER_CONTAINER OUT_ROOT FACESWAP_IMAGE FACESWAP_ROOT DATA_DIR MODEL_PATH QWEN_PATH LORA \
        SGLANG_CONTROLLER_ROOT FACESWAP_CPU_THREADS FACESWAP_ALLOWED_ORIGINS FACESWAP_MAX_INPUT_BYTES FACESWAP_MAX_USED_MIB; do
        printf 'export %s=%q\n' "$key" "${!key}"
    done
    printf '%q ' "${command[@]}"
    printf '\n'
else
    exec "${command[@]}"
fi
