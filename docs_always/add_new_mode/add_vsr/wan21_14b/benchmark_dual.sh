#!/usr/bin/env bash
# Usage: benchmark_dual.sh NEW_DIR [GPU] [decode|none] [frozen|live]
set -euo pipefail
out=$(realpath -m "${1:?Provide a fresh output directory}")
mode=${3:-decode}
case "$mode" in none|decode) ;; *) echo 'Expected none or decode' >&2; exit 2 ;; esac
d=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$d/../../../.." && pwd)
comparison=${4:-}
if [[ -z $comparison ]]; then
    if [[ $mode == decode ]]; then comparison=frozen; else comparison=live; fi
fi
case "$comparison:$mode" in
    frozen:decode)
        gpu=${2:-5}
        default_input="$repo/output_results/vsr_wan21_14b/lossless-r1-20261201T111842/input"
        default_image=sglang-vsr-wan21-14b:20261201-vae
        kinds=(native)
        ;;
    live:decode|live:none)
        gpu=${2:-0}
        default_input="${VSR_SOURCE:-/afs-mt/shanhai-ai/liuh/SwiftVR/vsr-diffuser-3}/test-data-v1"
        default_image=sglang-vsr-wan21-14b:20261130
        kinds=(reference native)
        ;;
    *) echo 'Use frozen for R1 decode, or live for a new paired run.' >&2; exit 2 ;;
esac
src=${VSR_SOURCE:-/afs-mt/shanhai-ai/liuh/SwiftVR/vsr-diffuser-3}
model=${VSR_MODEL:-/afs-mt/shanhai-ai/liuh/Wan2.1-I2V-14B-720P-Diffusers}
teacher_name=sr_ar_mix_r128_sta_s06_degE__step_2600__lora
teacher=${VSR_TEACHER:-$src/ckpts/teachers/$teacher_name}
if [[ -z ${VSR_TEACHER:-} && ! -f "$teacher/transformer/config.json" ]]; then
    teacher=$src/outputs_wan21/teachers/$teacher_name
fi
[[ -f "$teacher/transformer/config.json" ]] || { echo "Missing merged teacher in $teacher" >&2; exit 1; }
student=${VSR_STUDENT:-$src/ckpts/dmd_v4_euler_step300}
tag=${VSR_IMAGE:-$default_image}
image_id=$(docker image inspect --format '{{.Id}}' "$tag")
mkdir -p "$(dirname "$out")"
mkdir "$out"
# Snapshot the input before running any worker.
mkdir "$out/input"
clip=wechat_20260806_140526.mp4
cp "${VSR_INPUT_DIR:-$default_input}/$clip" "$out/input/$clip"
(cd "$out/input" && sha256sum "$clip") > "$out/input-sha256.txt"
if [[ $comparison == frozen ]]; then
    cp "$d/opt/compare_frozen_r1.py" "$out/compare_frozen_r1.py"
    cp "$d/opt/swiftvr_r1_baseline.json" "$out/reference-baseline.json"
    python3 "$out/compare_frozen_r1.py" "$out" --check-input
fi
echo "$image_id" > "$out/image-id.txt"
nvidia-smi -i "$gpu" --query-gpu=index,uuid,name,memory.total,driver_version,power.limit --format=csv > "$out/device.csv"
scripts=/opt/sglang/python/sglang/multimodal_gen/runtime/wan21_vsr
options=()
if [[ -n ${VSR_RUNTIME_DIR:-} ]]; then
    cp -r "$(realpath "$VSR_RUNTIME_DIR")" "$out/package"
    (cd "$out/package" && sha256sum *.py) > "$out/source.sha256"
    options+=(-v "$out/package:$scripts:ro")
fi
if [[ -n ${SGLANG_WAN21_VSR_DECODE_OPT:-} ]]; then
    options+=(-e SGLANG_WAN21_VSR_DECODE_OPT)
    echo "$SGLANG_WAN21_VSR_DECODE_OPT" > "$out/decode-opt.txt"
fi
checks=()
if [[ $comparison == frozen ]]; then
    if [[ -n ${VSR_LIGHT_REPORT:-} ]]; then
        cp "$VSR_LIGHT_REPORT" "$out/light-quality.json"
        options+=(-e VSR21_BENCHMARK_RGB_QUALITY=/out/light-quality.json)
    fi
    expected=$(python3 "$out/compare_frozen_r1.py" "$out" --expected-hash)
    checks+=(--expected-mp4-sha256 "$expected")
    # The frozen image predates per-request verification.
    cp "$repo/python/sglang/multimodal_gen/runtime/wan21_vsr/verify_suite.py" "$out/verify_suite.py"
    (cd "$out" && sha256sum verify_suite.py compare_frozen_r1.py) > "$out/verification.sha256"
    options+=(-v "$out/verify_suite.py:$scripts/verify_suite.py:ro")
fi
if [[ -n ${SGLANG_WAN21_VSR_BATCH_OPT:-} ]]; then
    options+=(-e SGLANG_WAN21_VSR_BATCH_OPT)
    echo "$SGLANG_WAN21_VSR_BATCH_OPT" > "$out/batch-opt.txt"
fi
for var in SGLANG_WAN21_VSR_VAE_DEVICE SGLANG_WAN21_VSR_DUAL_TILE SGLANG_WAN21_VSR_STAGE_OVERLAP \
    SGLANG_WAN21_VSR_SAMPLER_OPT SGLANG_WAN21_VSR_TAIL_REUSE_V2 SGLANG_WAN21_VSR_MEDIA_OPT SGLANG_WAN21_VSR_OFFLINE_WINDOWS \
    SGLANG_WAN21_VSR_VAE_EXPERIMENT SGLANG_WAN21_VSR_CLIP_EARLY_EXIT \
    SGLANG_WAN21_VSR_GEOMETRY_MASK SGLANG_WAN21_VSR_CACHE_ROPE SGLANG_WAN21_VSR_SPLIT_KV_WEIGHTS SGLANG_WAN21_VSR_WORKER_TEXT_KV \
    SGLANG_WAN21_VSR_PACKED_QKV SGLANG_WAN21_VSR_STA_ROPE SGLANG_WAN21_VSR_FP8_FFN \
    SGLANG_WAN21_VSR_FP8_FFN_LAYERS SGLANG_WAN21_VSR_FOLD_TEXT_PADDING SGLANG_WAN21_VSR_FUSED_NORM1; do
    if [[ -n ${!var:-} ]]; then
        options+=(-e "$var")
        echo "$var=${!var}" >> "$out/candidate.env"
    fi
done
if [[ -n ${VSR_X264_PRESET:-} ]]; then
    echo "VSR_X264_PRESET=$VSR_X264_PRESET" >> "$out/candidate.env"
    if [[ $comparison == live ]]; then
        cp "$repo/python/sglang/multimodal_gen/runtime/wan21_vsr/verify_suite.py" "$out/verify_suite.py"
        options+=(-v "$out/verify_suite.py:$scripts/verify_suite.py:ro")
    fi
fi
if [[ -n ${SGLANG_WAN21_VSR_STARTUP_CACHE:-} ]]; then
    cache=$(realpath -m "$SGLANG_WAN21_VSR_STARTUP_CACHE")
    mkdir -p "$cache"
    options+=(-v "$cache:/startup-cache" -e SGLANG_WAN21_VSR_STARTUP_CACHE=/startup-cache)
    echo "SGLANG_WAN21_VSR_STARTUP_CACHE=$cache" >> "$out/candidate.env"
fi
if [[ -n ${VSR_PIPELINE_FILE:-} ]]; then
    cp "$VSR_PIPELINE_FILE" "$out/wan21_vsr_pipeline.py"
    options+=(-v "$out/wan21_vsr_pipeline.py:${scripts%/*}/pipelines/wan21_vsr_pipeline.py:ro")
fi
if [[ -n ${VSR_OFFLOAD_FILE:-} ]]; then
    cp "$VSR_OFFLOAD_FILE" "$out/layerwise_offload.py"
    options+=(-v "$out/layerwise_offload.py:${scripts%/*}/utils/layerwise_offload.py:ro")
fi
runtime=(
    docker run --rm --init "${options[@]}" --gpus "\"device=$gpu\"" --ipc=host
    -e OMP_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=1
    -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1
    -e TORCHINDUCTOR_CACHE_DIR=/tmp/vsr-inductor -e TRITON_CACHE_DIR=/tmp/vsr-triton
    -v "$model:/models/wan21:ro" -v "$teacher:/models/teacher:ro" -v "$student:/models/student:ro"
    -v "$out/input:/workspace/vsr-source/test-data-v1:ro" -v "$out:/out"
    "$image_id"
)
# Parse the launch and its final checks together before the long-running worker starts.
{
    for kind in "${kinds[@]}"; do
        mkdir "$out/$kind"
        request_options=()
        if [[ $kind == native && -n ${VSR_X264_PRESET:-} ]]; then
            request_options+=(--x264-preset "$VSR_X264_PRESET")
        fi
        "${runtime[@]}" python "$scripts/verify_suite.py" "$kind" --decode "$mode" \
            --cases benchmark --no-trace "${request_options[@]}" "${checks[@]}" --output "/out/$kind" > "$out/$kind/run.log" 2>&1
    done
    if [[ $comparison == frozen ]]; then
        exec python3 "$out/compare_frozen_r1.py" "$out"
    fi
    status=0
    for case_name in warmup benchmark_0 benchmark_1 benchmark_2; do
        cmp --silent "$out/reference/$case_name.mp4" "$out/native/$case_name.mp4" || status=1
        "${runtime[@]}" python "$scripts/compare.py" --media \
            "/out/reference/$case_name.mp4" "/out/native/$case_name.mp4" \
            --output "/out/$case_name-media.json" || status=1
    done
    exit "$status"
}
