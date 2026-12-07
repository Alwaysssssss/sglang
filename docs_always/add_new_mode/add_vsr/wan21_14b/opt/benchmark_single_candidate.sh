#!/usr/bin/env bash
# Usage: bash benchmark_single_candidate.sh [--require-quality] NEW_OUTPUT_DIR [GPU] [ENV_FILE]
#        bash benchmark_single_candidate.sh [--require-quality] --from-quality EXISTING_OUTPUT_DIR [GPU]
set -euo pipefail
resume=0
require_quality=0
if [[ ${1:-} == --require-quality ]]; then require_quality=1; shift; fi
if [[ ${1:-} == --from-quality ]]; then resume=1; shift; fi
out=$(realpath -m "${1:?Provide a fresh result directory}")
gpu=${2:-5}
d=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$d/../../../../.." && pwd)
preset=${3:-$d/r1_single_experimental.env}
hist=$repo/output_results/vsr_wan21_14b
ref=${VSR_REFERENCE:-$hist/reference-r1-controlled}
src=${VSR_SOURCE:-/afs-mt/shanhai-ai/liuh/SwiftVR/vsr-diffuser-3}
teacher=${VSR_TEACHER:-$src/ckpts/teachers/sr_ar_mix_r128_sta_s06_degE__step_2600__lora}
student=${VSR_STUDENT:-$src/ckpts/dmd_v4_euler_step300}
model=${VSR_MODEL:-/afs-mt/shanhai-ai/liuh/Wan2.1-I2V-14B-720P-Diffusers}
image=$(docker image inspect --format '{{.Id}}' "${VSR_IMAGE:-sglang-vsr-wan21-14b:20261201-vae}")
clip=wechat_20260806_140526.mp4
runtime=$repo/python/sglang/multimodal_gen/runtime
pkg=/opt/sglang/python/sglang/multimodal_gen/runtime/wan21_vsr
gpu_info=(nvidia-smi -i "$gpu" --query-gpu=index,uuid,name,memory.total,driver_version,power.limit --format=csv)
if (( resume )); then
    [[ -f "$out/quality/full.mp4" && ! -e "$out/native/run.log" ]]
    (cd "$out" && sha256sum --check --quiet source.sha256)
    [[ $(cat "$out/image-id.txt") == "$image" ]]
    diff -u "$out/device.csv" <("${gpu_info[@]}")
else
    mkdir -p "$(dirname "$out")"
    mkdir "$out"
    mkdir "$out"/{input,package,quality,native}
    cp "$preset" "$out/candidate.env"
    cp "${VSR_INPUT_DIR:-$hist/lossless-r1-20261201T111842/input}/$clip" "$out/input/"
    cp "$runtime/wan21_vsr/"*.py "$out/package/"
    cp "$runtime/pipelines/wan21_vsr_pipeline.py" "$runtime/utils/layerwise_offload.py" "$out/"
    cp "$d/swiftvr_r1_baseline.json" "$out/reference-baseline.json"
    cp "$d/verify_light_hits.py" "$d/compare_frozen_r1.py" "$out/"
    (cd "$out" && sha256sum package/*.py wan21_vsr_pipeline.py layerwise_offload.py candidate.env) > "$out/source.sha256"
    echo "$image" > "$out/image-id.txt"
    "${gpu_info[@]}" > "$out/device.csv"
fi
if [[ -e "$out/verification.sha256" ]]; then
    (cd "$out" && sha256sum --check --quiet verification.sha256)
else
    mkdir "$out/verification"
    cp "$runtime/wan21_vsr/"{verify_suite,trace,compare,candidate_alignment}.py "$out/verification/"
    cp "$d/summarize_single_candidate.py" "$out/verification/"
    (cd "$out" && sha256sum verification/*.py) > "$out/verification.sha256"
fi
python3 "$out/compare_frozen_r1.py" "$out" --check-input
python3 - "$out/reference-baseline.json" "$ref/full.mp4" <<'PY'
import hashlib, json, sys
from pathlib import Path
assert hashlib.sha256(Path(sys.argv[2]).read_bytes()).hexdigest() == json.loads(Path(sys.argv[1]).read_text())["output"]["sha256"]
PY
unset VSR_X264_PRESET
source "$out/candidate.env"
if [[ -n ${VSR_COMPILE_CACHE_DIR:-} ]]; then
    scratch=$(realpath "$VSR_COMPILE_CACHE_DIR")
else
    scratch=$(docker volume create)
    trap 'docker volume rm "$scratch" >/dev/null' EXIT
fi
base=(docker run --rm --init --ipc=host -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=1
    -v "$out:/out" -v "$ref:/reference:ro")
quality_package=(-v "$out/package:$pkg:ro")
worker=("${base[@]}" --gpus "device=$gpu" --env-file "$out/candidate.env" -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1
    -e TORCHINDUCTOR_CACHE_DIR=/cache/inductor -e TRITON_CACHE_DIR=/cache/triton -v "$scratch:/cache"
    -v "$out/wan21_vsr_pipeline.py:${pkg%/*}/pipelines/wan21_vsr_pipeline.py:ro"
    -v "$out/layerwise_offload.py:${pkg%/*}/utils/layerwise_offload.py:ro"
    -v "$out/input:/workspace/vsr-source/test-data-v1:ro" -v "$teacher:/models/teacher:ro"
    -v "$student:/models/student:ro" -v "$model:/models/wan21:ro")
request=(native --decode decode --x264-preset "${VSR_X264_PRESET:-slow}")
if (( ! resume )); then
    "${worker[@]}" "${quality_package[@]}" -e SGLANG_WAN21_VSR_DIT_HITS=/out/quality/dit-hits.jsonl "$image" python "$pkg/verify_suite.py" "${request[@]}" \
        --cases full --output /out/quality > "$out/quality/run.log" 2>&1
fi
# A completed comparison may reject this experimental preset on pixel quality.
rc=
if [[ ! -s "$out/quality/alignment.json" ]]; then
    rc=0
    "${base[@]}" "${quality_package[@]}" "$image" python "$pkg/compare.py" --light-case full /reference /out/quality \
        --output /out/quality/alignment.json > "$out/quality/compare.log" 2>&1 || rc=$?
fi
python3 - "$out/quality/alignment.json" "$rc" "$require_quality" <<'PY'
import hashlib, json, sys
from pathlib import Path
report = Path(sys.argv[1])
a = json.loads(report.read_text())
if (sys.argv[2] and int(sys.argv[2]) != int(not a["passed"])) or any(a[k]["frames"] != 121 for k in ("pre_encode", "delivered")):
    raise SystemExit("Incomplete R1 pixel comparison")
if hashlib.sha256((report.parent / "full.mp4").read_bytes()).hexdigest() != a["candidate_mp4_sha256"]:
    raise SystemExit("Traced candidate MP4 differs from its quality report")
if sys.argv[3] == "1" and not a["passed"]:
    print(f"Candidate rejected before timing; see {report}", file=sys.stderr)
    raise SystemExit(3)
PY
mkdir "$out/timing-package"
cp "$out/package/"*.py "$out/timing-package/"
cp "$out/verification/"{verify_suite,trace,compare,candidate_alignment}.py "$out/timing-package/"
(cd "$out" && sha256sum timing-package/*.py) > "$out/timing-source.sha256"
"${worker[@]}" -v "$out/timing-package:$pkg:ro" "$image" python "$pkg/verify_suite.py" "${request[@]}" --cases benchmark --no-trace \
    --candidate-quality-reference /reference --output /out/native > "$out/native/run.log" 2>&1
python3 "$out/verification/summarize_single_candidate.py" "$out" --reference-dir "$ref"
