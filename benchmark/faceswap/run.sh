#!/usr/bin/env bash
# GPU=0 bash benchmark/faceswap/run.sh serve
# GPU=2,3 bash benchmark/faceswap/run.sh serve --dit-tp 2
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(realpath -e "$here/../..")
mkdir -p -- "${OUT_ROOT:-$repo/outputs/faceswap}"
out=$(realpath -e "${OUT_ROOT:-$repo/outputs/faceswap}")
port=${PORT:-30000}
action=${1:-check}
if (( $# )); then shift; fi
image=${FACESWAP_IMAGE:-faceswap-l40s:vsr-zy-v1}
lifecycle=(--rm)
background=false
if [[ $action == service ]]; then
    : "${SERVER_CONTAINER:?Set SERVER_CONTAINER to a unique instance name}"
    : "${OUT_ROOT:?Set OUT_ROOT to a dedicated instance directory}"
    : "${GPU:?Set GPU to the physical device list}"
    image=${FACESWAP_IMAGE:-faceswap-l40s:service}
    # Serialize the preflight and container creation for this account.
    exec {launch_fd}>>"${XDG_RUNTIME_DIR:-/tmp}/sglang-faceswap-$UID.lock"
    flock "$launch_fd"
    docker image inspect "$image" >/dev/null
    if docker container inspect "$SERVER_CONTAINER" >/dev/null 2>&1; then
        echo "Container already exists: $SERVER_CONTAINER" >&2
        exit 2
    fi
    if [[ ! $GPU =~ ^[0-9]+(,[0-9]+)*$ ]]; then
        echo 'GPU must be a comma-separated list of physical indices' >&2
        exit 2
    fi
    if [[ -n $(docker ps -a --filter "volume=$out" --format '{{.ID}}') ]]; then
        echo "Output directory already mounted: $out" >&2
        exit 2
    fi
    python3 - "$port" <<'CHECK'
import socket, sys
port = int(sys.argv[1])
if not 1 <= port <= 65535:
    raise SystemExit("Expected a port in [1, 65535]")
with socket.socket() as sock:
    try:
        sock.bind(("127.0.0.1", port))
    except OSError as exc:
        raise SystemExit(f"Cannot publish 127.0.0.1:{port} ({exc.strerror})") from None
CHECK
    lifecycle=(-d --restart unless-stopped --stop-timeout 120)
    IFS=, read -ra requested_gpus <<< "$GPU"
    for device in "${requested_gpus[@]}"; do
        label="sglang.faceswap.gpu.$device"
        if [[ -n $(docker ps --filter "label=$label" --format '{{.ID}}') ]]; then
            echo "GPU $device is reserved by another FaceSwap service" >&2
            exit 2
        fi
        lifecycle+=(--label "$label=1")
    done
    active=$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader,nounits)
    if [[ -n $active ]]; then
        echo "There are active compute processes on GPU $GPU" >&2
        exit 2
    fi
    usage=$(nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits)
    max_used=${FACESWAP_MAX_USED_MIB:-1024}
    [[ $max_used =~ ^[0-9]+$ ]] || { echo 'Invalid FACESWAP_MAX_USED_MIB' >&2; exit 2; }
    while read -r used; do
        if (( used > max_used )); then
            echo "Selected GPU is already in use ($used MiB)" >&2
            exit 2
        fi
    done <<< "$usage"
    background=true
    action=serve
fi
requires_assets=true
case $action in
    bench-bf16|bench-sp-exchange|bench-attention|bench-sm89|bench-static-media) requires_assets=false ;;
esac
if [[ $requires_assets == true ]]; then
    source_root=$(realpath -e "${FACESWAP_ROOT:-$repo/../faceswap}")
    data=$(realpath -e "${DATA_DIR:-$source_root/datas/frame_lengths}")
fi
if [[ $action == bench ]]; then
    if [[ -n ${SERVER_CONTAINER:-} ]]; then
        # Run probes, HTTP requests and decoding with the server image's
        # Python and FFmpeg. Only paths mounted by serve are visible here.
        exec docker exec -e NO_PROXY=127.0.0.1 -e no_proxy=127.0.0.1 \
            "$SERVER_CONTAINER" /opt/conda/bin/python -Bu /sglang/benchmark/faceswap/bench.py \
            --data-root "$data" --output-root "$out" --url http://127.0.0.1:30000 "$@"
    fi
    exec python3 "$here/bench.py" --data-root "$data" --output-root "$out" \
        --url "http://127.0.0.1:$port" "$@"
fi

asset_mounts=()
if [[ $requires_assets == true ]]; then
    shared=/afs-mt/shanhai-ai/zhouyang
    model=$(realpath -e "${MODEL_PATH:-$shared/model_weights/MiniMax-H3}")
    qwen=$(realpath -e "${QWEN_PATH:-$shared/model_weights/Qwen3-VL-4B-Instruct}")
    default_lora=$source_root/weights/pytorch_lora_weights.safetensors
    [[ -f $default_lora ]] || default_lora=$shared/test/faceswap/weights/pytorch_lora_weights.safetensors
    lora=$(realpath -e "${LORA:-$default_lora}")
    args=(--data-root "$data" --output-root "$out" --model-path "$model" --qwen-path "$qwen" --lora "$lora")
    deployment=(--faceswap-root /app "${args[@]}")
    asset_mounts=(-v "$source_root/infer_headswap.py:/app/infer_headswap.py:ro"
                  -v "$data:$data:ro" -v "$lora:$lora:ro" -v "$model:$model:ro" -v "$qwen:$qwen:ro")
fi
container_args=()
if [[ " $* " =~ [[:space:]]--startup-cache[=[:space:]](all|lora|adaln)[[:space:]] ]]; then
    startup=${FACESWAP_STARTUP_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/sglang/faceswap-h3}
    mkdir -p -m 700 -- "$startup"
    asset_mounts+=(-v "$(realpath -e "$startup"):/opt/faceswap-startup"
                   -e FACESWAP_STARTUP_DIR=/opt/faceswap-startup)
fi
needs_sm89=false
if [[ $action == bench-sm89 || $action == bench-static-media ||
      " $* " == *" --sm89-attention "* || " $* " == *" --sm89 "* ]]; then
    needs_sm89=true
fi
if [[ $needs_sm89 == true || -n ${FACESWAP_SM89_LIB:-} || " $* " == *" --dit-sp-tuned "* ]]; then
    lib=${FACESWAP_SM89_LIB:-$repo/outputs/faceswap/kernels/h3_sm89.so}
    if [[ -f $lib ]]; then
        asset_mounts+=(-v "$(realpath -e "$lib"):/opt/faceswap-sm89.so:ro")
    elif [[ $needs_sm89 == true ]]; then
        echo "Missing $lib. Run bash benchmark/faceswap/sm89/build.sh before using --sm89-attention." >&2
        exit 2
    fi
fi
case $action in
    check)
        export PYTHONPATH="$repo/python/sglang/multimodal_gen"
        exec python3 -B "$here/run.py" check --faceswap-root "$source_root" "${args[@]}" "$@" ;;
    test)
        deployment=()
        entry=(-m unittest discover -v -s /sglang/benchmark/faceswap) ;;
    test-parallel)
        deployment=()
        container_args+=(-e "FACESWAP_TEST_LONG=${FACESWAP_TEST_LONG:-0}")
        entry=(-m unittest discover -v -s /sglang/benchmark/faceswap -p 'test_parallel*.py') ;;
    test-native)
        deployment=()
        entry=(/sglang/python/sglang/multimodal_gen/test/unit/test_faceswap_pipeline.py -v) ;;
    bench-fusion)
        deployment=(--output-root "$out")
        entry=(/sglang/benchmark/faceswap/bench_fusion.py) ;;
    bench-bf16)
        deployment=(--output-root "$out")
        entry=(/sglang/benchmark/faceswap/bench_bf16.py) ;;
    bench-ffn)
        deployment=(--model-path "$model" --output-root "$out")
        entry=(/sglang/benchmark/faceswap/bench_ffn.py) ;;
    bench-epilogue)
        deployment=(--model-path "$model" --output-root "$out")
        entry=(/sglang/benchmark/faceswap/bench_swiglu_epilogue.py) ;;
    bench-attention)
        deployment=()
        entry=(/sglang/benchmark/faceswap/bench_attention_triton.py) ;;
    bench-sm89|bench-static-media|bench-residual)
        report=$(mktemp -d "$out/$action-XXXXXXXX")/results.json
        echo "Report in $report"
        case $action in
            bench-sm89) entry=(/sglang/benchmark/faceswap/bench_sm89_forward.py)
                        deployment=(--out "$report") ;;
            bench-static-media) entry=(/sglang/benchmark/faceswap/bench_static_media.py)
                                deployment=(--output "$report") ;;
            bench-residual) entry=(/sglang/benchmark/faceswap/bench_residual_gemm.py)
                            deployment=(--model-path "$model" --output "$report") ;;
        esac ;;
    bench-sp-exchange)
        deployment=()
        entry=(/sglang/benchmark/faceswap/bench_sp_exchange.py) ;;
    bench-sp-fast)
        entry=(/sglang/benchmark/faceswap/bench_sp_fast.py) ;;
    tune)
        entry=(/sglang/benchmark/faceswap/tune.py) ;;
    verify-silence)
        deployment=(--model-path "$model")
        entry=(/sglang/benchmark/faceswap/verify_silence.py) ;;
    verify-inputs)
        deployment=(--model-path "$model" --output-root "$out")
        entry=(/sglang/benchmark/faceswap/verify_inputs.py) ;;
    verify-vl-overlap)
        deployment=(--model-path "$model" --output-root "$out")
        entry=(/sglang/benchmark/faceswap/verify_vl_overlap.py) ;;
    verify-vae)
        deployment=(--model-path "$model" --output-root "$out")
        entry=(/sglang/benchmark/faceswap/verify_vae.py) ;;
    verify-adaln)
        deployment=(--model-path "$model" --lora "$lora")
        entry=(/sglang/benchmark/faceswap/verify_adaln.py) ;;
    serve)
        if [[ $background == true ]] && [[ ! -f $source_root/infer_headswap.py || ! -f $lora || ! -d $model || ! -d $qwen || ! -d $data ]]; then
            echo "Missing FaceSwap assets" >&2
            exit 2
        fi
        container_args=(-p "127.0.0.1:$port:30000" -e "OUT_ROOT=$out"
            -e "FACESWAP_HOST_GPUS=${GPU:-0}" -e "FACESWAP_HOST_PORT=$port"
            --health-cmd "/opt/conda/bin/python -c 'import urllib.request; urllib.request.urlopen(\"http://127.0.0.1:30000/health\", timeout=5)'"
            --health-start-period=10m --health-interval=20s --health-timeout=10s --health-retries=3)
        for key in FACESWAP_PIPELINE FACESWAP_ALLOWED_ORIGINS FACESWAP_MAX_INPUT_BYTES SGLANG_CLOUD_STORAGE_TYPE \
            SGLANG_S3_BUCKET_NAME SGLANG_S3_ENDPOINT_URL SGLANG_S3_REGION_NAME \
            SGLANG_S3_ACCESS_KEY_ID SGLANG_S3_SECRET_ACCESS_KEY; do
            if [[ -v $key ]]; then container_args+=(-e "$key"); fi
        done
        if [[ -n ${SERVER_CONTAINER:-} ]]; then
            container_args+=(--name "$SERVER_CONTAINER")
        fi
        entry=(/sglang/docs_always/add_new_mode/add_faceswap/scripts/serve_faceswap.py --host 0.0.0.0 --port 30000) ;;
    doctor|batch|verify|baseline|replay)
        entry=(/sglang/benchmark/faceswap/run.py "$action") ;;
    *)
        echo 'Usage: run.sh {check|doctor|test|test-parallel|test-native|tune|verify-silence|verify-inputs|verify-vl-overlap|verify-vae|verify-adaln|serve|service|bench|bench-fusion|bench-bf16|bench-ffn|bench-epilogue|bench-attention|bench-sm89|bench-static-media|bench-residual|bench-sp-exchange|bench-sp-fast|batch|baseline|verify|replay} [options]' >&2
        exit 2 ;;
esac

# On large hosts the default intra-op pool can slow the CPU side of LoRA
# merging. Keep the image defaults unless the operator opts into a limit.
if [[ -n ${FACESWAP_CPU_THREADS:-} ]]; then
    if [[ ! $FACESWAP_CPU_THREADS =~ ^[1-9][0-9]*$ ]]; then
        echo "FACESWAP_CPU_THREADS must be a positive integer" >&2
        exit 2
    fi
    container_args+=(-e "OMP_NUM_THREADS=$FACESWAP_CPU_THREADS"
                     -e "MKL_NUM_THREADS=$FACESWAP_CPU_THREADS")
fi

# Optional, read-only Python packages built for this image. Do not replace
# the release Torch, FlashAttention, transformers or FFmpeg installations.
pypath=/sglang/python:/sglang/python/sglang/multimodal_gen:/app:/app/headswap:/opt/faceswap-storage
if [[ -n ${SGLANG_DEPS:-} ]]; then
    extra=$(realpath -e "$SGLANG_DEPS")
    container_args+=(-v "$extra:/sglang/deps:ro")
    pypath=$pypath:/sglang/deps
fi

# The control plane may use a separate Python build inside the same image.
# Only native launches need it. The checkpoint loader and inference always
# execute in the image's original /opt/conda environment.
model_python=/opt/conda/bin/python
python_bin=$model_python
controller=${SGLANG_CONTROLLER_ROOT:-${XDG_CACHE_HOME:-$HOME/.cache}/sglang/faceswap-controller-py312}
native=false
if [[ $action == doctor || $action == test-native || " $* " == *" --via-pipeline "* ]] ||
   [[ $action == serve && " $* " != *" --runtime direct "* && " $* " != *" --runtime=direct "* ]]; then
    native=true
fi

visible=0
allocator=expandable_segments:True
parallel=false
if [[ $action == test-parallel || $action == bench-sp-exchange || $action == verify-vl-overlap ]] ||
   [[ ( $action == verify-vae || $action == verify-inputs ) && " $* " =~ [[:space:]]--parallel-sizes[=[:space:]] ]] ||
   [[ " $* " =~ [[:space:]]--dit-(tp|sp)[=[:space:]][248][[:space:]] ]] ||
   [[ $action == tune && " $* " =~ [[:space:]]--parallel-step[=[:space:]] ]]; then
    parallel=true
    # PyTorch 2.5 expandable segments can be unmapped on peer devices when
    # single-process NCCL first reads another device's buffer.
    allocator=expandable_segments:False
    # CUDA enumerates Docker's host GPU selection as 0,1 even for GPU=3,6.
    IFS=, read -ra host_devices <<< "${GPU:-0}"
    for ((i=1; i<${#host_devices[@]}; i++)); do visible+=",$i"; done
fi
if [[ $native == true ]]; then
    if [[ -n ${SGLANG_CONTROLLER_ROOT:-} || -f "$controller/controller-py312.lock" ]]; then
        controller=$(realpath -e "$controller")
        [[ -x "$controller/bin/python3" ]] || { echo "No Python in $controller" >&2; exit 2; }
        container_args+=(-v "$controller:/sglang/controller:ro")
        python_bin=/sglang/controller/bin/python3
    fi
    # A parallel model needs a private CUDA mask even if the controller and
    # the engine use the same interpreter. Keep the scheduler on one device.
    if [[ $parallel == true ]]; then
        container_args+=(-e "SGLANG_FACESWAP_ENGINE_CUDA_VISIBLE_DEVICES=$visible")
        visible=0
    fi
    if [[ $parallel == true || $python_bin != "$model_python" ]]; then
        container_args+=(-e "SGLANG_FACESWAP_ENGINE_PYTHON=$model_python")
    fi
fi
if [[ " $* " == *" --pin-before-merge "* ]]; then
    # Parallelize first touch before registering large BF16 host buffers.
    allocator+=,pinned_use_cuda_host_register:True,pinned_num_register_threads:8
fi

mounts=(-v "$repo/python:/sglang/python:ro" -v "$here:/sglang/benchmark/faceswap:ro"
        -v "$repo/docs_always/add_new_mode/add_faceswap:/sglang/docs_always/add_new_mode/add_faceswap:ro"
        "${asset_mounts[@]}" -v "$out:$out")
if [[ $background == true ]]; then
    # Reject incompatible arguments before enabling the Docker restart policy.
    docker run --rm --user "$(id -u):$(id -g)" -e "PYTHONPATH=$pypath" \
        -e "FACESWAP_HOST_GPUS=$GPU" -e "FACESWAP_PYTHON=$python_bin" \
        "${mounts[@]}" -w /app --entrypoint "$model_python" "$image" -Bc '
import importlib.util, os
from runtime.faceswap.cli import check_weights, parse_serve_args
args = parse_serve_args()
if args.runtime == "sglang" and os.environ["FACESWAP_PYTHON"] == "/opt/conda/bin/python" and not importlib.util.find_spec("fastapi"):
    raise SystemExit("Prepare the SGLang controller with benchmark/faceswap/prepare_controller.sh")
devices = os.environ["FACESWAP_HOST_GPUS"].split(",")
if len(set(devices)) != len(devices) or len(devices) != args.dit_sp * args.dit_tp:
    raise SystemExit("Select exactly dit_sp * dit_tp distinct physical GPUs")
check_weights(args)
' "${deployment[@]}" "$@" >&2
fi

# Match faceswap/run_frame_lengths.sh: the image supplies headswap/ and
# lightx2v/. Mount the checkout's recipe, the new SGLang code and the same weights.
exec docker run "${lifecycle[@]}" --init --runtime=nvidia \
    -e "NVIDIA_VISIBLE_DEVICES=${GPU:-0}" -e NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    -e "CUDA_VISIBLE_DEVICES=$visible" -e PLATFORM=cuda -e TOKENIZERS_PARALLELISM=false \
    -e DTYPE=BF16 -e RECORDER_MODE=0 -e PROFILING_DEBUG_LEVEL=2 \
    -e "PYTORCH_CUDA_ALLOC_CONF=$allocator" \
    -e "PYTHONPATH=$pypath" \
    --user "$(id -u):$(id -g)" -e HOME=/tmp --shm-size=8g --ulimit memlock=-1:-1 \
    "${mounts[@]}" "${container_args[@]}" -w /app --entrypoint "$python_bin" \
    "$image" -Bu "${entry[@]}" "${deployment[@]}" "$@"
