#!/usr/bin/env bash
# Launch the project GPU runtime or a standalone SAM3 image.
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
name=${SAM3_CONTAINER:-sam3-dev}
port=${SAM3_PORT:-30000}
output=${SAM3_OUTPUT:-$root/resources/sam3/outputs/$name}
mode=${SAM3_RUNTIME:-project}
image=${SAM3_IMAGE:-sglang-sam3:local}
test -s resources/sam3/checkpoints/sam3.pt || { echo '缺少 resources/sam3/checkpoints/sam3.pt' >&2; exit 1; }
args=()
case "$mode" in
  project)
    args+=(-v "$root/python:/work/python:ro"
      -v "$root/scripts/sam3_get_task.py:/work/scripts/sam3_get_task.py:ro"
      -v "$root/scripts/sam3_alignment.py:/work/scripts/sam3_alignment.py:ro")
    if [[ "${SKIP_BUILD:-0}" == 1 ]]; then
      docker image inspect "$image" >/dev/null
    else
      SAM3_IMAGE="$image" bash scripts/build_sam3_image.sh
    fi
    ;;
  standalone)
    docker image inspect "$image" >/dev/null
    ;;
  *) echo 'SAM3_RUNTIME 应取 project 或 standalone' >&2; exit 2 ;;
esac
mkdir -p "$output"
if [[ -n "${SAM3_STATE_DIR:-}" ]]; then
  mkdir -p -m 700 "$SAM3_STATE_DIR"
  args+=(-v "$(realpath "$SAM3_STATE_DIR"):/state")
else
  args+=(-v "sam3-state-$name:/state")
fi
if [[ -d "$root/config" ]]; then
  args+=(-v "$root/config:/work/config:ro")
fi
docker run -d --name "$name" --gpus "device=${SAM3_GPU:-0}" --shm-size=12g \
  -p "${SAM3_BIND:-127.0.0.1}:$port:30000" -w /work --user "$(id -u):$(id -g)" \
  -v "$root/resources/sam3:/work/resources/sam3:ro" -v "$(realpath "$output"):/results" \
  -e USER=sam3 -e LOGNAME=sam3 -e HOME=/results -e XDG_CACHE_HOME=/results/.cache \
  -e PYTHONDONTWRITEBYTECODE=1 -e SGLANG_SAM3_OUTPUT_DIR=/results/jobs \
  -e SGLANG_SAM3_DB_PATH=/state/tasks.sqlite3 -e SGLANG_SAM3_CALLBACK_TEMPLATE "${args[@]}" "$image" \
  --model-path resources/sam3/checkpoints/sam3.pt --num-gpus 1 --host 0.0.0.0 --port 30000
echo "查看启动日志: docker logs -f $name"
