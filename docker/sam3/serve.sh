#!/usr/bin/env bash
set -euo pipefail
for dir in /opt/conda/lib/python3.11/site-packages/nvidia/*/lib; do
  LD_LIBRARY_PATH="$dir:${LD_LIBRARY_PATH:-}"
done
export LD_LIBRARY_PATH="/usr/local/ffmpeg7.1/lib:$LD_LIBRARY_PATH"
export PYTHONPATH=/work/.local/sam3-gpu/torch29:/work/.local/sam3-gpu/compat:/work/.local/sam3-gpu/deps:/work/python:/work/.local/sam3-test/deps
exec python -u -c 'from sglang.cli.main import main; main()' serve "$@"
