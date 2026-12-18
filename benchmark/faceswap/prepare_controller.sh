#!/usr/bin/env bash
# Build the relocatable, read-only SGLang environment on the Docker host.
# The model process continues to use /opt/conda/bin/python inside the image.
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
lock="$here/controller-py312.lock"
version=3.12.16
target=${1:-${SGLANG_CONTROLLER_ROOT:-}}
if [[ $# -gt 1 || -z $target || $target == --help || $target == -h ]]; then
    echo "Usage: $0 DESTINATION  (or set SGLANG_CONTROLLER_ROOT)" >&2
    if [[ $target == --help || $target == -h ]]; then exit 0; fi
    exit 2
fi
if [[ $(uname -sm) != 'Linux x86_64' ]]; then
    echo "Build the CUDA controller on a Linux x86_64 host." >&2
    exit 2
fi
command -v uv >/dev/null || { echo 'Install uv on the Docker host first.' >&2; exit 2; }
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
target=$(realpath -m -- "$target")

check_controller() {
    local root=$1
    uv --no-config pip check --python "$root/bin/python3"
    "$root/bin/python3" -IB - "$root" "$lock" "$version" <<'PY'
import importlib.metadata
import platform
import sys
from pathlib import Path

root, lock, version = sys.argv[1:]
if platform.python_version() != version or Path(sys.prefix).resolve() != Path(root):
    raise SystemExit("Wrong controller interpreter or installation prefix")
for line in Path(lock).read_text().splitlines():
    if not line or line.startswith("#"):
        continue
    package, pinned = line.split("==")
    actual = importlib.metadata.version(package)
    if actual != pinned:
        raise SystemExit(f"{package} {actual} differs from the pinned {pinned}")

import torch

if torch.version.cuda != "13.0":
    raise SystemExit(f"Expected a CUDA 13.0 PyTorch wheel, got {torch.__version__}")
print(f"Python {version}, torch {torch.__version__}, CUDA {torch.version.cuda}")
PY
}

if [[ -e $target ]]; then
    if [[ ! -x $target/bin/python3 ]] || ! cmp -s "$lock" "$target/controller-py312.lock"; then
        echo "Existing destination does not match the controller lock: $target" >&2
        exit 2
    fi
    check_controller "$target"
else
    parent=$(dirname -- "$target")
    mkdir -p -- "$parent"
    stage=$(mktemp -d "$parent/.sglang-controller-XXXXXXXX")
    trap 'rm -rf -- "$stage"' EXIT

    # A conventional venv links to a host interpreter unavailable in Docker.
    # Copy the uv-managed CPython distribution, excluding any local packages.
    uv --no-config python install --no-bin "$version"
    py=$(uv --no-config python find --no-project --system --managed-python --resolve-links "$version")
    prefix=$(dirname -- "$(dirname -- "$py")")
    tar -C "$prefix" --exclude='./lib/python3.12/site-packages' -cf - . | tar -C "$stage" -xf -
    packages="$stage/lib/python3.12/site-packages"
    mkdir -p -- "$packages"
    uv --no-config pip sync --python "$stage/bin/python3" --target "$packages" \
        --strict --only-binary :all: "$lock"
    cp -- "$lock" "$stage/controller-py312.lock"
    check_controller "$stage"
    mv -nT -- "$stage" "$target"
    if [[ -d $stage ]]; then
        echo "Destination appeared during setup: $target" >&2
        exit 1
    fi
    trap - EXIT
fi
printf 'export SGLANG_CONTROLLER_ROOT=%q\n' "$target"
