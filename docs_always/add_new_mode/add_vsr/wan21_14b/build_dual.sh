#!/usr/bin/env bash
# Usage: bash build_dual.sh /path/to/vsr-diffuser-3 [image:tag]
set -euo pipefail
source_root=${1:?Provide the original vsr-diffuser-3 checkout}
tag=${2:-sglang-vsr-wan21-14b:20261130}
recipe_dir=$(cd "$(dirname "$0")" && pwd)
repo_root=$(cd "$recipe_dir/../../../.." && pwd)
rel=docs_always/add_new_mode/add_vsr/wan21_14b
tar --exclude=__pycache__ --exclude='*.pyc' -cf - \
    -C "$repo_root" python "$rel/Dockerfile.dual" "$rel/wan21_14b_runtime_extra.txt" \
    -C "$source_root" scripts_wan21/infer_sr_ar.py wan21 \
  | docker build --network=host -f "$rel/Dockerfile.dual" -t "$tag" -
