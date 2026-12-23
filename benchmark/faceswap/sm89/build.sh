#!/usr/bin/env bash
# Build a standalone H3 forward kernel. The service image and FA2 wheel stay intact.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(realpath "$here/../../..")
output=${FACESWAP_SM89_LIB:-$repo/outputs/faceswap/kernels/h3_sm89.so}
archive=$repo/outputs/faceswap/kernels/flash_attn-2.7.0.post2.tar.gz
mkdir -p "$(dirname "$output")"
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
if [[ -n ${FA2_ARCHIVE:-} || -f $archive ]]; then
    cp -- "${FA2_ARCHIVE:-$archive}" "$work/fa2.tar.gz"
else
    curl -fLsS --retry 2 --connect-timeout 10 --max-time 90 \
        https://files.pythonhosted.org/packages/40/2c/90bf7f2b4800708e3a8a62694c935283b492384a0a791cfefbedd9138e1b/flash_attn-2.7.0.post2.tar.gz \
        -o "$work/fa2.tar.gz"
fi
echo "62244de20dabad9a42d0636f6b2ea4c051d33df179a0b3bea4352502ebca1466  $work/fa2.tar.gz" | sha256sum -c -
tar -xzf "$work/fa2.tar.gz" -C "$work" --strip-components=1 flash_attn-2.7.0.post2/csrc
patch --batch -d "$work/csrc/flash_attn/src" -p0 < "$here/softmax.patch"
patch --batch -d "$work/csrc/flash_attn/src" -p0 < "$here/forward.patch"
docker run --rm --network none --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -v "$work:/build" -v "$here:/src:ro" -w /build --entrypoint /bin/bash \
    "${FACESWAP_IMAGE:-faceswap-l40s:service}" -ec '
    include=$(/opt/conda/bin/python -c "import sysconfig; print(sysconfig.get_path(\"purelib\") + \"/torch/include\")")
    compile() {
        local name=$1
        shift
        nvcc -std=c++17 --expt-relaxed-constexpr --expt-extended-lambda -O3 -arch=sm_89 \
            --use_fast_math -c -Xcompiler=-fPIC -Xptxas=-v -D_GLIBCXX_USE_CXX11_ABI=0 \
            -I"$include" -Icsrc/flash_attn/src -Icsrc/cutlass/include \
            "$@" /src/h3.cu -o "$name.o"
    }
    compile base &
    jobs=($!)
    for width in 0 32 64; do
        compile "forward$width" -DH3_FORWARD_WIDTH="$width" &
        jobs+=($!)
    done
    for pid in "${jobs[@]}"; do wait "$pid"; done
    nvcc --shared --cudart=shared -arch=sm_89 base.o forward*.o -o h3_sm89.so'
temp=$(mktemp "$output.XXXXXXXX")
install -m 755 "$work/h3_sm89.so" "$temp"
mv -f -- "$temp" "$output"
echo "Built $output"
