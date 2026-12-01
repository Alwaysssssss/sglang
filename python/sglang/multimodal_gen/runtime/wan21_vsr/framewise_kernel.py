"""One-pass BF16 writes for Wan's per-frame modulation and gated residual."""

import torch
import triton
import triton.language as tl


@triton.jit
def _framewise_kernel(
    X, SCALE, ADDEND, OUT,
    rows_per_frame, frames,
    scale_batch_stride, scale_frame_stride,
    addend_batch_stride, addend_frame_stride,
    WIDTH: tl.constexpr, MODULATION: tl.constexpr, BLOCK: tl.constexpr,
):
    frame_id = tl.program_id(1).to(tl.int64)
    batch = frame_id // frames
    frame = frame_id % frames
    elements = rows_per_frame.to(tl.int64) * WIDTH
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = i < elements
    offset = frame_id * elements + i
    channel = i % WIDTH
    x = tl.load(X + offset, valid, other=0).to(tl.float32)
    scale = tl.load(SCALE + batch * scale_batch_stride + frame * scale_frame_stride + channel)
    if MODULATION:
        shift = tl.load(ADDEND + batch * addend_batch_stride + frame * addend_frame_stride + channel)
        result = x * (1.0 + scale) + shift
    else:
        residual = tl.load(ADDEND + offset, valid, other=0).to(tl.float32)
        result = residual + x * scale
    tl.store(OUT + offset, result.to(tl.bfloat16), valid)


def framewise_affine(x, scale, addend, *, modulation):
    batch, frames, rows, width = x.shape
    out = torch.empty_like(x, dtype=torch.bfloat16)
    block = 2048
    grid = (triton.cdiv(rows * width, block), batch * frames)
    with torch.cuda.device(x.device):
        _framewise_kernel[grid](
            x, scale, addend, out, rows, frames,
            scale.stride(0), scale.stride(1), addend.stride(0), addend.stride(1),
            width, modulation, block,
            # Eager rounds the FP32 product before the addition.
            enable_fp_fusion=False,
        )
    return out
