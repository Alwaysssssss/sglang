"""One-pass BF16 writes for Wan's per-frame modulation and gated residual."""

import torch
import triton
import triton.language as tl


@triton.jit
def _norm_modulate_row(
    X, SCALE, SHIFT, OUT, TOKENS_PER_FRAME: tl.constexpr, WIDTH: tl.constexpr,
    SCALE_STRIDE: tl.constexpr, SHIFT_STRIDE: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    x = tl.load(X + row * WIDTH + col, col < WIDTH, other=0).to(tl.float32)
    mean = tl.sum(x, 0) / WIDTH
    centered = tl.where(col < WIDTH, x - mean, 0)
    variance = tl.sum(centered * centered, 0) / WIDTH
    frame = row // TOKENS_PER_FRAME
    scale = tl.load(SCALE + frame * SCALE_STRIDE + col, col < WIDTH, other=0)
    shift = tl.load(SHIFT + frame * SHIFT_STRIDE + col, col < WIDTH, other=0)
    out = (centered * tl.rsqrt(variance + 1.0e-6)) * (1 + scale) + shift
    tl.store(OUT + row * WIDTH + col, out, col < WIDTH)


def fused_norm_modulation(x, scale, shift, *, num_warps=8):
    """LayerNorm and framewise affine for the BF16 batch-1 R1 bucket."""
    rows, width = x.shape[1:]
    frames = scale.shape[1]
    out = torch.empty_like(x)
    with torch.cuda.device(x.device):
        _norm_modulate_row[(rows,)](
            x, scale, shift, out, rows // frames, width, scale.stride(1), shift.stride(1),
            triton.next_power_of_2(width), num_warps=num_warps, enable_fp_fusion=False,
        )
    return out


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


@triton.jit
def _euler_kernel(X, V, OUT, N, scale,
                  C: tl.constexpr, F: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
                  SB: tl.constexpr, SC: tl.constexpr, SF: tl.constexpr, SH: tl.constexpr, SW: tl.constexpr,
                  BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    source = (i // (C*F*H*W) * SB + i // (F*H*W) % C * SC + i // (H*W) % F * SF
              + i // W % H * SH + i % W * SW)
    x = tl.load(X + i, i < N, other=0)
    velocity = tl.load(V + source, i < N, other=0).to(tl.float32)
    tl.store(OUT + i, x + velocity * scale, i < N)


def euler_step(x, v, scale):
    out = torch.empty_like(x)
    with torch.cuda.device(x.device):
        _euler_kernel[(triton.cdiv(x.numel(), 512),)](
            x, v, out, x.numel(), scale, *v.shape[1:], *v.stride(), 512,
            enable_fp_fusion=False)
    return out
