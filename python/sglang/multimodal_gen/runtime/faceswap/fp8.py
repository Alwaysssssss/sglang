# SPDX-License-Identifier: Apache-2.0
"""Opt-in E4M3 H3 projections after static LoRA merge on the L40S image."""

from functools import partial
from time import perf_counter
from typing import NamedTuple

import torch
import triton
import triton.language as tl


class _Packed(NamedTuple):
    values: torch.Tensor
    scale: torch.Tensor

    @property
    def shape(self):
        return self.values.shape


@triton.jit
def _cast(x, out, scale, count, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    vals = tl.load(x + offsets, offsets < count, 0.0).to(tl.float32)
    tl.store(out + offsets, (vals / tl.load(scale)).to(tl.float8e4nv), offsets < count)


def _quantize(x, peaks=None):
    # No host sync or materialized FP32 activation. Leave headroom below
    # E4M3FN's largest finite magnitude (448) when rounding to nearest.
    if not x.is_contiguous() or not 0 < x.numel() < 2**31:
        raise ValueError("Expected a contiguous H3 projection within int32 offsets")
    if peaks is None:
        lo, hi = torch.aminmax(x)
        peak = torch.maximum(-lo, hi).float()
    else:
        peak = peaks.amax()
    scale = peak.clamp_min_(1e-10).div_(440.0)
    out = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    _cast[(triton.cdiv(x.numel(), 2048),)](x, out, scale, x.numel(), 2048)
    return _Packed(out, scale)


def _prepare_qkv(prepare, weights, hidden_states, rotary_emb):
    # Native H3 passes the same operand unchanged to the three registered
    # projections. Share one conversion, scoped to this call and stream.
    if not isinstance(hidden_states, _Packed):
        hidden_states = _quantize(hidden_states)
    return prepare(weights, hidden_states, rotary_emb)


def _apply(module, tr, scales, x):
    # Both streaming slots are shared between logical blocks. Resolve the
    # scale by the current layer before enqueueing the GEMM on its stream.
    a, scale = x if isinstance(x, _Packed) else _quantize(x)
    return torch._scaled_mm(
        a,
        module.weight,
        scale_a=scale,
        scale_b=scales[tr.block_idx],
        out_dtype=torch.bfloat16,
        use_fast_accum=True,
    )


def _projections(block):
    attn = block.attn
    return (
        attn.to_q,
        attn.to_k,
        attn.to_v,
        attn.to_out,
        block.ff.in_proj,
        block.ff.out_proj,
    )


@torch.no_grad()
def install(model, scope="all"):
    """Replace the pinned masters and both device slots before first use.

    Keep norms, input/output heads, text, VAE, and timestep tables intact.
    A partial rebind must abort launch. Never serve partially packed weights.
    """
    start = perf_counter()
    tr = model.transformer_infer
    if (
        torch.cuda.get_device_capability() != (8, 9)
        or tr.infer_dtype != torch.bfloat16
        or tr.tp_size != 1
        or tr.use_compile
        or tr.use_fused_qkv
        or tr.resident_blocks is None
        or tr.resident_blocks.active
        or tr.offload_manager.contiguous_transfer is not None
    ):
        raise ValueError("FP8 requires eager L40S H3 with inactive event offload slots")
    blocks = model.transformer_weights.blocks
    slots = model.transformer_weights.offload_block_cuda_buffers
    if len(slots) != 2 or not len(blocks):
        raise ValueError("Expected H3 blocks and two CUDA slots")
    if scope not in ("all", "ffn"):
        raise ValueError("Expected all or ffn as the FP8 scope")
    saved = 0
    groups = zip(*map(_projections, (*blocks, *slots)), strict=True)
    for index, group in enumerate(groups):
        if scope == "ffn" and index < 4:
            continue
        sources, buffers = group[:-2], group[-2:]
        shape = sources[0].pin_weight.shape
        for m in group:
            if (
                m.has_lora_branch
                or m.has_diff
                or getattr(m, "pin_bias", None) is not None
                or getattr(m, "bias_cuda_buffer", None) is not None
                or "apply" in vars(m)
            ):
                raise ValueError("FP8 requires immutable bias-free H3 projections")
        scales = []
        for m in sources:
            w = m.pin_weight
            if (
                w.is_cuda
                or w.dtype != torch.bfloat16
                or w.shape != shape
                or not w.t().is_contiguous()
                or getattr(m, "weight", None) is not None
            ):
                raise ValueError("Expected inactive CPU BF16 projection")
            packed, scale = _quantize(w.t().cuda())
            cpu = torch.empty_like(w, dtype=packed.dtype, pin_memory=True)
            cpu.t().copy_(packed)
            m.pin_weight = cpu
            scales.append(scale)
        saved += cpu.numel()
        for m in buffers:
            w = m.weight_cuda_buffer
            if w.shape != shape or not w.t().is_contiguous() or not w.is_cuda:
                raise ValueError("Incompatible CUDA weight buffer")
            m.weight_cuda_buffer = torch.empty_like(w, dtype=cpu.dtype)
        table = torch.stack(scales)
        if not torch.isfinite(table).all():
            raise ValueError("Nonfinite H3 weights")
        for m in group:
            m.apply = partial(_apply, m, tr, table)
    if scope == "all":
        tr._prepare_qkv = partial(_prepare_qkv, tr._prepare_qkv)
    torch.cuda.synchronize()
    return {
        "seconds": perf_counter() - start,
        "saved_bytes_per_block": saved,
        "layers": len(blocks),
        "scope": scope,
        "format": "e4m3fn",
    }


def fuse_peaks(model, stats):
    """Share the producer's max reduction with the next FP8 projection."""
    tr = model.transformer_infer
    paths = []
    if stats.get("fused_norm"):
        norm = partial(tr._faceswap_fused_norm, quantize=_quantize)
        tr._faceswap_ff_norm = norm
        paths.append("ff_in")
        if stats["fp8_projections"] == "all":
            tr._faceswap_fused_norm = norm
            paths.append("qkv")
    if stats.get("exact_swiglu"):
        tr._ff = partial(tr._ff, quantize=_quantize)
        paths.append("ff_out")
    return paths
