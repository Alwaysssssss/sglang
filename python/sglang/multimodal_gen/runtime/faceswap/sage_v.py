# SPDX-License-Identifier: Apache-2.0
"""Fuse V padding, transpose, lane permutation and E4M3 packing for H3."""

import logging
from functools import partial

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


@triton.jit
def _partial_max(v, partials, n, BLOCK: tl.constexpr, C: tl.constexpr):
    col = tl.program_id(0) * C + tl.arange(0, C)
    row = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(v + row[:, None] * 7168 + col[None, :], row[:, None] < n, 0.0)
    tl.store(partials + tl.program_id(1) * 7168 + col, tl.max(tl.abs(x), 0))


@triton.jit
def _transpose_quant(v, out, peaks, n, padded, B: tl.constexpr, C: tl.constexpr):
    col = tl.program_id(0) * C + tl.arange(0, C)
    t = tl.program_id(1) * B + tl.arange(0, B)
    # The wheel expects each group of 16 in order 0,1,8,9,2,3,10,11,...
    src = (t // 16) * 16 + (t % 2) + (t % 4 // 2) * 8 + (t % 16 // 4) * 2
    x = tl.load(v + src[:, None] * 7168 + col[None, :], src[:, None] < n, 0.0).to(
        tl.float32
    )
    vmax = tl.load(peaks + col)
    # Match the release kernel's reciprocal and direct FP32 -> FP8 rounding.
    # A cast via FP16 changes values near halfway points.
    inv = tl.inline_asm_elementwise(
        "rcp.approx.ftz.f32 $0, $1;",
        constraints="=f,f",
        dtype=tl.float32,
        is_pure=True,
        pack=1,
        args=[vmax],
    )
    packed = tl.inline_asm_elementwise(
        "cvt.rn.satfinite.e4m3x2.f32 $0, $2, $1;",
        constraints="=h,f,f",
        dtype=tl.float8e4nv,
        is_pure=True,
        pack=2,
        args=[x * (inv * 448.0)[None, :]],
    )
    dst = col % 128 * 56 + col // 128
    tl.store(out + dst[:, None] * padded + t[None, :], tl.trans(packed))


def _pack(v):
    n = v.shape[1]
    padded = triton.cdiv(n, 64) * 64
    a = v.new_empty((triton.cdiv(n, 128), 7168))
    _partial_max[(7168 // 64, len(a))](v, a, n, 128, 64)
    peak = a.amax(0).float()
    out = torch.empty((1, 128, 56, padded), device=v.device, dtype=torch.float8_e4m3fn)
    _transpose_quant[(56, padded // 64)](v, out, peak, n, padded, 64, 128)
    return out, (peak / 448.0).reshape(1, 56, 128)


def _attention(
    original, quantize, attend, q, k, v, *, tensor_layout, qk_quant_gran, pv_accum_dtype
):
    if not (
        tensor_layout == "NHD"
        and qk_quant_gran == "per_warp"
        and pv_accum_dtype == "fp32+fp32"
        and q.ndim == 4
        and q.shape[0] == 1
        and q.shape[2:] == (56, 128)
        and 0 < q.shape[1] <= (2**31 - 1) // 7168 - 128
        and q.is_cuda
        and all(
            x.shape == q.shape
            and x.device == q.device
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
            for x in (q, k, v)
        )
    ):
        return original(
            q,
            k,
            v,
            tensor_layout=tensor_layout,
            qk_quant_gran=qk_quant_gran,
            pv_accum_dtype=pv_accum_dtype,
        )
    qi, qs, ki, ks = quantize(
        q, k, k.mean(1, keepdim=True), tensor_layout="NHD", BLKQ=128, WARPQ=32, BLKK=64
    )
    vi, vs = _pack(v)
    out = torch.empty_like(q)
    # SageAttention 2.2 SM89 ABI: NHD, noncausal, per-warp Q/K, no LSE.
    attend(qi, ki, vi, out, qs, ks, vs, 0, 0, 2, 128**-0.5, 0)
    return out


@torch.no_grad()
def install(original):
    """Only bind this worker. Never modify the SageAttention module globally."""
    if torch.cuda.get_device_capability() != (8, 9):
        return original
    try:
        from sageattention.core import _qattn_sm89, per_warp_int8_cuda
        from sageattention.quant import per_channel_fp8

        fn = partial(
            _attention,
            original,
            per_warp_int8_cuda,
            _qattn_sm89.qk_int8_sv_f8_accum_f32_fuse_v_scale_attn_inst_buf,
        )
        gen = torch.Generator(device="cuda").manual_seed(239)
        with torch.cuda.stream(torch.cuda.default_stream()):
            q, k, v = torch.randn(
                (3, 1, 513, 56, 128), device="cuda", dtype=torch.bfloat16, generator=gen
            )
            expected, scale, _ = per_channel_fp8(v, tensor_layout="NHD", smooth_v=False)
            packed, actual = _pack(v)
            if not torch.equal(
                expected.view(torch.uint8), packed.view(torch.uint8)
            ) or not torch.equal(scale, actual):
                raise ValueError("FP8 V packing mismatch")
            opts = {
                "tensor_layout": "NHD",
                "qk_quant_gran": "per_warp",
                "pv_accum_dtype": "fp32+fp32",
            }
            if not torch.equal(original(q, k, v, **opts), fn(q, k, v, **opts)):
                raise ValueError("FP8 attention mismatch")
        return fn
    except Exception as exc:  # noqa: BLE001 - leave the release path intact
        logger.warning("Keeping native SageAttention V packing: %s", exc)
        return original
