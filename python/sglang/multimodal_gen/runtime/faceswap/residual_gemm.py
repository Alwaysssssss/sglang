# SPDX-License-Identifier: Apache-2.0
"""SM89 BF16 output projection with H3 residual gating."""

import logging
from contextlib import contextmanager
from functools import partial
from types import SimpleNamespace

import torch
import triton
import triton.language as tl

from .swiglu_epilogue import LONG_ROWS, _plain_projection

logger = logging.getLogger(__name__)

D = 5376
ATTN_K = 7168
FFN_K = 14336


@triton.jit
def _project(
    x,
    w,
    residual,
    gates,
    rows,
    out,
    length,
    K: tl.constexpr,
    N: tl.constexpr,
    STRIDE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP: tl.constexpr,
):
    pid = tl.program_id(0)
    tiles = N // BN
    first = pid // (GROUP * tiles) * GROUP
    size = tl.minimum(tl.cdiv(length, BM) - first, GROUP)
    local = pid % (GROUP * tiles)
    m = first + local % size
    n = local // size
    i = m * BM + tl.arange(0, BM)
    r = tl.where(i < length, i, 0)
    j = n * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    a = x + r[:, None] * K + k[None, :]
    b = w + j[:, None] * K + k[None, :]
    acc = tl.full((BM, BN), 0, tl.float32)
    for _ in range(K // BK):
        acc = tl.dot(tl.load(a), tl.trans(tl.load(b)), acc)
        a += BK
        b += BK
    # Preserve the BF16 projection, gate product and residual sum boundaries.
    idx = tl.load(rows + r).to(tl.int32)
    gate = tl.load(gates + idx[:, None] * STRIDE + j[None, :])
    skip = tl.load(residual + r[:, None] * N + j[None, :])
    y = skip + acc.to(tl.bfloat16) * gate
    tl.store(out + i[:, None] * N + j[None, :], y.to(tl.bfloat16), i[:, None] < length)


def project(x, weight, residual, gate, rows, config):
    bm, bn, bk, warps, stages, group = config
    out = torch.empty_like(residual)
    _project[(triton.cdiv(len(x), bm) * (D // bn),)](
        x,
        weight,
        residual,
        gate,
        rows,
        out,
        len(x),
        x.shape[1],
        D,
        gate.stride(0),
        bm,
        bn,
        bk,
        group,
        num_warps=warps,
        num_stages=stages,
        enable_fp_fusion=False,
    )
    return out


def config_for(k):
    if k == ATTN_K:
        return 128, 128, 32, 4, 3, 24
    if k == FFN_K:
        return 128, 128, 32, 4, 4, 8
    raise ValueError("Unknown H3 projection")


def _check(weight, gate, rows, length):
    # One nonzero element per row makes the GEMM exact. Use synthetic gates
    # with the real stride and preserve the user's RNG state.
    n = 272 if length % 16 == 0 else 257
    k = weight.shape[0]
    x = weight.new_zeros((n, k))
    x.diagonal().fill_(1)
    ids = torch.arange(n, dtype=rows.dtype, device=x.device) % 3
    generator = torch.Generator(device=x.device).manual_seed(301)
    options = {"device": x.device, "dtype": x.dtype, "generator": generator}
    residual = torch.randn((n, D), **options)
    table = torch.randn((3, gate.stride(0)), **options)[:, :D]
    expected = residual + (x @ weight) * table[ids]
    result = project(x, weight.T, residual, table, ids, config_for(k))
    if not torch.equal(expected.view(torch.int16), result.view(torch.int16)):
        raise ValueError("H3 residual projection self-check failed")


class _Weights:
    """Delegate all reads except the final projection. Never mutate DMA slots."""

    def __init__(self, base, name, apply):
        self._base = base
        setattr(self, name, SimpleNamespace(apply=apply))

    def __getattr__(self, name):
        return getattr(self._base, name)


class _Dispatch:
    def __init__(self, stats, ffn, tiled):
        self.stats = stats
        self.ffn = ffn
        self.tiled = tiled
        self.checked = set()

    def run(self, kind, fn, weights, residual, gate, rows, *args):
        from .invariants import _RequestState

        attn = kind == "attn"
        k, name = (ATTN_K, "to_out") if attn else (FFN_K, "out_proj")
        layer = getattr(weights, name, None)
        if (
            self.stats.get("fallback")
            or (attn and getattr(fn, "__func__", None) is not _RequestState.attention)
            or (
                not attn
                and (not self.ffn or (self.tiled and len(residual) >= LONG_ROWS))
            )
            or torch.is_grad_enabled()
            or torch.is_autocast_enabled()
            or residual.ndim != 2
            or residual.shape[1] != D
            or not residual.is_cuda
            or not residual.is_contiguous()
            or residual.dtype != torch.bfloat16
            or gate.ndim != 2
            or gate.shape[1] != D
            or gate.stride(1) != 1
            or gate.stride(0) not in (D, 6 * D)
            or gate.dtype != residual.dtype
            or gate.device != residual.device
            or len(gate) * gate.stride(0) >= 2**31
            or rows.shape != (len(residual),)
            or rows.dtype not in (torch.int32, torch.int64)
            or rows.device != residual.device
            or not rows.is_contiguous()
            or not _plain_projection(layer, residual, (k, D))
        ):
            self.stats["fallbacks"] += 1
            return fn(weights, *args), False

        fused = False

        def apply(x):
            nonlocal fused
            if (
                x.ndim != 2
                or x.shape[1] != k
                or x.dtype != residual.dtype
                or x.device != residual.device
                or not x.is_contiguous()
                or not 0 < x.numel() < 2**31
                or len(x) > len(residual)
                or (not attn and len(x) != len(residual))
            ):
                return layer.apply(x)
            key = (k, gate.stride(0), rows.dtype, len(x) % 16 == 0)
            if key not in self.checked:
                try:
                    _check(layer.weight, gate, rows, len(x))
                except Exception as exc:  # noqa: BLE001 - retain the verified projection
                    self.stats["fallback"] = "self_check"
                    logger.warning("Keeping original H3 residual projection: %s", exc)
                    return layer.apply(x)
                self.checked.add(key)
                self.stats["checks"] += 1

            # The last attention may project just the target suffix.
            output = project(
                x,
                layer.weight.T,
                residual[-len(x) :],
                gate,
                rows[-len(x) :],
                config_for(k),
            )
            fused = True
            self.stats["calls"] += 1
            self.stats[kind + "_calls"] += 1
            return output

        result = fn(_Weights(weights, name, apply), *args)
        if not fused:
            self.stats["fallbacks"] += 1
        return result, fused


@contextmanager
def residual_gemm_scope(runner):
    """Experimental gated output GEMMs for a single cached H3 request."""
    from .modulation import _infer_block
    from .swiglu import _ff
    from .swiglu_epilogue import _run

    opts = runner.execution
    if not opts.get("fused_residual_gemm", False):
        yield
        return
    tr = runner.model.transformer_infer
    stats = runner.denoise_stats["fused_residual_gemm"] = {
        "calls": 0,
        "attn_calls": 0,
        "ffn_calls": 0,
        "fallbacks": 0,
        "checks": 0,
    }
    if (
        getattr(getattr(tr, "infer_block", None), "__func__", None) is not _infer_block
        or tr.tp_size != 1
        or tr.infer_dtype != torch.bfloat16
        or tr.hidden_size != D
        or tr.use_compile
        or opts.get("fp8_projections")
        or "_faceswap_residual_gemm" in vars(tr)
    ):
        stats["fallback"] = "unsupported_model"
        yield
        return
    if torch.cuda.get_device_capability() != (8, 9):
        stats["fallback"] = "architecture"
        yield
        return
    ffn = (
        isinstance(tr._ff, partial)
        and tr._ff.func in (_ff, _run)
        and not tr._ff.keywords
    )
    tr._faceswap_residual_gemm = _Dispatch(
        stats, ffn, opts.get("ffn_epilogue_tile_rows", 0)
    )
    try:
        yield
    finally:
        del tr._faceswap_residual_gemm
        if not stats["calls"]:
            stats.setdefault("fallback", "unsupported_projection")
