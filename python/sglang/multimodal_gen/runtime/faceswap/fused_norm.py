# SPDX-License-Identifier: Apache-2.0
"""Single-pass BF16 residual, RMSNorm and AdaLN for H3 on L40S."""

import torch
import triton
import triton.language as tl

from .qk_norm import _bf


@triton.jit
def _input(x, residual, gates, offset, index, keep):
    a = tl.load(x + offset, keep, 0.0 if keep is not None else None).to(tl.float32)
    if residual is not None:
        gate = tl.load(gates + index, keep, 0.0 if keep is not None else None).to(
            tl.float32
        )
        r = tl.load(residual + offset, keep, 0.0 if keep is not None else None).to(
            tl.float32
        )
        a = _bf(r + _bf(a * gate))
    return a


@triton.jit
def _aten_mean(x, residual, gates, base, table):
    # ATen Reduce.cuh: one warp per contiguous row, 4 values per thread.
    # The 42 vector loads accumulate independently before the lane reduction.
    col = tl.arange(0, 128)
    sums = tl.full((128,), 0.0, tl.float32)
    for j in range(42):
        off = j * 128 + col
        a = _input(x, residual, gates, base + off, table + off, None)
        sums += _bf(a * a)
    evens, odds = tl.split(tl.reshape(sums, (64, 2)))
    v0, v2 = tl.split(tl.reshape(evens, (32, 2)))
    v1, v3 = tl.split(tl.reshape(odds, (32, 2)))
    acc = ((v0 + v1) + v2) + v3
    for k in tl.static_range(5):
        left, right = tl.split(tl.reshape(acc, (16 >> k, 2)))
        acc = left + right
    return tl.sum(acc, 0) * (1.0 / 5376)


@triton.jit
def _norm(
    out,
    updated,
    peaks,
    x,
    weights,
    shifts,
    rows,
    residual,
    gates,
    N: tl.constexpr,
    STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
    RELAXED: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    keep = col < N
    offset = row * N + col
    index = tl.load(rows + row) * STRIDE + col
    a = _input(x, residual, gates, offset, index, keep)
    if residual is not None:
        tl.store(updated + offset, a.to(tl.bfloat16), keep)
    mean = tl.sum(_bf(a * a), axis=0) * (1.0 / N)
    # Only redo the reduction where FP32 summation order could affect the
    # BF16 rounding. A 256-ULP window is conservative for 42 positive terms
    # per accumulator, 3 additions, 5 shuffles and a tree of BF16 squares.
    if not RELAXED:
        low = mean.to(tl.int32, bitcast=True) & 65535
        if tl.abs(low - 32768) <= 256:
            mean = _aten_mean(x, residual, gates, row * N, tl.load(rows + row) * STRIDE)
    mean = _bf(mean)
    inv = _bf(tl.rsqrt(_bf(mean + 1.0013580322265625e-5)))
    weight = tl.load(weights + col, keep, 0.0).to(tl.float32)
    shift = tl.load(shifts + index, keep, 0.0).to(tl.float32)
    scale = tl.load(shifts + index + N, keep, 0.0).to(tl.float32)
    z = _bf(_bf(a * inv) * weight)
    result = _bf(z * _bf(1.0 + scale)) + shift
    rounded = result.to(tl.bfloat16)
    tl.store(out + offset, rounded, keep)
    if peaks is not None:
        tl.store(peaks + row, tl.max(tl.abs(rounded.to(tl.float32)), 0))


def fused_norm(
    x,
    weight,
    shifts,
    rows,
    residual=None,
    gates=None,
    *,
    warps=8,
    quantize=None,
    relaxed=False,
):
    n, width = x.shape
    if width != 5376:
        raise ValueError("H3 reduction order requires a 5376-wide row")
    out = torch.empty_like(x)
    updated = None if residual is None else torch.empty_like(x)
    peaks = x.new_empty((n,), dtype=torch.float32) if quantize else None
    _norm[(n,)](
        out,
        updated,
        peaks,
        x,
        weight,
        shifts,
        rows,
        residual,
        gates,
        width,
        shifts.stride(0),
        triton.next_power_of_2(width),
        RELAXED=relaxed,
        num_warps=warps,
        enable_fp_fusion=relaxed,
    )
    return updated, quantize(out, peaks) if quantize else out


def try_norm(
    x, norm, shifts, rows, residual=None, gates=None, *, quantize=None, relaxed=False
):
    """Use only the validated packed H3 layout and ATen reduction shape."""
    if x.ndim != 2 or not x.is_cuda or x.dtype != torch.bfloat16:
        return None
    n, width = x.shape
    weight = norm._get_actual_weight()
    if (
        width != 5376
        or n < 16
        or x.numel() >= 2**31
        or not x.is_contiguous()
        or weight is None
        or weight.shape != (width,)
        or not weight.is_contiguous()
        or rows.shape != (n,)
        or not rows.is_contiguous()
        or rows.dtype not in (torch.int32, torch.int64)
        or rows.device != x.device
        or shifts.ndim != 2
        or shifts.shape[1] != 2 * width
        or shifts.stride(1) != 1
        or weight.dtype != x.dtype
        or weight.device != x.device
        or shifts.dtype != x.dtype
        or shifts.device != x.device
    ):
        return None
    if residual is not None and (
        gates is None
        or gates.shape != (shifts.shape[0], width)
        or gates.stride() != shifts.stride()
        or gates.device != x.device
        or gates.dtype != x.dtype
        or residual.shape != x.shape
        or residual.dtype != x.dtype
        or residual.device != x.device
        or not residual.is_contiguous()
    ):
        return None
    return fused_norm(
        x, weight, shifts, rows, residual, gates, quantize=quantize, relaxed=relaxed
    )


@torch.no_grad()
def _check(*, relaxed=False):
    from types import SimpleNamespace

    from .modulation import modulate

    gen = torch.Generator(device="cuda").manual_seed(417)

    def rand(n, width=5376):
        return torch.randn(n, width, device="cuda", dtype=torch.bfloat16, generator=gen)

    w = rand(1)[0]
    norm = SimpleNamespace(_get_actual_weight=lambda: w)
    shifts, gates, other, _ = rand(9, 5376 * 6).split((10752, 5376, 10752, 5376), 1)
    x, r = rand(1025), rand(1025)
    x[:512] *= 0.003
    rows = torch.arange(len(x), device="cuda") % 9
    for shift, res, gate in ((shifts, None, None), (other, r, gates)):
        y = x if res is None else modulate(x, gate, rows, res)
        expected = modulate(y, shift, rows, norm=norm)
        updated, actual = try_norm(x, norm, shift, rows, res, gate, relaxed=relaxed)
        matches = torch.equal(expected.view(torch.int16), actual.view(torch.int16))
        if relaxed:
            matches = bool(
                (actual.float() - expected.float()).norm()
                <= 0.001 * expected.float().norm()
            )
        if not matches or (
            res is not None
            and not torch.equal(y.view(torch.int16), updated.view(torch.int16))
        ):
            raise ValueError("Fused RMSNorm differs from H3")
