"""Single-bucket STA experiment. Compute directly from frame-major Q/K/V."""

import torch
import triton
import triton.language as tl

from sglang.multimodal_gen.runtime.wan21_vsr.sparse_attn import pool_tokens


@triton.jit
def _merge(q, k, v, valid, acc, m, denom, D: tl.constexpr):
    score = tl.dot(q, tl.trans(k)) * (1.4426950408889634 * D ** (-0.5))
    score = tl.where(valid[None, :], score, -float("inf"))
    new_m = tl.maximum(m, tl.max(score, 1))
    alpha = tl.exp2(m - new_m)
    prob = tl.exp2(score - new_m[:, None])
    acc = acc * alpha[:, None] + tl.dot(prob.to(tl.bfloat16), v)
    denom = denom * alpha + tl.sum(prob, 1)
    return acc, new_m, denom


@triton.jit
def _kernel(
    Q,
    K,
    V,
    PK,
    PV,
    Y,
    H: tl.constexpr,
    D: tl.constexpr,
    F: tl.constexpr,
    HG: tl.constexpr,
    WG: tl.constexpr,
    NR: tl.constexpr,
    NC: tl.constexpr,
    NP: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    tile = tl.program_id(0) // (128 // BM)
    frame = tile // (NR * NC)
    r = (tile // NC) % NR
    c = tile % NC
    h = tl.program_id(1)
    qi = (tl.program_id(0) % (128 // BM)) * BM + tl.arange(0, BM)
    row = r * 8 + qi // 16
    col = c * 16 + qi % 16
    qs = (frame * HG + row) * WG + col
    d = tl.arange(0, D)
    base = (qs[:, None] * H + h) * D + d[None, :]
    q = tl.load(Q + base, row[:, None] < HG, 0)
    m = tl.full((BM,), -float("inf"), tl.float32)
    denom = tl.full((BM,), 0, tl.float32)
    acc = tl.full((BM, D), 0, tl.float32)
    start_r = tl.minimum(tl.maximum(r - 1, 0), NR - 3)
    start_c = tl.minimum(tl.maximum(c - 1, 0), NC - 3)
    for i in range(F * 9 * (128 // BN)):
        tile_k = i // (128 // BN)
        within = (i % (128 // BN)) * BN + tl.arange(0, BN)
        krow = (start_r + (tile_k % 9) // 3) * 8 + within // 16
        kcol = (start_c + tile_k % 3) * 16 + within % 16
        seq = ((tile_k // 9) * HG + krow) * WG + kcol
        off = (seq[:, None] * H + h) * D + d[None, :]
        valid = krow < HG
        k = tl.load(K + off, valid[:, None], 0)
        v = tl.load(V + off, valid[:, None], 0)
        acc, m, denom = _merge(q, k, v, valid, acc, m, denom, D)
    for i in range(tl.cdiv(NP, BN)):
        n = i * BN + tl.arange(0, BN)
        off = (n[:, None] * H + h) * D + d[None, :]
        k = tl.load(PK + off, n[:, None] < NP, 0)
        v = tl.load(PV + off, n[:, None] < NP, 0)
        acc, m, denom = _merge(q, k, v, n < NP, acc, m, denom, D)
    tl.store(Y + base, acc / denom[:, None], row[:, None] < HG)


def frame_major_sta(q, k, v, bm):
    grid = (9, 90, 160)
    if q.shape != (1, 129600, 40, 128):
        raise ValueError("expected the frozen R1 bucket")
    q, k, v = [x.contiguous() for x in (q, k, v)]
    pk, pv = [pool_tokens(x, grid, 10).contiguous() for x in (k, v)]
    out = torch.empty_like(q)
    _kernel[(9 * 12 * 10 * (128 // bm), 40)](
        q, k, v, pk, pv, out, 40, 128, *grid, 12, 10, pk.shape[1], BM=bm, BN=32, num_stages=2, num_warps=4
    )
    return out
