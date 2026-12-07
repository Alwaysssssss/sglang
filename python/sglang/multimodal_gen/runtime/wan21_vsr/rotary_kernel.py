"""Pairwise real RoPE for contiguous BF16 Wan2.1 self-attention Q and K."""

import torch
import triton
import triton.language as tl


@triton.jit
def _rotate(x, cos, sin, BF16_FREQ: tl.constexpr):
    even, odd = tl.split(x.to(tl.float32))
    ec = even * cos
    os = odd * sin
    es = even * sin
    oc = odd * cos
    # Eager PyTorch rounds each product before the add/subtract for BF16 angles.
    if BF16_FREQ:
        ec = ec.to(tl.bfloat16).to(tl.float32)
        os = os.to(tl.bfloat16).to(tl.float32)
        es = es.to(tl.bfloat16).to(tl.float32)
        oc = oc.to(tl.bfloat16).to(tl.float32)
    return tl.join((ec - os).to(tl.bfloat16), (es + oc).to(tl.bfloat16))


@triton.jit
def _rotary_qk_kernel(
    Q,
    K,
    COS,
    SIN,
    OUT_Q,
    OUT_K,
    SEQ,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    TILE_HEADS: tl.constexpr,
    BF16_FREQ: tl.constexpr,
):
    # Neighboring programs access adjacent heads of the same token.
    groups: tl.constexpr = triton.cdiv(HEADS, TILE_HEADS)
    token = tl.program_id(0) // groups
    head_start = tl.program_id(0) % groups * TILE_HEADS
    row = tl.program_id(1).to(tl.int64) * SEQ + token
    offsets = tl.arange(0, TILE_HEADS * DIM)
    base = (row * HEADS + head_start) * DIM
    mask = head_start + offsets // DIM < HEADS
    q = tl.load(Q + base + offsets, mask, other=0)
    k = tl.load(K + base + offsets, mask, other=0)

    freq_base = token.to(tl.int64) * DIM
    pairs = tl.arange(0, TILE_HEADS * DIM // 2)
    dim = (pairs % (DIM // 2)) * 2
    cos = tl.load(COS + freq_base + dim).to(tl.float32)
    sin = tl.load(SIN + freq_base + dim + 1).to(tl.float32)
    shape: tl.constexpr = (TILE_HEADS * DIM // 2, 2)
    q_out = _rotate(q.reshape(shape), cos, sin, BF16_FREQ)
    k_out = _rotate(k.reshape(shape), cos, sin, BF16_FREQ)
    tl.store(OUT_Q + base + offsets, q_out.reshape((TILE_HEADS * DIM,)), mask)
    tl.store(OUT_K + base + offsets, k_out.reshape((TILE_HEADS * DIM,)), mask)


def apply_rotary_qk(query, key, cos, sin):
    batch, seq, heads, dim = query.shape
    tile_heads = 8
    q_out, k_out = torch.empty_like(query), torch.empty_like(key)
    grid = (seq * triton.cdiv(heads, tile_heads), batch)
    with torch.cuda.device(query.device):
        _rotary_qk_kernel[grid](
            query,
            key,
            cos,
            sin,
            q_out,
            k_out,
            seq,
            heads,
            dim,
            tile_heads,
            cos.dtype == torch.bfloat16,
            enable_fp_fusion=False,
        )
    return q_out, k_out


@triton.jit
def _pack_rope_kernel(
    Q,
    K,
    COS,
    SIN,
    SRC,
    INV,
    OQ,
    OK,
    FK,
    SP: tl.constexpr, SK: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    TH: tl.constexpr,
    BF16: tl.constexpr,
):
    pos = tl.program_id(0)
    token = tl.load(SRC + pos)
    h = tl.program_id(1) * TH
    elem = tl.arange(0, TH * D)
    head = h + elem // D
    src = (token * H + h) * D + elem
    packed = (head * SP + pos) * D + elem % D
    mask = head < H
    q = tl.load(Q + src, mask, 0)
    k = tl.load(K + src, mask, 0)
    pair = tl.arange(0, TH * D // 2)
    idx = token * D + (pair % (D // 2)) * 2
    c = tl.load(COS + idx).to(tl.float32)
    s = tl.load(SIN + idx + 1).to(tl.float32)
    qo = _rotate(q.reshape((TH * D // 2, 2)), c, s, BF16).reshape((TH * D,))
    ko = _rotate(k.reshape((TH * D // 2, 2)), c, s, BF16).reshape((TH * D,))
    tl.store(OQ + packed, qo, mask)
    tl.store(OK + (head * SK + pos) * D + elem % D, ko, mask)
    tl.store(FK + src, ko, mask & (tl.load(INV + token) == pos))


def pack_rope(q, k, rope, src, inverse, sp, suffix=0):
    _, seq, heads, dim = q.shape
    shape = (1, heads, sp, dim)
    qo = q.new_empty(shape)
    ko = k.new_empty((1, heads, sp + suffix, dim))
    frame_k = torch.empty_like(k)
    _pack_rope_kernel[(sp, triton.cdiv(heads, 8))](
        q,
        k,
        *rope,
        src,
        inverse,
        qo,
        ko,
        frame_k,
        sp,
        sp + suffix,
        heads,
        dim,
        8,
        rope[0].dtype == torch.bfloat16,
        enable_fp_fusion=False,
    )
    return qo, ko, frame_k
