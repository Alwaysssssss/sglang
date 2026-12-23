# SPDX-License-Identifier: Apache-2.0
"""Use H3's QKV post-projection backend slot without changing any GEMMs."""

import logging

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from .qk_norm import _bf
from .rotary import TorchRealRope, _negate

logger = logging.getLogger(__name__)


@triton.jit
def _scaled(x, w, idx, col, scale):
    a = tl.load(x + idx).to(tl.float32)
    b = tl.load(w + col).to(tl.float32)
    return _bf(_bf(a * scale) * b[None, :])


@triton.jit
def _partial(x, idx, R: tl.constexpr):
    # Half a warp. Keep the same left-to-right accumulation and lane order
    # as the standalone normalization. Lane 0 and lane 16 combine last.
    a = tl.load(x + idx).to(tl.float32)
    b = tl.load(x + idx + 32).to(tl.float32)
    c = tl.load(x + idx + 64).to(tl.float32)
    d = tl.load(x + idx + 96).to(tl.float32)
    acc = ((_bf(a * a) + _bf(b * b)) + _bf(c * c)) + _bf(d * d)
    for j in tl.static_range(4):
        l, r = tl.split(tl.reshape(acc, (R, 8 >> j, 2)))
        acc = l + r
    return acc


@triton.jit
def _fused(
    out,
    x,
    w,
    cos,
    sin,
    NROWS,
    HEADS: tl.constexpr,
    R: tl.constexpr,
    HEAD_MAJOR: tl.constexpr,
    INPLACE: tl.constexpr,
    RELAXED: tl.constexpr,
    PACK_HEADS: tl.constexpr = 0,
    PEER_HEADS: tl.constexpr = 0,
    V=None,
):
    pid = tl.program_id(0)
    token = pid // (HEADS // R)
    rows = pid * R + tl.arange(0, R)
    col = tl.arange(0, 16)
    idx = rows[:, None] * 128 + col[None, :]
    if RELAXED:
        all_cols = tl.arange(0, 128)
        values = tl.load(x + rows[:, None] * 128 + all_cols[None, :]).to(tl.float32)
        total = tl.sum(_bf(values * values), axis=1)[:, None]
    else:
        total = _partial(x, idx, R) + _partial(x, idx + 16, R)
    mean = _bf(total * 0.0078125)
    scale = _bf(tl.rsqrt(_bf(mean + 1.0013580322265625e-5)))
    if INPLACE:
        tl.debug_barrier()
    dst = idx
    if HEAD_MAJOR:
        dst = ((rows % HEADS) * NROWS + token)[:, None] * 128 + col[None, :]
    if PACK_HEADS:
        # Each peer owns a contiguous range of heads. A short group at
        # the end of that range has its own Q/K/V strides, with no padding.
        h = rows % HEADS
        if PEER_HEADS % PACK_HEADS:
            local = h % PEER_HEADS
            lane = local % PACK_HEADS
            width = tl.minimum(PACK_HEADS, PEER_HEADS - local + lane)
            base = ((h - lane) * NROWS + token * width) * 3 + lane
        else:
            width = PACK_HEADS
            base = (h // width * NROWS + token) * (3 * width) + h % width
        if V is not None:
            base += width
            c = tl.arange(0, 128)
            values = tl.load(V + rows[:, None] * 128 + c[None, :])
            tl.store(out + (base + width)[:, None] * 128 + c[None, :], values)
        dst = base[:, None] * 128 + col[None, :]
    # Pair the two 48-channel halves of the rotary prefix in-register.
    for i in tl.static_range(0, 48, 16):
        a = _scaled(x, w, idx + i, col + i, scale)
        b = _scaled(x, w, idx + i + 48, col + i + 48, scale)
        f = token * 96 + col + i
        u = a * tl.load(cos + f)[None, :] + _negate(b) * tl.load(sin + f)[None, :]
        v = b * tl.load(cos + f + 48)[None, :] + a * tl.load(sin + f + 48)[None, :]
        tl.store(out + dst + i, u.to(tl.bfloat16))
        tl.store(out + dst + i + 48, v.to(tl.bfloat16))
    for i in tl.static_range(96, 128, 16):
        z = _scaled(x, w, idx + i, col + i, scale)
        tl.store(out + dst + i, z.to(tl.bfloat16))


def pack_qkv(x, block, freqs, sp, width):
    """Project full heads into local P2P buffers, preserving BF16 rounding."""
    rows = len(x)
    if (
        (sp, width) not in ((4, 1), (4, 2), (8, 1), (8, 2), (8, 3))
        or not 0 < rows * 3 * 7168 < 2**31
        or any(w.shape != (x.shape[1], 7168) for w in (block.q, block.k, block.v))
    ):
        raise ValueError(
            "Expected full H3 heads and supported SP4 or SP8 packing groups"
        )
    # Each view spans one transfer, including a possibly smaller final
    # group. Only the leading peer dimension has a non-dense stride.
    peer_heads = 56 // sp
    packed = x.new_empty((sp, peer_heads, rows, 3, 128))
    q = x @ block.q
    _fused[(rows * 14,)](
        packed,
        q,
        block.nq,
        *freqs,
        rows,
        HEADS=56,
        R=4,
        HEAD_MAJOR=False,
        INPLACE=False,
        RELAXED=False,
        PACK_HEADS=width,
        PEER_HEADS=peer_heads,
        num_warps=2,
        enable_fp_fusion=False,
    )
    del q
    k, v = x @ block.k, x @ block.v
    _fused[(rows * 14,)](
        packed,
        k,
        block.nk,
        *freqs,
        rows,
        HEADS=56,
        R=4,
        HEAD_MAJOR=False,
        INPLACE=False,
        RELAXED=False,
        PACK_HEADS=width,
        PEER_HEADS=peer_heads,
        V=v,
        num_warps=2,
        enable_fp_fusion=False,
    )
    return tuple(
        part.view(sp, rows, 3, part.size(1), 128) for part in packed.split(width, dim=1)
    )


def _run(x, w, freqs, *, inplace=False, head_major=False, relaxed=False):
    if head_major:
        out = torch.empty_like(
            x.transpose(0, 1), memory_format=torch.contiguous_format
        ).transpose(0, 1)
        inplace = False
    else:
        out = x if inplace else torch.empty_like(x)
    heads = x.shape[1]
    group = 4 if heads % 4 == 0 else (2 if heads % 2 == 0 else 1)
    _fused[(x.shape[0] * (heads // group),)](
        out,
        x,
        w,
        *freqs,
        len(x),
        HEADS=heads,
        R=group,
        HEAD_MAJOR=head_major,
        INPLACE=inplace,
        RELAXED=relaxed,
        num_warps=2,
        enable_fp_fusion=relaxed,
    )
    return out


class QKRotary:
    def __init__(self, *, inplace=False, relaxed=False, head_major=False):
        self.inplace = inplace
        self.relaxed = relaxed
        self.head_major = head_major

    def run(self, x, weight, freqs, *, key=False, owned=False):
        return _run(
            x,
            weight,
            freqs,
            inplace=self.inplace and owned,
            head_major=key and self.head_major,
            relaxed=self.relaxed,
        )

    def apply(self, q, k, v, norm_q, norm_k, rope, rotary_emb):
        return self._apply(
            q,
            k,
            v,
            norm_q,
            norm_k,
            rope,
            rotary_emb,
            owned=self.inplace and _owned(q, k, v),
        )

    def _apply(self, q, k, v, norm_q, norm_k, rope, rotary_emb, *, owned):
        # None selects the image's separate normalization and RoPE functions.
        if not (
            q.ndim == 2
            and q.shape[1] == 56 * 128
            and 0 < q.numel() < 2**31
            and q.is_cuda
            and not torch.is_autocast_enabled()
            and isinstance(rotary_emb, tuple)
            and len(rotary_emb) == 2
            and all(
                t.shape == (q.shape[0], 96)
                and t.device == q.device
                and t.dtype == torch.float32
                and t.is_contiguous()
                for t in rotary_emb
            )
            and all(
                t.device == q.device
                and t.dtype == torch.bfloat16
                and t.shape == q.shape
                and t.is_contiguous()
                and not t.requires_grad
                for t in (q, k, v)
            )
            and norm_q.eps == norm_k.eps == 1e-5
            and type(rope) is TorchRealRope
            and rope.layout == "split_half"
            and rope.compute_dtype == torch.float32
        ):
            return None
        wq, wk = norm_q._get_actual_weight(), norm_k._get_actual_weight()
        if not all(
            t is not None
            and t.device == q.device
            and t.shape == (128,)
            and t.dtype == q.dtype
            and t.is_contiguous()
            and not t.requires_grad
            for t in (wq, wk)
        ):
            return None
        return (
            self.run(q.view(-1, 56, 128), wq, rotary_emb, owned=owned),
            self.run(k.view(-1, 56, 128), wk, rotary_emb, key=True, owned=owned),
            v.view(-1, 56, 128),
        )


def _owned(*tensors):
    return all(
        t._base is None
        and not t.requires_grad
        and t.storage_offset() == 0
        and t.untyped_storage().nbytes() == t.nbytes
        for t in tensors
    ) and len({t.data_ptr() for t in tensors}) == len(tensors)


@torch.no_grad()
def _check(*, inplace=False, relaxed=False, head_major=False):
    generator = torch.Generator(device="cuda").manual_seed(418)
    opts = {"device": "cuda", "generator": generator}
    x = torch.randn(257, 56, 128, dtype=torch.bfloat16, **opts)
    w = torch.randn(128, dtype=torch.bfloat16, **opts)
    x[0].zero_()
    x[1].fill_(-0.0)
    edge = torch.tensor([1.0, 2**-4, 2**-12, 2**-12], device="cuda", dtype=x.dtype)
    x[0, 0, :4], x[0, 1, ::32] = edge, edge
    angles = torch.randn(257, 96, **opts) * 3000
    freqs = angles.cos(), angles.sin()
    rope = TorchRealRope(layout="split_half", compute_dtype=torch.float32)
    ref = rope.apply_single(F.rms_norm(x, (128,), w, 1e-5), freqs, rotary_dim=96)
    for layout in (False, True) if head_major else (False,):
        actual = _run(
            x.clone(), w, freqs, inplace=inplace, head_major=layout, relaxed=relaxed
        )
        if relaxed:
            matches = bool(
                (actual.float() - ref.float()).norm() <= 0.003 * ref.float().norm()
            )
        else:
            matches = torch.equal(ref.view(torch.int16), actual.view(torch.int16))
        if not matches:
            raise ValueError("Q/K RMSNorm and RoPE differ from native H3")


def install_qk_rope(model, *, inplace=False, relaxed=False, head_major=False):
    # Both standalone installers have already verified all blocks and slots.
    tr = model.transformer_infer
    if tr.use_fused_qkv_norm_rope or tr.num_heads != 56 or tr.head_dim != 128:
        return False
    try:
        if inplace:
            from lightx2v.common.ops.mm.mm_weight import MMWeight

            weights = model.transformer_weights
            slots = getattr(weights, "offload_block_cuda_buffers", None) or ()
            inplace = (
                not getattr(tr, "use_fused_qkv", False)
                and "_prepare_qkv" not in vars(tr)
                and all(
                    type(layer) is MMWeight and "apply" not in vars(layer)
                    for b in (*weights.blocks, *slots)
                    for layer in (b.attn.to_q, b.attn.to_k, b.attn.to_v)
                )
            )
        _check(inplace=inplace, relaxed=relaxed, head_major=head_major)
    except Exception as exc:  # noqa: BLE001 - preserve both verified standalone operations
        logger.warning("Keeping separate H3 Q/K norm and RoPE: %s", exc)
        return False
    tr.qkv_norm_rope = QKRotary(inplace=inplace, relaxed=relaxed, head_major=head_major)
    tr.use_fused_qkv_norm_rope = True
    return True
