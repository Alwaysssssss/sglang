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
def _fused(out, x, w, cos, sin, HEADS: tl.constexpr, R: tl.constexpr):
    pid = tl.program_id(0)
    token = pid // (HEADS // R)
    rows = pid * R + tl.arange(0, R)
    col = tl.arange(0, 16)
    idx = rows[:, None] * 128 + col[None, :]
    total = _partial(x, idx, R) + _partial(x, idx + 16, R)
    mean = _bf(total * 0.0078125)
    scale = _bf(tl.rsqrt(_bf(mean + 1.0013580322265625e-5)))
    # Pair the two 48-channel halves of the rotary prefix in-register.
    for i in tl.static_range(0, 48, 16):
        a = _scaled(x, w, idx + i, col + i, scale)
        b = _scaled(x, w, idx + i + 48, col + i + 48, scale)
        f = token * 96 + col + i
        u = a * tl.load(cos + f)[None, :] + _negate(b) * tl.load(sin + f)[None, :]
        v = b * tl.load(cos + f + 48)[None, :] + a * tl.load(sin + f + 48)[None, :]
        tl.store(out + idx + i, u.to(tl.bfloat16))
        tl.store(out + idx + i + 48, v.to(tl.bfloat16))
    for i in tl.static_range(96, 128, 16):
        z = _scaled(x, w, idx + i, col + i, scale)
        tl.store(out + idx + i, z.to(tl.bfloat16))


def _run(x, w, freqs):
    out = torch.empty_like(x)
    heads = x.shape[1]
    group = 4 if heads % 4 == 0 else (2 if heads % 2 == 0 else 1)
    _fused[(x.shape[0] * (heads // group),)](
        out, x, w, *freqs, HEADS=heads, R=group, num_warps=2, enable_fp_fusion=False
    )
    return out


class QKRotary:
    def apply(self, q, k, v, norm_q, norm_k, rope, rotary_emb):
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
            _run(q.view(-1, 56, 128), wq, rotary_emb),
            _run(k.view(-1, 56, 128), wk, rotary_emb),
            v.view(-1, 56, 128),
        )


@torch.no_grad()
def _check():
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
    if not torch.equal(ref.view(torch.int16), _run(x, w, freqs).view(torch.int16)):
        raise ValueError("Q/K RMSNorm and RoPE differ from native H3")


def install_qk_rope(model):
    # Both standalone installers have already verified all blocks and slots.
    tr = model.transformer_infer
    if tr.use_fused_qkv_norm_rope or tr.num_heads != 56 or tr.head_dim != 128:
        return False
    try:
        _check()
    except Exception as exc:  # noqa: BLE001 - preserve both verified standalone operations
        logger.warning("Keeping separate H3 Q/K norm and RoPE: %s", exc)
        return False
    tr.qkv_norm_rope = QKRotary()
    tr.use_fused_qkv_norm_rope = True
    return True
