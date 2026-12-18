# SPDX-License-Identifier: Apache-2.0
"""Optional H3 video decoder kernels. RMSNorm reductions can round differently."""

import logging
from types import MethodType

import torch
import triton
import triton.language as tl
from lightx2v.models.video_encoders.hf.minimax_h3.video_vae import (
    MiniMaxH3VideoAttention,
    MiniMaxH3VideoTransformerBlock,
    MiniMaxH3VideoViTDecoder3d,
)

logger = logging.getLogger(__name__)


@triton.jit
def _residual_norm(out, updated, x, weight, update, gate, WIDTH: tl.constexpr):
    col = tl.arange(0, WIDTH)
    idx = tl.program_id(0) * WIDTH + col
    h = tl.load(x + idx)
    if update is not None:
        h += tl.load(update + idx).to(tl.float32) * tl.load(gate + col)
        tl.store(updated + idx, h)
    if weight is not None:
        inv = tl.rsqrt(tl.sum(h * h, 0) / WIDTH + 1e-5)
        tl.store(out + idx, (h * inv) * tl.load(weight + col))


@triton.jit
def _rotary_norm(out, x, cos, sin, HEADS: tl.constexpr):
    # Each token has 32 independent 64-channel heads and 48 rotary channels.
    group = tl.program_id(0)
    row = group * HEADS + tl.arange(0, HEADS)
    col = tl.arange(0, 64)
    off = row[:, None] * 64
    a = tl.load(x + off + col[None, :]).to(tl.float32)
    inv = tl.rsqrt(tl.sum(a * a, 1) / 64 + 1e-5)
    peer = tl.where(col < 24, col + 24, col - 24)
    b = tl.load(x + off + peer[None, :]).to(tl.float32)
    # The original decoder casts normalized Q/K to FP16 before rotation.
    a = (a * inv[:, None]).to(tl.float16)
    b = (b * inv[:, None]).to(tl.float16)
    pos = group // (32 // HEADS) * 48 + col
    c = tl.load(cos + pos, col < 48, 1.0).to(tl.float16)
    s = tl.load(sin + pos, col < 48, 0.0).to(tl.float16)
    rotated = a * c[None, :] + tl.where(col[None, :] < 24, -b, b) * s[None, :]
    tl.store(out + off + col[None, :], tl.where(col[None, :] < 48, rotated, a))


@triton.jit
def _activate(out, proj, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    j = i + (i // 8192) * 8192
    gate = tl.load(proj + j + 8192).to(tl.float32)
    silu = (gate / (1.0 + tl.exp(-gate))).to(tl.float16)
    tl.store(out + i, tl.load(proj + j) * silu)


def _norm(x, weight=None, update=None, gate=None):
    y = None if weight is None else torch.empty_like(x, dtype=torch.float16)
    h = x if update is None else torch.empty_like(x)
    _residual_norm[(x.numel() // 2048,)](
        y,
        h if update is not None else None,
        x,
        weight,
        update,
        gate,
        2048,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return h, y


def _qk(x, rotary):
    y = torch.empty_like(x)
    _rotary_norm[(x.numel() // 512,)](
        y, x, *rotary, 8, num_warps=2, enable_fp_fusion=False
    )
    return y.view(*x.shape[:2], 32, 64)


def _swiglu(projected):
    out = projected.new_empty(*projected.shape[:2], 8192)
    _activate[(out.numel() // 1024,)](out, projected, 1024)
    return out


def _forward(block, x, rotary_emb):
    attn = block.attn
    _, y = _norm(x, block.norm1.weight)
    q = _qk(attn.to_q(y), rotary_emb)
    k = _qk(attn.to_k(y), rotary_emb)
    v = attn.to_v(y).view(*y.shape[:2], 32, 64)
    result = attn.calculate.apply(
        q, k, v, max_seqlen_q=q.shape[1], max_seqlen_kv=k.shape[1]
    )
    t = attn.to_out[0](result.view_as(y))
    del q, k, v, y, result
    x, y = _norm(x, block.norm2.weight, t, block.scale1)
    net = block.ff.net
    ff = net[2](_swiglu(net[0].proj(y)))
    return _norm(x, None, ff, block.scale2)[0]


def _compatible(block):
    if (
        type(block) is not MiniMaxH3VideoTransformerBlock
        or type(block.attn) is not MiniMaxH3VideoAttention
        or block.training
        or block.infer_dtype != torch.float16
        or block.sensitive_layer_dtype != torch.float32
        or block.attn.sensitive_layer_dtype != torch.float32
        or block.attn.to_qkv is not None
        or (block.attn.heads, block.attn.dim_head) != (32, 64)
    ):
        return False
    attn, net = block.attn, block.ff.net
    for norm, width, affine in (
        (block.norm1, 2048, True),
        (block.norm2, 2048, True),
        (attn.norm_q, 64, False),
        (attn.norm_k, 64, False),
    ):
        if (
            type(norm) is not torch.nn.RMSNorm
            or norm.eps != 1e-5
            or norm.normalized_shape != (width,)
            or norm.elementwise_affine != affine
        ):
            return False
    if not all(
        t.dtype == torch.float32 and t.shape == (2048,) and t.is_contiguous()
        for t in (block.scale1, block.scale2, block.norm1.weight, block.norm2.weight)
    ):
        return False
    for layer, shape in (
        (attn.to_q, (2048, 2048)),
        (attn.to_k, (2048, 2048)),
        (attn.to_v, (2048, 2048)),
        (attn.to_out[0], (2048, 2048)),
        (net[0].proj, (16384, 2048)),
        (net[2], (2048, 8192)),
    ):
        if (
            type(layer) is not torch.nn.Linear
            or layer.weight.shape != shape
            or layer.weight.dtype != torch.float16
        ):
            return False
    return True


def _can_run(x, rotary):
    # The largest intermediate is the 16384-wide FFN projection. All
    # pointer offsets, including those for the gate, must fit int32.
    return (
        not torch.is_grad_enabled()
        and not torch.is_autocast_enabled()
        and x.is_cuda
        and x.dtype == torch.float32
        and x.ndim == 3
        and x.shape[-1] == 2048
        and 0 < x.numel() * 8 < 2**31
        and x.is_contiguous()
        and isinstance(rotary, tuple)
        and len(rotary) == 2
        and all(
            t.device == x.device
            and t.shape == (*x.shape[:2], 1, 48)
            and t.dtype in (torch.float16, torch.float32)
            and t.is_contiguous()
            for t in rotary
        )
    )


def _run_block(decoder, block_index, block, hidden_states, rotary_emb):
    stats = decoder._faceswap_decoder_stats
    if decoder.training or not _can_run(hidden_states, rotary_emb):
        stats["fallbacks"] += 1
        return MiniMaxH3VideoViTDecoder3d._run_block(
            decoder, block_index, block, hidden_states, rotary_emb
        )
    result = _forward(block, hidden_states, rotary_emb)
    stats["calls"] += 1
    return result


@torch.no_grad()
def _check(decoder):
    # Warm all kernels before installing the hook. Keep the request RNG intact.
    block = decoder.transformer_blocks[0]
    device = block.scale1.device
    generator = torch.Generator(device=device).manual_seed(135)
    x = torch.randn((1, 257, 2048), generator=generator, device=device)
    ids = torch.randn((1, 257, 3), generator=generator, device=device)
    rotary = decoder.rope(ids)
    if not _can_run(x, rotary):
        return False
    expected = block(x, rotary)
    actual = _forward(block, x, rotary)
    return bool((actual - expected).norm() <= 1e-3 * expected.norm())


def install_vae_decoder(vae):
    """Install on this worker's unquantized, single-device H3 decoder only."""
    decoder = getattr(vae, "decoder", None)
    if (
        type(decoder) is not MiniMaxH3VideoViTDecoder3d
        or vae.decode_parallel
        or decoder.training
        or decoder.use_compile
        or decoder.block_offload_runner is not None
        or "_run_block" in vars(decoder)
        or decoder.infer_dtype != torch.float16
        or decoder.sensitive_layer_dtype != torch.float32
        or len(decoder.transformer_blocks) != 36
        or not all(_compatible(b) for b in decoder.transformer_blocks)
        or not all(
            t.is_cuda and t.device == decoder.register_tokens.device
            for t in decoder.parameters()
        )
        or torch.cuda.get_device_capability(decoder.register_tokens.device) != (8, 9)
    ):
        return False
    try:
        if not _check(decoder):
            logger.warning("Keeping native H3 decoder after numerical check")
            return False
    except Exception as exc:  # noqa: BLE001 - no hooks installed yet
        logger.warning("Keeping native H3 decoder after startup check: %s", exc)
        return False
    stats = {"layers": len(decoder.transformer_blocks), "calls": 0, "fallbacks": 0}
    decoder._faceswap_decoder_stats = stats
    decoder._run_block = MethodType(_run_block, decoder)
    return stats
