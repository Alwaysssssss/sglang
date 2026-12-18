# SPDX-License-Identifier: Apache-2.0
"""Exact partial split-half RoPE for the L40S FaceSwap checkpoint."""

import logging
from types import MethodType

import torch
import triton
import triton.language as tl
from lightx2v.common.ops.rope import TorchRealRope

logger = logging.getLogger(__name__)


@triton.jit
def _negate(x):
    # Triton 3.1 can lower unary minus to +0 - x. Flip the sign bit so +0
    # becomes -0, just as in TorchRealRope._rotate_split_half.
    return (x.to(tl.uint32, bitcast=True) ^ 0x80000000).to(tl.float32, bitcast=True)


@triton.jit
def _rotary(output, x, cos, sin, GROUP: tl.constexpr):
    # The 56 heads share one FP32 cos/sin row per token. Only channels
    # [0, 48) and [48, 96) form pairs. The final 32 pass through unchanged.
    pid = tl.program_id(0)
    token = pid // (56 // GROUP)
    head = pid * GROUP + tl.arange(0, GROUP)
    col = tl.arange(0, 128)
    base = head[:, None] * 128
    active = col < 96
    values = tl.load(x + base + col[None, :])
    partner = tl.where(col < 48, col + 48, col - 48)
    paired = tl.load(x + base + partner[None, :], mask=active[None, :], other=0.0)
    paired = paired.to(tl.float32)
    rotated = tl.where(col[None, :] < 48, _negate(paired), paired)
    c = tl.load(cos + token * 96 + col, mask=active, other=1.0)
    s = tl.load(sin + token * 96 + col, mask=active, other=0.0)
    result = values.to(tl.float32) * c[None, :] + rotated * s[None, :]
    result = tl.where(active[None, :], result.to(values.dtype), values)
    tl.store(output + base + col[None, :], result)


def _apply_single(self, x, freqs, rotary_dim=None, unsqueeze_dim=-2, **kwargs):
    if (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.ndim == 3
        and x.shape[1:] == (56, 128)
        and 0 < x.numel() < 2**31
        and x.is_contiguous()
        and rotary_dim == 96
        and unsqueeze_dim == -2
        and isinstance(freqs, tuple)
        and len(freqs) == 2
        and all(
            t.device == x.device
            and t.dtype == torch.float32
            and t.shape == (x.shape[0], 96)
            and t.is_contiguous()
            for t in freqs
        )
    ):
        output = torch.empty_like(x)
        # TorchRealRope rounds each FP32 multiply before adding. Contracting
        # either multiply into an FMA changes some final BF16 values.
        with torch.cuda.device(x.device):
            _rotary[(x.shape[0] * 7,)](
                output, x, *freqs, GROUP=8, num_warps=4, enable_fp_fusion=False
            )
        return output
    return TorchRealRope.apply_single(
        self, x, freqs, rotary_dim=rotary_dim, unsqueeze_dim=unsqueeze_dim, **kwargs
    )


@torch.no_grad()
def _warmup(rope):
    # Compile before serving. The local generator leaves request RNG untouched.
    rng = torch.Generator(device="cuda").manual_seed(817)
    x = torch.randn(257, 56, 128, dtype=torch.bfloat16, device="cuda", generator=rng)
    x[0].zero_()
    x[1].fill_(-0.0)
    angles = torch.randn(257, 96, dtype=torch.float32, device="cuda", generator=rng)
    freqs = (angles.cos(), angles.sin())
    expected = rope.apply_single(x, freqs, rotary_dim=96)
    actual = _apply_single(rope, x, freqs, rotary_dim=96)
    if not torch.equal(expected.view(torch.int16), actual.view(torch.int16)):
        raise ValueError("RoPE differs from the BF16 TorchRealRope output")


def install_rotary(model):
    """Bind both the resident blocks and the two streamed block slots."""
    weights = model.transformer_weights
    buffers = getattr(weights, "offload_block_cuda_buffers", None)
    ropes = [b.attn.rope for b in (*weights.blocks, *(buffers or ()))]
    if not ropes or any(
        type(r) is not TorchRealRope
        or r.layout != "split_half"
        or r.compute_dtype != torch.float32
        or "apply_single" in vars(r)
        for r in ropes
    ):
        logger.warning("Keeping original RoPE for unsupported weights or layout")
        return False
    try:
        _warmup(ropes[0])
    except Exception as exc:  # noqa: BLE001 - retain the image path on JIT or parity failure
        logger.warning("Keeping original RoPE after startup check: %s", exc)
        return False
    for rope in ropes:
        rope.apply_single = MethodType(_apply_single, rope)
    return True
