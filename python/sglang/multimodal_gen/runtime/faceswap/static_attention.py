# SPDX-License-Identifier: Apache-2.0
"""First-layer joint attention with an immutable media-to-media contribution."""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


@triton.jit
def _combine(out, fixed, other, a, b, n, H: tl.constexpr):
    # LSE is [head, query], output is [query, head, 128].
    row = tl.program_id(0)
    offset = (row % H) * n + row // H
    x = tl.load(a + offset)
    y = tl.load(b + offset)
    high = tl.maximum(x, y)
    p = tl.exp(x - high)
    q = tl.exp(y - high)
    i = row * 128 + tl.arange(0, 128)
    u = tl.load(fixed + i).to(tl.float32)
    v = tl.load(other + i).to(tl.float32)
    tl.store(out + i, (u * p + v * q) / (p + q))


def _partial(kernel, q, k, v):
    # The pinned FA2 interface exposes FP32 log-sum-exp without materializing
    # its quadratic debug probability matrix. Never request return_softmax.
    out, lse, _, _ = kernel(
        q[None], k[None], v[None], 0.0, 128**-0.5, False, -1, -1, 0.0, None, False
    )
    if lse.shape != (1, q.shape[1], len(q)) or lse.dtype != torch.float32:
        raise ValueError("Unsupported FA2 log-sum-exp layout")
    return out[0].contiguous(), lse[0].contiguous()


def _merge(fixed, other):
    u, a = fixed
    v, b = other
    out = torch.empty_like(u)
    _combine[(len(u) * u.shape[1],)](out, u, v, a, b, len(u), u.shape[1], num_warps=1)
    return out


@torch.no_grad()
def install_static_attention(model):
    try:
        from flash_attn.flash_attn_interface import _flash_attn_forward

        gen = torch.Generator(device="cuda").manual_seed(457)
        q, k, v = (
            torch.randn(193, 4, 128, dtype=torch.bfloat16, device="cuda", generator=gen)
            for _ in range(3)
        )
        partial = _flash_attn_forward
        expected, _ = _partial(partial, q, k, v)
        actual = _merge(
            _partial(partial, q, k[:71], v[:71]), _partial(partial, q, k[71:], v[71:])
        )
        if not bool(
            (actual.float() - expected.float()).norm()
            <= 0.008 * expected.float().norm()
        ):
            raise ValueError("FA2 split attention self-check failed")
    except Exception as exc:  # noqa: BLE001 - retain full attention on incompatible FA2
        logger.warning("Keeping whole first-layer attention. %s", exc)
        return False
    model._faceswap_partial_attention = partial
    return True


class StaticMedia:
    """Owned by one request, with the same lifetime as the checked QKV cache."""

    def __init__(self, kernel):
        self.kernel = kernel
        self.fixed = None

    def apply(self, fixed, dynamic, all_k, all_v, lo, stats):
        # Called only after comparing the post-AdaLN rows and rotary table.
        # All text and target queries still see the entire sequence.
        qs, ks, vs = fixed
        q, k, v = dynamic
        if self.fixed is None:
            self.fixed = _partial(self.kernel, qs, ks, vs)
            stats["static_attention_bytes"] = sum(t.nbytes for t in self.fixed)
            stats["static_attention_builds"] += 1
        else:
            stats["static_attention_hits"] += 1
        media = _merge(self.fixed, _partial(self.kernel, qs, k, v))
        rest, _ = _partial(self.kernel, q, all_k, all_v)
        return torch.cat((rest[:lo], media, rest[lo:]))
