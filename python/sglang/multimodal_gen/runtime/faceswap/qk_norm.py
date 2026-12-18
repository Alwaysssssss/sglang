# SPDX-License-Identifier: Apache-2.0
"""Exact H3 Q/K RMSNorm for the Torch 2.5.1 CUDA 12.4 L40S image."""

import logging
from types import MethodType

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from lightx2v.common.ops.norm.rms_norm_weight import RMSWeightNative

logger = logging.getLogger(__name__)


@triton.jit
def _bf(x):
    # The image's composite aten.rms_norm materializes BF16 intermediates.
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _rms128(out, x, w, R: tl.constexpr):
    rows = tl.program_id(0) * R + tl.arange(0, R)
    col = tl.arange(0, 32)
    idx = rows[:, None] * 128 + col[None, :]
    a = tl.load(x + idx).to(tl.float32)
    b = tl.load(x + idx + 32).to(tl.float32)
    c = tl.load(x + idx + 64).to(tl.float32)
    d = tl.load(x + idx + 96).to(tl.float32)
    # ATen/native/cuda/Reduce.cuh, contiguous width 128, >=56 rows.
    # thread_reduce_impl combines each lane's four BF16 squares in FP32.
    # block_x_reduce uses shuffle-down offsets 1, 2, 4, 8, 16 in this order.
    partial = ((_bf(a * a) + _bf(b * b)) + _bf(c * c)) + _bf(d * d)
    for j in tl.static_range(5):
        left, right = tl.split(tl.reshape(partial, (R, 16 >> j, 2)))
        partial = left + right
    mean = _bf(partial * 0.0078125)
    # add_.Scalar receives 1e-5 rounded to BF16 before addition.
    den = _bf(mean + 1.0013580322265625e-5)
    scale = _bf(tl.rsqrt(den))
    for i in tl.static_range(4):
        xx = tl.load(x + idx + 32 * i).to(tl.float32)
        ww = tl.load(w + col + 32 * i).to(tl.float32)
        res = _bf(xx * scale) * ww[None, :]
        tl.store(out + idx + 32 * i, res.to(tl.bfloat16))


def _run(x, weight):
    out = torch.empty_like(x)
    # Each token contains 56 heads, divisible into groups of four rows.
    _rms128[(x.numel() // 512,)](
        out, x, weight, R=4, num_warps=4, enable_fp_fusion=False
    )
    return out


def _apply(self, input_tensor):
    # Streaming slots receive new weights on every block. Resolve the native
    # effective weight (including any weight_diff) on each invocation.
    weight = self._get_actual_weight()
    x = input_tensor
    if (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.ndim == 3
        and x.shape[1:] == (56, 128)
        and 0 < x.numel() < 2**31
        and x.is_contiguous()
        and weight is not None
        and weight.device == x.device
        and weight.dtype == x.dtype
        and weight.shape == (128,)
        and weight.is_contiguous()
        and self.eps == 1e-5
        and not torch.is_autocast_enabled()
        and not x.requires_grad
        and not weight.requires_grad
    ):
        return _run(x, weight)
    return F.rms_norm(x, (x.shape[-1],), weight, self.eps)


@torch.no_grad()
def _warmup():
    rng = torch.Generator(device="cuda").manual_seed(924)
    opts = {"device": "cuda", "dtype": torch.bfloat16}
    x = torch.randn(257, 56, 128, generator=rng, **opts)
    w = torch.randn(128, generator=rng, **opts)
    # The order of summation determines which side of a BF16 tie survives.
    # These two rows have the same values and different reference outputs.
    edge = torch.tensor([1.0, 2**-4, 2**-12, 2**-12], **opts)
    x[0, :2].zero_()
    x[0, 0, :4] = edge
    x[0, 1, ::32] = edge
    w[0] = 1
    expected = F.rms_norm(x, (128,), w, 1e-5)
    actual = _run(x, w)
    if not torch.equal(expected.view(torch.int16), actual.view(torch.int16)):
        raise ValueError("Q/K normalization differs from native BF16 RMSNorm")


def install_qk_norm(model):
    """Validate the image before changing any resident or offloaded Q/K norm."""
    if (
        torch.__version__ != "2.5.1+cu124"
        or triton.__version__ != "3.1.0"
        or not torch.cuda.is_available()
        or torch.cuda.device_count() != 1
        or torch.cuda.get_device_capability() != (8, 9)
    ):
        logger.warning("Keeping native Q/K RMSNorm on this runtime")
        return False
    weights = model.transformer_weights
    buffers = getattr(weights, "offload_block_cuda_buffers", None)
    norms = [
        norm
        for b in (*weights.blocks, *(buffers or ()))
        for norm in (b.attn.norm_q, b.attn.norm_k)
    ]
    if not norms or any(
        type(norm) is not RMSWeightNative
        or norm.eps != 1e-5
        or norm.infer_dtype != torch.bfloat16
        or "apply" in vars(norm)
        for norm in norms
    ):
        logger.warning("Keeping native Q/K RMSNorm for unsupported weights")
        return False
    try:
        _warmup()
    except Exception as exc:  # noqa: BLE001 - keep the unmodified image path
        logger.warning("Keeping native Q/K RMSNorm after startup check: %s", exc)
        return False
    for norm in norms:
        norm.apply = MethodType(_apply, norm)
    return True
