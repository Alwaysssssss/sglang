# SPDX-License-Identifier: Apache-2.0
"""Reduce copies in the released H3 VAE encoder without changing its arithmetic."""

import logging
from types import MethodType

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from lightx2v.models.video_encoders.hf.minimax_h3.video_vae import (
    MiniMaxH3VideoCausalConv3d,
    MiniMaxH3VideoGroupNorm,
    MiniMaxH3VideoResnetBlock3d,
)
from triton.language.extra.cuda import libdevice

logger = logging.getLogger(__name__)


@triton.jit
def _pad_planes(
    src,
    dst,
    T: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    BLOCK: tl.constexpr,
    FRAME_CHANNELS: tl.constexpr = 0,
):
    # One plane per channel and frame. The first two planes in each channel
    # are zero. Reflect a single pixel on all four sides of the other planes.
    pos = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    plane = tl.program_id(1)
    channel = plane // (T + 2)
    frame = plane % (T + 2)
    y = pos // (W + 2)
    x = pos % (W + 2)
    y = tl.where(y == 0, 1, tl.where(y > H, H - 2, y - 1))
    x = tl.where(x == 0, 1, tl.where(x > W, W - 2, x - 1))
    valid = pos < (H + 2) * (W + 2)
    if FRAME_CHANNELS:
        # Native GroupNorm returns [B*T, C, 1, H, W]. Move back to NCTHW
        # while rounding to FP16, applying SiLU and writing the padded volume.
        batch = channel // FRAME_CHANNELS
        source = (batch * T + frame - 2) * FRAME_CHANNELS + channel % FRAME_CHANNELS
    else:
        source = channel * T + frame - 2
    offset = source * H * W + y * W + x
    value = tl.load(src + offset, valid & (frame >= 2), 0)
    if FRAME_CHANNELS:
        a = value.to(tl.float16).to(tl.float32)
        value = tl.div_rn(a, 1.0 + libdevice.exp(-a))
    tl.store(dst + plane * (H + 2) * (W + 2) + pos, value, valid)


def _pad(x):
    b, c, t, h, w = x.shape
    out = x.new_empty(b, c, t + 2, h + 2, w + 2)
    grid = (triton.cdiv((h + 2) * (w + 2), 1024), b * c * (t + 2))
    _pad_planes[grid](x.view(torch.int16), out.view(torch.int16), t, h, w, 1024)
    return out


def _conv(layer, hidden_states):
    x = hidden_states
    if x.is_cuda and x.dtype == torch.float16 and x.ndim == 5 and x.is_contiguous():
        b, c, t, h, w = x.shape
        planes = b * c * (t + 2)
        if min(h, w) > 1 and planes <= 65535 and planes * (h + 2) * (w + 2) < 2**31:
            return F.conv3d(
                _pad(x),
                layer.weight,
                layer.bias,
                stride=layer.stride,
                dilation=layer.dilation,
            )
    return MiniMaxH3VideoCausalConv3d.forward(layer, x)


def _normalize_frames(layer, x):
    b, c, t, h, w = x.shape
    frames = x.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
    return F.group_norm(
        frames.view(b * t, c, 1, h, w),
        layer.num_groups,
        layer.weight,
        layer.bias,
        layer.eps,
    )


def _norm(layer, hidden_states):
    # Let one native copy perform both the cast and the layout change on
    # either side of the original FP32, per-frame GroupNorm reduction.
    x = hidden_states
    if not x.is_cuda or x.dtype != torch.float16 or x.ndim != 5:
        return MiniMaxH3VideoGroupNorm.forward(layer, x)
    b, c, t, h, w = x.shape
    normalized = _normalize_frames(layer, x)
    return (
        normalized.view(b, t, c, h, w)
        .transpose(1, 2)
        .to(x.dtype, memory_format=torch.contiguous_format)
    )


def _activate_pad(normalized, shape):
    b, c, t, h, w = shape
    out = normalized.new_empty((b, c, t + 2, h + 2, w + 2), dtype=torch.float16)
    grid = (triton.cdiv((h + 2) * (w + 2), 1024), b * c * (t + 2))
    _pad_planes[grid](normalized, out, t, h, w, 1024, c)
    return out


def _norm_conv(norm, conv, x):
    b, c, t, h, w = x.shape
    planes = b * c * (t + 2)
    if min(h, w) <= 1 or planes > 65535 or planes * (h + 2) * (w + 2) >= 2**31:
        return conv(F.silu(norm(x)))
    padded = _activate_pad(_normalize_frames(norm, x), x.shape)
    return F.conv3d(
        padded, conv.weight, conv.bias, stride=conv.stride, dilation=conv.dilation
    )


def _resnet(block, hidden_states):
    x = hidden_states
    if (
        torch.is_grad_enabled()
        or torch.is_autocast_enabled()
        or block.training
        or not x.is_cuda
        or x.dtype != torch.float16
        or x.ndim != 5
        or not x.is_contiguous()
        or not x.numel()
    ):
        return MiniMaxH3VideoResnetBlock3d.forward(block, x)
    y = _norm_conv(block.norm1, block.conv1, x)
    y = _norm_conv(block.norm2, block.conv2, y)
    return y + (block.conv_shortcut(x) if block.conv_shortcut is not None else x)


@torch.no_grad()
def _check_activation():
    # Check the actual fused kernel on every finite FP16 input. Ordinary
    # Triton exp/div increments or decrements the last bit for some gates.
    bits = torch.arange(65536, device="cuda", dtype=torch.int32).short()
    gate = bits.view(torch.float16).view(1, 1, 1, 256, 256)
    gate = torch.where(gate.isfinite(), gate, 0.0)
    got = _activate_pad(gate.float(), gate.shape)
    expected = _pad(F.silu(gate))
    return torch.equal(got.view(torch.int16), expected.view(torch.int16))


def install_vae_encoder(vae, *, fused=False):
    """Restrict the hooks to this worker's unquantized encoder down blocks."""
    if (
        vae.sensitive_layer_dtype != torch.float32
        or vae._use_channels_last_encoder_input
        or vae.encode_parallel
    ):
        return False
    counts = {"pad": 0, "norm": 0}
    for layer in vae.encoder.down_blocks.modules():
        if "forward" in vars(layer):
            continue
        if (
            type(layer) is MiniMaxH3VideoCausalConv3d
            and layer.weight.dtype == torch.float16
            and layer.spatial_padding_mode == "reflect"
            and layer.spatial_padding == 1
            and layer.temporal_padding == 2
        ):
            layer.forward = MethodType(_conv, layer)
            counts["pad"] += 1
        elif (
            type(layer) is MiniMaxH3VideoGroupNorm
            and layer.weight.dtype == torch.float32
        ):
            layer.forward = MethodType(_norm, layer)
            counts["norm"] += 1
    if fused and all(counts.values()):
        counts["resnet"] = 0
        try:
            if not _check_activation():
                raise ValueError("FP16 SiLU validation failed")
        except Exception as exc:  # noqa: BLE001 - keep the existing layer hooks
            logger.warning("Skipping H3 encoder activation fusion: %s", exc)
            return counts
        for block in vae.encoder.down_blocks.modules():
            if (
                type(block) is MiniMaxH3VideoResnetBlock3d
                and "forward" not in vars(block)
                and not block.training
                and all(
                    getattr(layer.forward, "__func__", None) is hook
                    for layer, hook in (
                        (block.conv1, _conv),
                        (block.conv2, _conv),
                        (block.norm1, _norm),
                        (block.norm2, _norm),
                    )
                )
            ):
                block.forward = MethodType(_resnet, block)
                counts["resnet"] += 1
    return counts if any(counts.values()) else False
