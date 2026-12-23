# SPDX-License-Identifier: Apache-2.0
"""BF16 H3 SwiGLU with online SiLU or an exhaustive lookup table."""

import logging
from contextlib import contextmanager
from functools import partial

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


@triton.jit
def _swiglu(out, projected, table, peaks, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    offset = i + (i // WIDTH) * WIDTH
    value = tl.load(projected + offset)
    gate = tl.load(projected + offset + WIDTH)
    if table is None:
        # Keep the BF16 boundary in value * F.silu(gate). Verify the CUDA
        # division/exp lowering over the entire gate domain at installation.
        x = gate.to(tl.float32)
        silu = (x / (1.0 + tl.exp(-x))).to(tl.bfloat16)
    else:
        bits = gate.to(tl.uint16, bitcast=True).to(tl.int32)
        silu = tl.load(table + bits)
    result = value.to(tl.float32) * silu.to(tl.float32)
    rounded = result.to(tl.bfloat16)
    tl.store(out + i, rounded)
    if peaks is not None:
        tl.store(peaks + tl.program_id(0), tl.max(tl.abs(rounded.to(tl.float32)), 0))


# A 362-frame request can exceed 2**31 projected elements. Slice whole
# rows so every Triton pointer offset fits signed int32, including the gate.
_ROWS_PER_LAUNCH = 65536


def _activate(projected, table, *, quantize=None):
    width = 14336
    if (
        projected.is_cuda
        and (table is None or projected.device == table.device)
        and projected.dtype == torch.bfloat16
        and projected.ndim == 2
        and projected.shape[1] == 2 * width
        and projected.is_contiguous()
        and projected.shape[0] > 0
    ):
        # Every row has an integral number of 1024-element tiles.
        out = projected.new_empty((projected.shape[0], width))
        peaks = (
            out.new_empty((out.numel() // 1024,), dtype=torch.float32)
            if quantize
            else None
        )
        for start in range(0, len(projected), _ROWS_PER_LAUNCH):
            end = start + _ROWS_PER_LAUNCH
            chunk = out[start:end]
            tile_max = peaks[start * (width // 1024) :] if peaks is not None else None
            _swiglu[(chunk.numel() // 1024,)](
                chunk, projected[start:end], table, tile_max, width, 1024
            )
        return quantize(out, peaks) if quantize else out
    value, gate = projected.chunk(2, dim=-1)
    return value * F.silu(gate)


def _ff(table, weights, hidden_states, *, quantize=None):
    projected = weights.in_proj.apply(hidden_states)
    return weights.out_proj.apply(_activate(projected, table, quantize=quantize))


def _tile_rows(rows, max_rows=32768):
    # Balance the tail while respecting a multiple-of-256 row limit.
    tiles = triton.cdiv(rows, max_rows)
    return triton.cdiv(rows, tiles * 256) * 256


def tiled_ff(original, stats, weights, hidden_states, *, table=None, max_rows=32768):
    """Tile both BF16 projections and SwiGLU together, never the reduction axis."""
    from lightx2v.common.ops.mm.mm_weight import MMWeight

    from .offload import ffn_policy

    x = hidden_states
    # The last block can have a much shorter target-only suffix. Check the
    # actual row count, including when the last-block optimization falls back.
    if (
        x.ndim != 2
        or ffn_policy(x.shape[0]) != "stream_tiled"
        or x.shape[1] != 5376
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or torch.is_grad_enabled()
        or torch.is_autocast_enabled()
    ):
        return original(weights, x)
    for p, shape in (
        (weights.in_proj, (5376, 28672)),
        (weights.out_proj, (14336, 5376)),
    ):
        if (
            type(p) is not MMWeight
            or "apply" in vars(p)
            or p.has_lora_branch
            or p.has_diff
            or hasattr(p, "weight_diff")
            or getattr(p, "bias", None) is not None
            or p.weight is None
            or p.weight.device != x.device
            or p.weight.dtype != x.dtype
            or p.weight.shape != shape
        ):
            stats["fallback"] = "projection"
            return original(weights, x)

    out = torch.empty_like(x)
    tile = _tile_rows(len(x), max_rows)
    for start in range(0, len(x), tile):
        rows = slice(start, start + tile)
        # The full up projection can exceed 12 GiB. Release each tile as soon
        # as SwiGLU is enqueued and write directly into the final output.
        torch.mm(
            _activate(weights.in_proj.apply(x[rows]), table),
            weights.out_proj.weight,
            out=out[rows],
        )
    stats["tiled_calls"] += 1
    stats["max_tile_rows"] = max(stats.get("max_tile_rows", 0), tile)
    return out


@contextmanager
def tiled_ffn_scope(runner, tile_rows):
    """Bound both FFN projections for this request, preserving the SiLU table."""
    from .offload import ffn_policy

    if (
        type(tile_rows) is not int
        or not 4096 <= tile_rows <= _ROWS_PER_LAUNCH
        or tile_rows % 256
    ):
        raise ValueError("FFN tile limit must be a multiple of 256 in [4096, 65536]")
    stats = runner.denoise_stats["ffn_tiling"] = {
        "limit": tile_rows,
        "tiled_calls": 0,
        "max_tile_rows": 0,
    }
    rows = runner.denoise_stats.get("rows")
    if rows is not None and ffn_policy(rows) != "stream_tiled":
        yield
        return

    tr = runner.model.transformer_infer
    original = tr._ff
    # Only wrap the verified SwiGLU hook. In particular a quantizing hook
    # carries extra keyword arguments that tiled_ff must never bypass.
    if (
        not isinstance(original, partial)
        or original.func is not _ff
        or len(original.args) != 1
        or original.keywords
    ):
        stats["fallback"] = "swiglu_unavailable"
        yield
        return
    table = original.args[0]
    stats["lookup_table"] = table is not None
    tr._ff = partial(tiled_ff, original, stats, table=table, max_rows=tile_rows)
    try:
        yield
    finally:
        tr._ff = original
        if rows is not None and not stats["tiled_calls"]:
            stats.setdefault("fallback", "unsupported_input")


@torch.no_grad()
def _checked_table(*, online=False):
    # 128 KiB covers the complete BF16 domain. Do not approximate exp or
    # silently remove the rounding boundary between activation and product.
    bits = torch.arange(65536, device="cuda", dtype=torch.int32).short()
    table = None if online else F.silu(bits.view(torch.bfloat16))
    gate = torch.cat((bits, bits[:6144])).view(torch.bfloat16).reshape(5, 14336)
    gen = torch.Generator(device="cuda").manual_seed(162)
    random = torch.randn(gate.shape, device="cuda", dtype=gate.dtype, generator=gen)
    for value in (torch.ones_like(gate), gate.roll(37), random):
        projected = torch.cat((value, gate), dim=-1)
        v, g = projected.chunk(2, dim=-1)
        expected = v * F.silu(g)
        actual = _activate(projected, table)
        if not torch.equal(actual.view(torch.int16), expected.view(torch.int16)):
            raise ValueError("H3 BF16 SwiGLU startup check failed")
    return table


def install_swiglu(model, *, online=False):
    """Keep both BF16 projections intact, replacing just the pointwise operation."""
    tr = model.transformer_infer
    if (
        tr.use_compile
        or tr.tp_size != 1
        or tr.infer_dtype != torch.bfloat16
        or model.config.get("dit_quantized")
        or model.config.get("dit_quant_scheme", "Default") != "Default"
        or "_ff" in vars(tr)
    ):
        return False
    try:
        table = _checked_table(online=online)
    except Exception as exc:  # noqa: BLE001 - leave the original module untouched
        logger.warning("Keeping native H3 SwiGLU after startup check: %s", exc)
        return False
    tr._ff = partial(_ff, table)
    return True
