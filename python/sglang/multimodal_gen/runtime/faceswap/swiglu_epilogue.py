# SPDX-License-Identifier: Apache-2.0
"""L40S H3 BF16 up projection with the SwiGLU epilogue in registers."""

import logging
from contextlib import contextmanager
from functools import partial

import torch
import triton
import triton.language as tl

from .swiglu import _activate, _ff

logger = logging.getLogger(__name__)

# The benchmark also accepts other tiles and a pre-interleaved checkpoint.
# Production reads the existing H3 weight directly, including DMA slots.
CONFIG = (128, 128, 64, 4, 2, 16)
D = 5376
F = 14336
LONG_ROWS = 98304
MID_ROWS = 24576
GROUP_48 = (*CONFIG[:-1], 48)


def mid_config(rows):
    """The 73-frame FFN benefits from fusion. The 56-frame FFN did not."""
    return GROUP_48 if MID_ROWS <= rows < 32768 else None


def tuned_config(rows, tile_rows=0):
    # L40S H3 sweep. Only change the CTA traversal order, keeping dot tiles,
    # accumulator order, and the original split-half weight layout intact.
    if tile_rows and rows >= LONG_ROWS:
        rows = tile_rows
    if 32000 <= rows <= 131072:
        return GROUP_48
    return CONFIG


@triton.jit
def _up_swiglu(
    x,
    weight,
    table,
    out,
    rows,
    K: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP: tl.constexpr,
    INTERLEAVED: tl.constexpr,
):
    # Visit a group of adjacent row tiles before changing weight tiles.
    pid = tl.program_id(0)
    n_tiles = 2 * N // BN
    first = pid // (GROUP * n_tiles) * GROUP
    group_size = tl.minimum(tl.cdiv(rows, BM) - first, GROUP)
    local = pid % (GROUP * n_tiles)
    m = first + local % group_size
    n = local // group_size
    row = m * BM + tl.arange(0, BM)
    col = n * BN + tl.arange(0, BN)
    if not INTERLEAVED:
        col = col // 2 + (col % 2) * N
    k = tl.arange(0, BK)
    # Duplicate row 0 for the padded tail, discard those rows at the store.
    safe_row = tl.where(row < rows, row, 0)
    a = x + safe_row[:, None] * K + k[None, :]
    b = weight + col[:, None] * K + k[None, :]
    acc = tl.full((BM, BN), 0, tl.float32)
    for _ in range(K // BK):
        acc = tl.dot(tl.load(a), tl.trans(tl.load(b)), acc)
        a += BK
        b += BK

    # Keep the original BF16 projection and activation rounding points.
    value, gate = tl.split(tl.reshape(acc, (BM, BN // 2, 2)))
    value = value.to(tl.bfloat16)
    bits = gate.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.int32)
    activated = tl.load(table + bits)
    y = value.to(tl.float32) * activated.to(tl.float32)
    j = n * (BN // 2) + tl.arange(0, BN // 2)
    offset = row[:, None].to(tl.int64) * N + j[None, :]
    tl.store(out + offset, y.to(tl.bfloat16), mask=row[:, None] < rows)


def fused_up(x, weight, table, config=CONFIG, interleaved=False):
    bm, bn, bk, warps, stages, group = config
    y = x.new_empty((len(x), F))
    grid = (triton.cdiv(len(x), bm) * (2 * F // bn),)
    _up_swiglu[grid](
        x,
        weight,
        table,
        y,
        len(x),
        D,
        F,
        bm,
        bn,
        bk,
        group,
        interleaved,
        num_warps=warps,
        num_stages=stages,
    )
    return y


def _check(weight, table, rows, config):
    # A single non-zero input channel makes each dot product exact. Exercise
    # both value and gate across all columns and include a partial final tile.
    length = 272 if rows % 16 == 0 else 257
    x = weight.new_zeros((length, D))
    x.diagonal().fill_(1)
    expected = _activate(x @ weight, table)
    actual = fused_up(x, weight.T, table, config)
    if not torch.equal(expected.view(torch.int16), actual.view(torch.int16)):
        raise ValueError("H3 SwiGLU epilogue self-check failed")


def tiled_fused_ff(x, up, down, table, tile, config=CONFIG, interleaved=False):
    """Compute each fixed-size row slice with both full reduction axes."""
    out = torch.empty_like(x)
    for start in range(0, len(x), tile):
        part = slice(start, start + tile)
        # Do not retain the previous activation while allocating the next one.
        torch.mm(
            fused_up(x[part], up, table, config, interleaved),
            down,
            out=out[part],
        )
    return out


def _plain_projection(layer, x, shape):
    from lightx2v.common.ops.mm.mm_weight import MMWeight

    return (
        type(layer) is MMWeight
        and "apply" not in vars(layer)
        and not layer.has_lora_branch
        and not layer.has_diff
        and not hasattr(layer, "weight_diff")
        and getattr(layer, "bias", None) is None
        and layer.weight is not None
        and layer.weight.shape == shape
        and layer.weight.stride() == (1, shape[0])
        and layer.weight.dtype == x.dtype
        and layer.weight.device == x.device
    )


def _run(original, stats, table, checked, weights, hidden_states):
    x = hidden_states
    mid = mid_config(len(x)) if stats["mid"] and x.ndim == 2 else None
    if (
        stats.get("fallback")
        or x.ndim != 2
        or (mid is None and len(x) < stats["min_rows"])
        or x.shape[1] != D
        or x.numel() >= 2**31
        or x.device != table.device
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or torch.is_grad_enabled()
        or torch.is_autocast_enabled()
    ):
        return original(weights, x)
    # A short target-only suffix can still use the fused up projection.
    # Only a long FFN may replace the original down projection with row tiles.
    tile = stats["tile_rows"] if len(x) >= LONG_ROWS else 0
    up = weights.in_proj
    if not _plain_projection(up, x, (D, 2 * F)) or (
        tile and not _plain_projection(weights.out_proj, x, (F, D))
    ):
        stats["fallback"] = "projection"
        return original(weights, x)

    # Choose once for all fixed tiles, including the final partial tile.
    config = mid or (tuned_config(len(x), tile) if stats["tuned"] else CONFIG)
    # The target-only suffix may use another config or Triton specialization.
    for rows in (tile, len(x)) if tile else (len(x),):
        key = (config, rows % 16 == 0)
        if key not in checked:
            try:
                _check(up.weight, table, rows, config)
            except Exception as exc:  # noqa: BLE001 - keep the installed FFN
                stats["fallback"] = "self_check"
                logger.warning("Keeping original H3 SwiGLU. %s", exc)
                return original(weights, x)
            checked.add(key)
            stats["checked"] = True

    if tile:
        result = tiled_fused_ff(
            x, up.weight.T, weights.out_proj.weight, table, tile, config
        )
        stats["tiled_calls"] += 1
    else:
        result = weights.out_proj.apply(fused_up(x, up.weight.T, table, config))
    if mid is not None:
        stats["mid_calls"] += 1
    elif config != CONFIG:
        stats["tuned_calls"] += 1
    stats["calls"] += 1
    stats["max_rows"] = max(stats["max_rows"], len(x))
    return result


@contextmanager
def epilogue_scope(runner):
    """Choose fusion by actual FFN length. Keep row tiling opt-in and long-only."""
    options = getattr(runner, "execution", {})
    minimum = options.get("ffn_epilogue_min_rows", LONG_ROWS)
    tile = options.get("ffn_epilogue_tile_rows", 0)
    tuned = options.get("ffn_epilogue_tuned", False)
    mid = options.get("ffn_epilogue_mid", False)
    if type(mid) is not bool:
        raise ValueError("FFN epilogue mid-length dispatch must be a boolean")
    if type(tuned) is not bool:
        raise ValueError("FFN epilogue tuning must be a boolean")
    if type(minimum) is not int or not 16384 <= minimum <= LONG_ROWS:
        raise ValueError(
            "FFN epilogue minimum rows must be an integer in [16384, 98304]"
        )
    if type(tile) is not int or (tile and (tile % 256 or not 4096 <= tile <= 65536)):
        raise ValueError(
            "FFN epilogue tile rows must be 0 or a multiple of 256 in [4096, 65536]"
        )
    stats = runner.denoise_stats["ffn_epilogue"] = {
        "calls": 0,
        "tiled_calls": 0,
        "tuned": tuned,
        "tuned_calls": 0,
        "mid": mid,
        "mid_calls": 0,
        "min_rows": minimum,
        "tile_rows": tile,
        "max_rows": 0,
        "lookup_table": False,
        "checked": False,
    }
    rows = runner.denoise_stats.get("rows")
    # A shorter target-only suffix can enter the mid-length range even
    # when the full sequence is below the regular fusion threshold.
    if rows is not None and rows < minimum and not (mid and rows >= MID_ROWS):
        yield
        return
    tr = runner.model.transformer_infer
    original = tr._ff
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
    if (
        not isinstance(table, torch.Tensor)
        or not table.is_cuda
        or table.dtype != torch.bfloat16
        or table.shape != (65536,)
        or not table.is_contiguous()
    ):
        stats["fallback"] = "table_unavailable"
        yield
        return
    stats["lookup_table"] = True
    if torch.cuda.get_device_capability(table.device) != (8, 9):
        stats["fallback"] = "architecture"
        yield
        return
    tr._ff = partial(_run, original, stats, table, set())
    try:
        yield
    finally:
        tr._ff = original
        if (
            rows is not None
            and not stats["calls"]
            and (rows >= minimum or (mid and mid_config(rows) is not None))
        ):
            stats.setdefault("fallback", "unsupported_input")
