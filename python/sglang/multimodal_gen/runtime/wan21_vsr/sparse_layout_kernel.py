"""Restore sparse attention output to the token-major layout used by Wan's output projection."""

import torch
import triton
import triton.language as tl


@triton.jit
def _restore_token_order_kernel(
    INPUT, INVERSE, OUTPUT, seq,
    input_head_stride, input_seq_stride,
    HEADS: tl.constexpr, DIM: tl.constexpr,
    ROWS: tl.constexpr, TILE_HEADS: tl.constexpr,
):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    channels = tl.arange(0, TILE_HEADS * DIM)
    heads = tl.program_id(1) * TILE_HEADS + channels // DIM
    # INVERSE maps each frame-major token to its position in the attention output.
    src = tl.load(INVERSE + rows, rows < seq, other=0)
    input_offsets = (
        src[:, None] * input_seq_stride
        + heads[None, :] * input_head_stride
        + channels[None, :] % DIM
    )
    mask = (rows[:, None] < seq) & (heads[None, :] < HEADS)
    values = tl.load(INPUT + input_offsets, mask, other=0)
    output_offsets = (
        rows[:, None] * (HEADS * DIM)
        + tl.program_id(1) * (TILE_HEADS * DIM)
        + channels[None, :]
    )
    tl.store(OUTPUT + output_offsets, values, mask)


def restore_token_order(attention, inverse):
    _, heads, _, dim = attention.shape
    seq = inverse.numel()
    output = attention.new_empty((1, seq, heads, dim))
    rows, tile_heads = 8, 4
    grid = (triton.cdiv(seq, rows), triton.cdiv(heads, tile_heads))
    with torch.cuda.device(attention.device):
        _restore_token_order_kernel[grid](
            attention, inverse, output, seq,
            attention.stride(1), attention.stride(2),
            heads, dim, rows, tile_heads,
        )
    return output
