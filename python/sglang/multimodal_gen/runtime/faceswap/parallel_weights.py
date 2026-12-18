# SPDX-License-Identifier: Apache-2.0
"""Shard the immutable, already merged FaceSwap checkpoint in CPU storage."""

from typing import NamedTuple

import torch


def row_slices(rows, tp, sp):
    return [
        slice(rows * u // sp, rows * (u + 1) // sp)
        for u in range(sp)
        for _ in range(tp)
    ]


def workspace_bytes(rows, tp, sp, tile, algorithm):
    """Estimate peak BF16 block workspace before reserving weights.

    The tiled FFN and attention do not peak at the same time. Keep the
    original Ulysses allowance as a floor, including its allocator margin.
    """
    local = (rows + sp - 1) // sp
    base = local * (49152 + 65536 // tp) + tile * (86016 // tp)
    if sp > 1:
        base += rows * 8192
    x = 2 * 5376
    q = 2 * 7168 // tp
    if algorithm == "hidden":
        # Local residual / normalized rows, projected heads, full X and RoPE.
        attention = local * (2 * x + 5 * q) + rows * (x + 2 * 96 * 4)
    elif algorithm == "kv":
        # Local QKV, packed send, output and two full-length KV tensors.
        attention = local * (x + 6 * q) + rows * 2 * q
    elif algorithm == "usp":
        # Ring workspace plus the QKV redistributed across Ulysses peers.
        attention = local * (x + 16 * q)
    elif algorithm == "ring":
        # QKV, double-buffered KV, BF16 partial and FP32 merge buffers.
        attention = local * (x + 13 * q)
    else:
        return base
    return max(base, attention)


def ordered_indices(n):
    # Bit reversal spreads any prefix over the stack. Placement can reuse
    # existing weights even if the next sequence requires a smaller budget.
    width = (n - 1).bit_length()
    return sorted(range(n), key=lambda i: f"{i:0{width}b}"[::-1])


class Block(NamedTuple):
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    out: torch.Tensor
    up: torch.Tensor
    down: torch.Tensor
    nq: torch.Tensor
    nk: torch.Tensor
    n1: torch.Tensor
    n2: torch.Tensor

    def size_bytes(self):
        return sum(t.nbytes for t in self)

    def device_copy(self, rank):
        return Block(*(t.to(rank, non_blocking=True) for t in self))


def _part(matrix, tp, rank, dim):
    if matrix.shape[dim] % tp:
        raise ValueError("H3 projection is not divisible by tensor parallel size")
    return matrix.chunk(tp, dim=dim)[rank]


def _pack(*parts):
    # LightX2V stores [in, out] transposed views. Keep the contiguous
    # [out, in] layout to avoid a CPU gather on every streamed transfer.
    if len(parts) == 1 and parts[0].t().is_contiguous():
        return parts[0]
    width = sum(p.shape[1] for p in parts)
    result = torch.empty(
        (width, parts[0].shape[0]),
        dtype=parts[0].dtype,
        pin_memory=parts[0].is_pinned(),
    )
    torch.cat([p.t() for p in parts], dim=0, out=result)
    return result.t()


def shard(block, tp, rank):
    def weight(layer):
        if (
            getattr(layer, "has_lora_branch", False)
            or getattr(layer, "has_diff", False)
            or getattr(layer, "pin_bias", None) is not None
        ):
            raise ValueError("Expected merged, bias-free H3 block projections")
        w = layer.pin_weight
        if w.dtype != torch.bfloat16 or w.device.type != "cpu":
            raise ValueError("Expected BF16 host weights")
        return w

    def column(w):
        return _part(w, tp, rank, 1)

    def row(layer):
        return _pack(_part(weight(layer), tp, rank, 0))

    a, f = block.attn, block.ff
    up = weight(f.in_proj)
    if tp > 1:
        # Split SwiGLU's value and gate independently along their output axis.
        up = _pack(*(column(p) for p in up.chunk(2, dim=1)))
    return Block(
        column(weight(a.to_q)),
        column(weight(a.to_k)),
        column(weight(a.to_v)),
        row(a.to_out),
        up,
        row(f.out_proj),
        weight(a.norm_q),
        weight(a.norm_k),
        weight(block.norm1),
        weight(block.norm2),
    )


class Placement:
    """Hold as many local layers as fit and prefetch misses into two slots."""

    def __init__(self, host, rank, budget, resident=None):
        self.host = host
        self.rank = rank
        size = host[0].size_bytes()
        count = min(len(host), budget // size)
        self.stream = torch.cuda.Stream(device=rank)
        self.fixed = {}
        self.slots = []
        self.pending = {}
        self.copied = 0
        self.misses = 0
        if count < len(host):
            if count < 2:
                raise RuntimeError(f"Insufficient activation headroom on cuda:{rank}")
            count -= 2
            self.slots = [
                Block(*(torch.empty_like(t, device=rank) for t in host[0]))
                for _ in range(2)
            ]
        for idx in ordered_indices(len(host))[:count]:
            if resident and idx in resident:
                self.fixed[idx] = resident[idx]
            else:
                self.fixed[idx] = host[idx].device_copy(rank)
                self.copied += size
        self.misses = len(host) - count
        self.missing = [i for i in range(len(host)) if i not in self.fixed]

    def _enqueue(self, idx, slot):
        with torch.cuda.stream(self.stream):
            for dst, src in zip(slot, self.host[idx], strict=True):
                dst.copy_(src, non_blocking=True)
            self.pending[idx] = (slot, self.stream.record_event())

    def begin(self):
        if self.missing:
            self.stream.wait_stream(torch.cuda.current_stream(self.rank))
            self.cursor = 0
            for idx, slot in zip(self.missing[:2], self.slots):
                self._enqueue(idx, slot)

    def take(self, i):
        if i in self.fixed:
            return self.fixed[i]
        block, ready = self.pending.pop(i)
        torch.cuda.current_stream(self.rank).wait_event(ready)
        return block

    def release(self, i, block):
        if i in self.fixed:
            return
        next_idx = self.cursor + 2
        self.cursor += 1
        if next_idx < len(self.missing):
            self.stream.wait_stream(torch.cuda.current_stream(self.rank))
            self._enqueue(self.missing[next_idx], block)
