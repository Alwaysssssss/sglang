# SPDX-License-Identifier: Apache-2.0
"""H3 on four GPUs with Ulysses pairs (0, 1), (2, 3) and rings (0, 2), (1, 3)."""

from itertools import pairwise

import torch

from .parallel_ring import ring_attention


def _exchange_pairs(exchange, sources, targets):
    """Transpose the two chunks per rank within each adjacent pair."""
    transfers = []
    for src, chunks in enumerate(sources):
        dst = src ^ 1
        transfers.append((src, dst, chunks[dst % 2], targets[dst][src % 2]))
    with exchange.peer_transfers(transfers):
        for r, chunks in enumerate(sources):
            targets[r][r % 2].copy_(chunks[r % 2])


def _gather_pairs(exchange, qkvs, lengths):
    # Pack [destination, local rows, QKV, 28 heads, 128] per sender.
    packed = [
        torch.stack([x.unflatten(1, (2, 28)).transpose(0, 1) for x in triple], dim=2)
        for triple in qkvs
    ]
    targets = [
        x.new_empty((sum(lengths[r // 2]), *x.shape[2:])) for r, x in enumerate(packed)
    ]
    _exchange_pairs(
        exchange,
        [x.unbind(0) for x in packed],
        [x.split(lengths[r // 2]) for r, x in enumerate(targets)],
    )
    return [x.unbind(1) for x in targets]


def usp_attention(exchange, qkvs, offsets, query_start):
    """Attend to both sequence blocks, then restore the original row owners."""
    lengths = [(b - a, c - b) for a, b, c in (offsets[:3], offsets[2:])]
    blocks = _gather_pairs(exchange, qkvs, lengths)
    # Clip only Q. A whole pair can have no output rows and still supplies KV.
    starts = offsets[::2]
    queries = [
        q[max(0, query_start - starts[r // 2]) :] for r, (q, _, _) in enumerate(blocks)
    ]
    outputs = ring_attention(exchange, queries, blocks, [sum(pair) for pair in lengths])
    del queries, blocks

    sizes = [max(0, end - max(start, query_start)) for start, end in pairwise(offsets)]
    pair_sizes = [sizes[:2], sizes[2:]]
    pieces = [x.new_empty((2, sizes[r], *x.shape[1:])) for r, x in enumerate(outputs)]
    _exchange_pairs(
        exchange,
        [x.split(pair_sizes[r // 2]) for r, x in enumerate(outputs)],
        [x.unbind(0) for x in pieces],
    )
    return [x.transpose(0, 1).flatten(1, 2).contiguous() for x in pieces]
