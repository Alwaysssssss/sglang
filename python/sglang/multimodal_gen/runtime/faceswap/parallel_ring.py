# SPDX-License-Identifier: Apache-2.0
"""H3 Ring Attention with local queries, two rotating KV slots and FP32 merging."""

import torch
from flash_attn import flash_attn_func


def _merge(q, kv, state):
    k, v = kv.unbind(1)
    # At dropout_p=0 FA2 returns the per-query log normalizer without
    # allocating the quadratic dropout mask.
    partial, lse, _ = flash_attn_func(
        q[None], k[None], v[None], causal=False, return_attn_probs=True
    )
    lse = lse[0].t().unsqueeze(-1).float()
    if state is None:
        return partial[0].float(), lse
    out, previous = state
    # Z_new / (Z_prev + Z_new) = sigmoid(log Z_new - log Z_prev).
    out.lerp_(partial[0].float(), (lse - previous).sigmoid())
    return out, torch.logaddexp(previous, lse)


def ring_attention(exchange, queries, qkvs, lengths):
    """Rotate valid KV rows between ranks that own the same heads.

    Each length describes one sequence block. Consecutive ranks within a
    block own different heads, split either by TP or by Ulysses in USP.
    """
    world = exchange.world
    steps = len(lengths)
    stride = world // steps
    slots = [
        [k.new_empty((max(lengths), 2, *k.shape[1:])) for _, k, _ in qkvs]
        for _ in range(2)
    ]
    for slot, (_, k, v) in zip(slots[0], qkvs):
        torch.stack((k, v), dim=1, out=slot[: len(k)])

    states = [None] * world
    for hop in range(steps):
        current, other = slots[hop % 2], slots[1 - hop % 2]
        sizes = [lengths[(r // stride - hop) % steps] for r in range(world)]
        transfers = []
        if hop + 1 < steps:
            for src, n in enumerate(sizes):
                dst = (src + stride) % world
                transfers.append((src, dst, current[src][:n], other[dst][:n]))
        with exchange.peer_transfers(transfers):
            for rank, q in enumerate(queries):
                if len(q) and sizes[rank]:
                    with torch.cuda.device(rank):
                        states[rank] = _merge(
                            q, current[rank][: sizes[rank]], states[rank]
                        )
    return [state[0].bfloat16() if len(q) else q for q, state in zip(queries, states)]
