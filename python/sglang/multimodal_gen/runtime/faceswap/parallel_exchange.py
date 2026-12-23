# SPDX-License-Identifier: Apache-2.0
"""Single-process H3 collectives. CUDA rank = sequence rank * tp + TP rank."""

import os
from contextlib import contextmanager
from itertools import accumulate, pairwise

import torch
from flash_attn import flash_attn_func


class Exchange:
    """Run on the caller's current stream on each device, without a process group."""

    def __init__(self, tp, sp):
        if tp < 1 or sp < 1 or 56 % (tp * sp):
            raise ValueError("TP * SP must divide 56 attention heads")
        self.tp, self.sp = tp, sp
        self.world = tp * sp
        if self.world > torch.cuda.device_count():
            raise ValueError("Not enough visible CUDA devices for TP * SP")
        if "expandable_segments:True" in os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""):
            torch.cuda.memory._set_allocator_settings("expandable_segments:False")
        self._send = (
            [torch.cuda.Stream(device=i) for i in range(self.world)] if sp > 1 else []
        )
        self._compute = [torch.cuda.Stream(device=i) for i in range(len(self._send))]
        self._heads = 56 // self.world

    def _group_heads(self, rows, query_start):
        # L40S BF16 exchange + FA2 sweeps at 10,248 and 33,739 rows.
        # Small chunks expose more PCIe overlap but cost more launches.
        if rows < 8192:
            return self._heads
        if rows < 32768:
            return 7
        if self.sp == 8 and rows < 65536:
            # 56 directed sends per direction. Very small groups become
            # CPU-launch bound on this PCIe topology at medium lengths.
            return 4 if not query_start else 7
        if self.tp == self.sp == 2 and query_start == 0:
            return 1
        return 2

    def _head_groups(self, rows, query_start):
        """Widths in head order, including any partial final group."""
        width = self._group_heads(rows, query_start)
        count, tail = divmod(self._heads, width)
        return (width,) * count + ((tail,) if tail else ())

    def reduce(self, xs):
        """Sum row-parallel projection results in place within each TP group."""
        if len(xs) != self.world:
            raise ValueError("Expected one tensor per rank")
        for rank, x in enumerate(xs):
            ref = xs[rank - rank % self.tp]
            if (
                x.device.index != rank
                or not x.is_cuda
                or not x.is_contiguous()
                or x.shape != ref.shape
                or x.dtype != ref.dtype
            ):
                raise ValueError(
                    "Expected matching contiguous CUDA tensors per TP group"
                )
        if self.tp > 1:
            for start in range(0, self.world, self.tp):
                group = xs[start : start + self.tp]
                if group[0].numel():
                    torch.cuda.nccl.all_reduce(
                        group,
                        streams=[torch.cuda.current_stream(x.device) for x in group],
                    )
        return xs

    def _exchange(self, transfer):
        # Use separate send streams so reciprocal copies can run concurrently.
        # A CUDA-to-CUDA copy_ runs on the source stream and inserts waits in
        # both directions with the destination's current stream. Join sends
        # before the source tensors can be reused on their original streams.
        streams = [torch.cuda.current_stream(i) for i in range(self.world)]
        for send, stream in zip(self._send, streams):
            send.wait_stream(stream)
        for rank in range(self.world):
            transfer(rank, rank)
        for shift in range(1, self.sp):
            for src, send in enumerate(self._send):
                dst = (src + shift * self.tp) % self.world
                with torch.cuda.stream(send):
                    transfer(src, dst)
        for stream, send in zip(streams, self._send):
            stream.wait_stream(send)

    def _copy(self, sources, targets):
        def transfer(src, dst):
            x = sources[src][dst // self.tp]
            if x.numel():
                targets[dst][src // self.tp].copy_(x, non_blocking=True)

        self._exchange(transfer)

    def gather_rows(self, shards):
        """Concatenate uneven row shards on each SP rank, keeping TP groups separate."""
        lengths = [len(x) for x in shards[:: self.tp]]
        total = sum(lengths)
        full = [x.new_empty((total, *x.shape[1:])) for x in shards]
        self._copy([[x] * self.sp for x in shards], [x.split(lengths) for x in full])
        return full

    def _send_peer(self, src, dst, x, y):
        # PyTorch inserts a wait on the destination current stream. Use a
        # separate receive stream so that wait doesn't serialize local FA2.
        with torch.cuda.stream(self._compute[dst]), torch.cuda.stream(self._send[src]):
            y.copy_(x, non_blocking=True)

    @contextmanager
    def peer_transfers(self, transfers):
        """Overlap peer copies with local computation on disjoint outputs."""
        if not transfers:
            yield
            return
        streams = [torch.cuda.current_stream(i) for i in range(self.world)]
        # Both the source and the destination may still be in use.
        ready = [stream.record_event() for stream in streams]
        try:
            for src, dst, x, y in transfers:
                if x.numel():
                    with torch.cuda.device(src):
                        self._send[src].wait_event(ready[src])
                        self._send[src].wait_event(ready[dst])
                        self._send_peer(src, dst, x, y)
            yield
        finally:
            # Protect both allocations from reuse, including on errors.
            done = [send.record_event() for send in self._send]
            for src, dst, _, _ in transfers:
                streams[src].wait_event(done[src])
                streams[dst].wait_event(done[src])

    def _gather_heads(self, qkvs, offsets, first, heads):
        # On larger groups, pack all destinations with one kernel per rank.
        # Bound live storage for long clips by packing one peer at a time.
        full = [q.new_empty((offsets[-1], 3, heads, 128)) for q, _, _ in qkvs]
        packed = None
        if self.world == 8 and self.sp >= 4 and 8192 <= offsets[-1] < 65536:
            packed = [
                torch.stack(
                    [
                        x.view(len(x), self.sp, self._heads, 128).transpose(0, 1)[
                            :, :, first : first + heads
                        ]
                        for x in tensors
                    ],
                    dim=2,
                )
                for tensors in qkvs
            ]

        def transfer(src, dst):
            row = offsets[src // self.tp]
            if packed is not None:
                part = packed[src][dst // self.tp]
                full[dst][row : row + len(part)].copy_(part, non_blocking=True)
                return
            col = (dst // self.tp) * self._heads + first
            parts = [x[:, col : col + heads] for x in qkvs[src]]
            target = full[dst][row : row + parts[0].shape[0]]
            if src == dst:
                torch.stack(parts, dim=1, out=target)
            else:
                target.copy_(torch.stack(parts, dim=1), non_blocking=True)

        self._exchange(transfer)
        return [x.unbind(1) for x in full]

    def _scatter_rows(self, outputs, offsets):
        lengths = [stop - start for start, stop in pairwise(offsets)]
        pieces = [
            x.new_empty((self.sp, lengths[r // self.tp], *x.shape[1:]))
            for r, x in enumerate(outputs)
        ]
        self._copy([x.split(lengths) for x in outputs], [x.unbind(0) for x in pieces])
        return [x.transpose(0, 1) for x in pieces]

    def return_heads(self, outputs, targets):
        """Return each global head's queries to their original row owners."""
        return [
            x.flatten(1, 2).contiguous() for x in self._scatter_rows(outputs, targets)
        ]

    def _pipelined(
        self, sources, offsets, start, targets, groups, plan=None, *, packed=False
    ):
        # Transfer group i+1 and return group i-1 while FlashAttention runs
        # group i. Only two groups need to be live on any stream.
        streams = [torch.cuda.current_stream(i) for i in range(self.world)]
        result = []
        for rank, source in enumerate(sources):
            u = rank // self.tp
            rows = targets[u + 1] - targets[u]
            q = source[0]
            result.append(q.new_empty((rows, self.sp, self._heads, 128)))

        def finish(group):
            first, _inputs, outputs, done = group
            for stream, event in zip(streams, done):
                stream.wait_event(event)
            pieces = self._scatter_rows(outputs, targets)
            for dst, src, compute, stream in zip(
                result, pieces, self._compute, streams
            ):
                dst[:, :, first : first + src.shape[2]].copy_(src)
                # Output storage belongs to the FA stream. Don't reuse it
                # until its last peer copy has finished on the caller stream.
                compute.wait_stream(stream)

        previous = None
        first = 0
        for group, heads in enumerate(groups):
            if packed:
                inputs = self._gather_packed(sources, offsets, group, heads)
            else:
                inputs = self._gather_heads(sources, offsets, first, heads)
            outputs, done = [], []
            for stream, compute, (q, k, v) in zip(streams, self._compute, inputs):
                compute.wait_stream(stream)
                with torch.cuda.stream(compute):
                    if plan is not None:
                        outputs.append(plan(q, k, v))
                    else:
                        out = flash_attn_func(
                            q[None, start:], k[None], v[None], causal=False
                        )
                        outputs.append(out[0])
                done.append(compute.record_event())
            if previous is not None:
                finish(previous)
            # Keep the input storage alive until the FA completion event.
            previous = first, inputs, outputs, done
            first += heads
        finish(previous)
        return [x.flatten(1, 2) for x in result]

    def attend(self, qkvs, query_start=0, *, algorithm="ulysses", plan=None):
        """Attend a global query suffix to all KV rows, returning local row shards.

        Each rank supplies three [rows, 56 / tp, 128] BF16 tensors. Sequence
        shards may differ in length and a rank can have no remaining queries.
        """
        if len(qkvs) != self.world:
            raise ValueError("Expected one QKV triple per rank")
        if algorithm not in ("ulysses", "kv", "ring", "usp"):
            raise ValueError(f"Unknown H3 QKV exchange: {algorithm}")
        if algorithm == "usp" and (self.tp, self.sp) != (1, 4):
            raise ValueError("H3 USP requires TP=1 and SP=4")
        lengths = [q.shape[0] for q, _, _ in qkvs[:: self.tp]]
        offsets = list(accumulate(lengths, initial=0))
        if not 0 <= query_start <= offsets[-1]:
            raise ValueError("query_start outside the packed sequence")
        for rank, tensors in enumerate(qkvs):
            shape = (lengths[rank // self.tp], 56 // self.tp, 128)
            if len(tensors) != 3 or any(
                not x.is_cuda
                or x.device.index != rank
                or x.shape != shape
                or x.dtype != torch.bfloat16
                for x in tensors
            ):
                raise ValueError(
                    "Expected matching BF16 H3 QKV shards in CUDA rank order"
                )
        if query_start == offsets[-1]:
            return [q.new_empty((0, *q.shape[1:])) for q, _, _ in qkvs]
        if algorithm == "usp":
            from .parallel_usp import usp_attention

            return usp_attention(self, qkvs, offsets, query_start)
        if algorithm != "ulysses" and self.sp > 1:
            # All K/V rows are needed, even from ranks that own no queries
            # after clipping the final layer to the target suffix.
            queries = [
                q[max(0, query_start - offsets[r // self.tp]) :]
                for r, (q, _, _) in enumerate(qkvs)
            ]
            if algorithm == "ring":
                from .parallel_ring import ring_attention

                return ring_attention(self, queries, qkvs, lengths)
            full = self.gather_rows([torch.stack((k, v), 1) for _, k, v in qkvs])
            outputs = []
            for rank, (q, kv) in enumerate(zip(queries, full)):
                with torch.cuda.device(rank):
                    k, v = kv.unbind(1)
                    outputs.append(
                        flash_attn_func(q[None], k[None], v[None])[0] if len(q) else q
                    )
            return outputs
        targets = [max(0, i - query_start) for i in offsets]
        if self.sp > 1:
            if plan is not None and plan.groups and not query_start:
                return self._pipelined(qkvs, offsets, 0, targets, plan.groups, plan)
            groups = self._head_groups(offsets[-1], query_start)
            if len(groups) > 1:
                return self._pipelined(qkvs, offsets, query_start, targets, groups)
        inputs = (
            self._gather_heads(qkvs, offsets, 0, self._heads) if self.sp > 1 else qkvs
        )
        outputs = []
        for rank, (q, k, v) in enumerate(inputs):
            with torch.cuda.device(rank):
                out = flash_attn_func(
                    q[None, query_start:], k[None], v[None], causal=False
                )
                outputs.append(out[0])
        if self.sp == 1:
            return outputs
        del inputs, q, k, v
        return self.return_heads(outputs, targets)
