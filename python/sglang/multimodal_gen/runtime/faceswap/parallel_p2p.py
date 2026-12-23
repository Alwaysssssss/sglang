# SPDX-License-Identifier: Apache-2.0
"""Batched peer copies for single-process H3 sequence parallelism on CUDA 12."""

import ctypes
from itertools import accumulate

import torch

from .parallel_exchange import Exchange


def _load_peer_copy():
    # The CUDA runtime receives pointers to contiguous, non-overlapping
    # slices only. Keep the binding local to the explicitly selected backend.
    copy = ctypes.CDLL("libcudart.so.12").cudaMemcpyPeerAsync
    copy.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_size_t,
        ctypes.c_void_p,
    ]
    copy.restype = ctypes.c_int
    return copy


class P2PExchange(Exchange):
    """Use a dedicated send stream per GPU for contiguous peer transfers."""

    def __init__(self, tp, sp):
        if tp != 1 or sp not in (2, 4, 8):
            raise ValueError("H3 P2P transport requires pure SP2, SP4 or SP8")
        super().__init__(tp, sp)
        for src in range(sp):
            for dst in range(sp):
                if src != dst and not torch.cuda.can_device_access_peer(src, dst):
                    raise RuntimeError(
                        f"CUDA peer access unavailable for {src} -> {dst}. "
                        "Use --dit-sp-transport torch."
                    )
        self._copy_peer = _load_peer_copy()
        self._initialize_peer_access()

    def _initialize_peer_access(self):
        # can_device_access_peer reports hardware capability only. On a fresh
        # worker, PyTorch has not necessarily enabled access between nonzero
        # ranks. Touch each directed pair through the allocator once, before
        # the raw CUDA copies, so P2P doesn't depend on a prior torch run.
        sources = [torch.zeros(1, device=i, dtype=torch.uint8) for i in range(self.sp)]
        for dst in range(self.sp):
            target = torch.empty_like(sources[dst])
            for src, source in enumerate(sources):
                if src != dst:
                    target.copy_(source, non_blocking=True)

    def _group_heads(self, rows, query_start):
        # L40S SP8: 3+3+1 overlaps full-query FA2 with peer copies at
        # 33,739 rows. At 127,711 rows a single head already hides the
        # transfer and keeps peak staging memory lower on every device.
        if self.sp == 8:
            if 32768 <= rows < 65536 and not query_start:
                return 3
            if rows >= 114688:
                return 1
        if 32768 <= rows < 65536 and self.sp >= 4:
            return 4
        return super()._group_heads(rows, query_start)

    def _send_peer(self, src, dst, x, y):
        if not (
            x.is_contiguous()
            and y.is_contiguous()
            and x.shape == y.shape
            and x.dtype == y.dtype == torch.bfloat16
            and x.device.index == src
            and y.device.index == dst
        ):
            raise ValueError("Incompatible H3 peer buffers")
        status = self._copy_peer(
            y.data_ptr(), dst, x.data_ptr(), src, x.nbytes, self._send[src].cuda_stream
        )
        if status:
            raise RuntimeError(
                f"H3 cudaMemcpyPeerAsync {src} -> {dst} failed with status {status}"
            )

    def _copy(self, sources, targets):
        # Per-peer torch.copy_ creates a pair of stream dependencies for
        # every send. Instead fence the entire group once at each end. A
        # destination may reuse storage previously used on its caller stream.
        streams = [torch.cuda.current_stream(i) for i in range(self.sp)]
        ready = [stream.record_event() for stream in streams]
        for send in self._send:
            for event in ready:
                send.wait_event(event)
        for rank in range(self.sp):
            targets[rank][rank].copy_(sources[rank][rank])

        try:
            for src in range(self.sp):
                with torch.cuda.device(src):
                    for shift in range(1, self.sp):
                        dst = (src + shift) % self.sp
                        x, y = sources[src][dst], targets[dst][src]
                        if not x.numel():
                            continue
                        self._send_peer(src, dst, x, y)
        finally:
            # Sources and destinations are allocated on the caller streams.
            # Join before either allocation can be released, even on errors.
            done = [send.record_event() for send in self._send]
            for stream in streams:
                for event in done:
                    stream.wait_event(event)

    def _gather_heads(self, qkvs, offsets, first, heads):
        lengths = [len(q) for q, _, _ in qkvs]
        full = [q.new_empty((offsets[-1], 3, heads, 128)) for q, _, _ in qkvs]
        # [destination, local rows, QKV, group heads, head dim].
        sends = [
            torch.stack(
                [
                    x.unflatten(1, (self.sp, self._heads)).transpose(0, 1)[
                        :, :, first : first + heads
                    ]
                    for x in qkv
                ],
                dim=2,
            )
            for qkv in qkvs
        ]
        self._copy([x.unbind(0) for x in sends], [x.split(lengths) for x in full])
        return [x.unbind(1) for x in full]

    def _gather_packed(self, sources, offsets, group, heads):
        lengths = [x[0].size(1) for x in sources]
        full = [x[0].new_empty((offsets[-1], 3, heads, 128)) for x in sources]
        sends = [x[group].unbind(0) for x in sources]
        self._copy(sends, [x.split(lengths) for x in full])
        return [x.unbind(1) for x in full]

    def attend_packed(self, sources, plan):
        """Each source supplies one view per transfer in global head order."""
        groups = plan.groups
        if (
            len(sources) != self.sp
            or not groups
            or sum(groups) != self._heads
            or any(len(parts) != len(groups) for parts in sources)
            or any(
                x.ndim != 5
                or x.shape != (self.sp, parts[0].size(1), 3, heads, 128)
                or x.device.index != rank
                or not x.is_cuda
                or x.dtype != torch.bfloat16
                or not x[0].is_contiguous()
                for rank, parts in enumerate(sources)
                for x, heads in zip(parts, groups, strict=True)
            )
        ):
            raise ValueError("Expected contiguous BF16 packed Ulysses groups")
        offsets = list(accumulate((x[0].size(1) for x in sources), initial=0))
        return self._pipelined(sources, offsets, 0, offsets, groups, plan, packed=True)
