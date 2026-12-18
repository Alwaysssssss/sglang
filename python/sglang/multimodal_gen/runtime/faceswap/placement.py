# SPDX-License-Identifier: Apache-2.0
"""Split H3 parameter storage by submodule while retaining both DMA slots."""

from contextlib import contextmanager
from functools import partial

import torch
from lightx2v.common.offload.event_manager import EventSlotWeightAsyncStreamManager


class _ProjectionOffload(EventSlotWeightAsyncStreamManager):
    def _place(self, blocks, group, layers, attrs):
        """Change ownership only after every weight and bias has arrived."""
        projections = []
        sizes = set()
        for block in blocks:
            size = 0
            for layer in layers(block):
                if (
                    block._parameters
                    or tuple(a for _, a, _ in layer.base_attrs) != attrs
                ):
                    raise ValueError(f"Unexpected H3 {group} projection structure")
                for attr in attrs:
                    source = getattr(layer, f"pin_{attr}", None)
                    if (
                        source is None
                        or source.dtype != torch.bfloat16
                        or not source.is_pinned()
                    ):
                        raise ValueError(f"Expected pinned BF16 H3 {group} {attr}")
                    projections.append((layer, attr, source))
                    size += source.nbytes
            sizes.add(size)
        if len(sizes) != 1 or self.contiguous_transfer is not None:
            raise ValueError("Expected uniform, individually streamed H3 blocks")

        # Finish all transfers before changing any source used by the independent
        # compute stream. Keep the checkpoint's transposed views for torch.mm.
        size = sizes.pop()
        available = (
            torch.cuda.mem_get_info()[0]
            + torch.cuda.memory_reserved()
            - torch.cuda.memory_allocated()
        )
        if size * len(blocks) > available:
            return 0
        try:
            weights = [t.cuda(non_blocking=True) for _, _, t in projections]
        except torch.cuda.OutOfMemoryError:
            # A concurrent allocation can invalidate the estimate. No source or
            # device slot has been changed, so streaming remains safe.
            return 0
        torch.cuda.current_stream().synchronize()
        for (layer, attr, _), weight in zip(projections, weights, strict=True):
            setattr(layer, attr, weight)
            setattr(layer, f"pin_{attr}", None)
        self.group = group
        for slot in self.cuda_buffers:
            slot.add_module(group, getattr(blocks[0], group))
        return size

    def copy_block_to_buffer(
        self, target_buffer, block_idx, blocks, adapter_block_idx=None
    ):
        source = blocks[block_idx]
        # The event manager calls this only after the previous reader has
        # submitted all its kernels. Device parameters remain immutable.
        target_buffer.add_module(self.group, getattr(source, self.group))
        state = source.state_dict()
        for name, module in target_buffer._modules.items():
            if name != self.group:
                module.load_state_dict(state, block_idx, adapter_block_idx)


class FeedForwardOffload(_ProjectionOffload):
    def place_ffn(self, blocks):
        return self._place(
            blocks, "ff", lambda b: (b.ff.in_proj, b.ff.out_proj), ("weight",)
        )


@contextmanager
def adaptive_ffn(runner):
    """Select FFN placement for this denoise only, before either stream starts."""
    from .offload import ffn_policy, resident_count

    model = runner.model
    tr = model.transformer_infer
    rows = runner.denoise_stats["rows"]
    mode = ffn_policy(rows)
    stats = runner.denoise_stats["adaptive_ffn"] = {
        "mode": "stream",
        "staged_bytes": 0,
        "tiled_calls": 0,
    }
    if mode == "stream_tiled" and runner.execution_stats.get("exact_swiglu"):
        from .swiglu import tiled_ff

        # Release idle segments from the encoders or a previous untiled shape
        # once, outside the 29 steps. The compute stream needs different sizes.
        free = torch.cuda.mem_get_info()[0]
        stats["free_before_staging"] = free
        if free < (5 << 30) + rows * (128 << 10):
            torch.cuda.empty_cache()
            stats["free_after_reclaim"] = torch.cuda.mem_get_info()[0]
        original = tr._ff
        stats["mode"] = "stream_tiled"
        tr._ff = partial(tiled_ff, original, stats)
        try:
            yield
        finally:
            tr._ff = original
            if not stats["tiled_calls"]:
                stats["mode"] = "stream"
                stats.setdefault("fallback", "unsupported_input")
        return
    if mode != "staged":
        if mode == "stream_tiled":
            stats["fallback"] = "swiglu_unavailable"
        yield
        return

    # Retain the host views and both original FFN buffers for the next request.
    # They can be rebound by place_ffn and by each subsequent slot rotation.
    blocks = model.transformer_weights.blocks
    previous = tr.offload_manager
    sources = [
        (p, p.pin_weight, getattr(p, "weight", None))
        for b in blocks
        for p in (b.ff.in_proj, b.ff.out_proj)
    ]
    needed = sum(source.nbytes for _, source, _ in sources)
    free = torch.cuda.mem_get_info()[0]
    if not resident_count(1, free, needed, rows):
        # The encoders (or a previous large request) can leave GiBs of unused
        # segments on other streams. Check actual free space after reclamation.
        torch.cuda.empty_cache()
        free = torch.cuda.mem_get_info()[0]
    stats["free_before_staging"] = free
    if not resident_count(1, free, needed, rows):
        stats["fallback"] = "headroom"
        yield
        return
    slots = [(slot, slot.ff) for slot in previous.cuda_buffers]
    manager = FeedForwardOffload(
        "block",
        load_stream=previous.cuda_load_stream,
        compute_stream=previous.compute_stream,
    )
    manager.init_cuda_buffer(previous.cuda_buffers)
    try:
        size = manager.place_ffn(blocks)
        if size:
            tr.offload_manager = manager
            stats.update(mode="staged", staged_bytes=size * len(blocks))
            runner.denoise_stats["streamed_bytes_per_step"] -= stats["staged_bytes"]
        else:
            stats["fallback"] = "allocation"
        yield
    finally:
        # run_blocks joins the compute stream back to the calling stream.
        tr.offload_manager = previous
        for slot, ff in slots:
            slot.add_module("ff", ff)
        for p, source, weight in sources:
            p.pin_weight, p.weight = source, weight


class AdaLNOffload(_ProjectionOffload):
    def place_adaln(self, blocks):
        return self._place(blocks, "adaln", lambda b: (b.adaln,), ("weight", "bias"))


class SplitPrefetch(EventSlotWeightAsyncStreamManager):
    """Keep the two slots and signal each group at its first point of use."""

    def __init__(self, previous, *, gpu_ffn, gpu_adaln=False):
        super().__init__(
            "block",
            load_stream=previous.cuda_load_stream,
            compute_stream=previous.compute_stream,
        )
        self.init_cuda_buffer(previous.cuda_buffers)
        names = {"adaln", "norm1", "norm2", "attn", "ff"}
        if (
            previous.contiguous_transfer is not None
            or len(self.cuda_buffers) != self.slot_count
            or any(
                b._parameters or b._modules.keys() != names for b in self.cuda_buffers
            )
        ):
            raise ValueError("Expected two individual H3 ref2av block buffers")
        self._slot = {id(buffer): i for i, buffer in enumerate(self.cuda_buffers)}
        self._gpu_adaln = gpu_adaln
        self._early = [torch.cuda.Event() for _ in self.cuda_buffers]
        self._attention = (
            None if gpu_ffn else [torch.cuda.Event() for _ in self.cuda_buffers]
        )

    def copy_block_to_buffer(
        self, target_buffer, block_idx, blocks, adapter_block_idx=None
    ):
        slot = self._slot[id(target_buffer)]
        source = blocks[block_idx]
        state = source.state_dict()
        if self._gpu_adaln:
            target_buffer.add_module("adaln", source.adaln)
        else:
            target_buffer.adaln.load_state_dict(state, block_idx, adapter_block_idx)
        for module in (target_buffer.norm1, target_buffer.norm2):
            module.load_state_dict(state, block_idx, adapter_block_idx)
        self._early[slot].record(self.cuda_load_stream)
        target_buffer.attn.load_state_dict(state, block_idx, adapter_block_idx)
        if self._attention is None:
            target_buffer.add_module("ff", source.ff)
        else:
            self._attention[slot].record(self.cuda_load_stream)
            target_buffer.ff.load_state_dict(state, block_idx, adapter_block_idx)

    def wait_ready(self, slot_idx, stream=None):
        # run_blocks enters infer_block here. Defer the parent's full-slot
        # fence until the final consumer, so record_free still checks it.
        self._validate_slot(slot_idx)
        if not self._slot_pending[slot_idx]:
            raise RuntimeError(f"Offload slot {slot_idx} has not been prefetched")
        stream = self.compute_stream if stream is None else stream
        stream.wait_event(self._early[slot_idx])
        return self.cuda_buffers[slot_idx]

    def wait_attention(self, weights):
        slot = self._slot[id(weights)]
        if self._attention is None:
            super().wait_ready(slot)
        else:
            self.compute_stream.wait_event(self._attention[slot])

    def wait_ffn(self, weights):
        if self._attention is not None:
            super().wait_ready(self._slot[id(weights)])
