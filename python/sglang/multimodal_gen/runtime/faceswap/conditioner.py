# SPDX-License-Identifier: Apache-2.0
"""Overlap host copies and H2D for the pageable H3 Qwen3-VL conditioner."""

import torch
from lightx2v.common.offload.event_manager import EventSlotWeightAsyncStreamManager


class _StagedLayers(EventSlotWeightAsyncStreamManager):
    def __init__(self, backbone):
        super().__init__("block")
        self.init_cuda_buffer(blocks_cuda_buffer=backbone.offload_cuda_buffers)
        # Preserve transposed linear views. Native RMSNorm also carries tiny
        # device-side constants, which must stay on the device.
        example = backbone.layers[0].state_dict()
        self.buffers = [
            [
                torch.empty_like(t, pin_memory=True) if t.device.type == "cpu" else None
                for t in example.values()
            ]
            for _ in range(self.slot_count)
        ]
        self.copied = [torch.cuda.Event() for _ in self.buffers]

    def copy_block_to_buffer(
        self, target_buffer, block_idx, blocks, adapter_block_idx=None
    ):
        # Device-slot protection belongs to the parent manager. CPU writes
        # must also wait until DMA has finished reading this host buffer.
        slot = block_idx % self.slot_count
        state = blocks[block_idx].state_dict()
        self.copied[slot].synchronize()
        for (name, src), buf in zip(state.items(), self.buffers[slot], strict=True):
            if buf is None:
                continue
            if (
                src.shape != buf.shape
                or src.dtype != buf.dtype
                or src.stride() != buf.stride()
                or src.device != buf.device
            ):
                raise ValueError(f"Unexpected Qwen3-VL weight layout for {name}")
            state[name] = buf.copy_(src)
        target_buffer.load_state_dict(state, block_idx, adapter_block_idx)
        self.copied[slot].record(self.cuda_load_stream)


def stage_layers(encoder):
    backbone = encoder.text_encoder
    if (
        not encoder.block_offload
        or encoder.tensor_parallel
        or encoder.release_block_offload_buffers
        or encoder.config.get("text_encoder_host_pinned", True)
        or encoder.config.get("text_encoder_quantized")
        or type(backbone.offload_manager) is not EventSlotWeightAsyncStreamManager
    ):
        raise ValueError("Expected single-device pageable Qwen3-VL block offload")
    manager = _StagedLayers(backbone)
    backbone.offload_manager = manager
    return sum(t.nbytes for group in manager.buffers for t in group if t is not None)
