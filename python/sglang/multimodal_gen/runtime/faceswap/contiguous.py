# SPDX-License-Identifier: Apache-2.0
"""Repack immutable, already merged H3 blocks into LightX2V's native layout."""

from time import perf_counter


def _merged_sources(group):
    """Recover checkpoint-shaped views of the final weights, without remerging."""
    import torch

    sources = {}
    for block in group.blocks:
        for path, leaf in block.named_weight_leaves():
            if getattr(leaf, "has_lora_branch", False) or getattr(
                leaf, "has_diff", False
            ):
                raise ValueError(f"Unmerged adapter on {path}")
            for name, attr, transpose in getattr(leaf, "base_attrs", ()):
                tensor = getattr(leaf, f"pin_{attr}", None)
                if (
                    tensor is None
                    or tensor.device.type != "cpu"
                    or tensor.dtype != torch.bfloat16
                    or getattr(leaf, attr, None) is not None
                    or name in sources
                ):
                    raise ValueError(
                        f"Expected a unique inactive BF16 CPU weight: {name}"
                    )
                source = tensor.t() if transpose else tensor
                if not source.is_contiguous():
                    raise ValueError(f"Unsupported H3 weight strides: {name}")
                sources[name] = source
    return sources


def install_contiguous(model):
    """Run once after the static LoRA merge and final offload manager setup.

    Keep the native slot and leaf objects. Their storage changes before the
    first request. A failure during rebinding must abort worker initialization.
    """
    import torch
    from lightx2v.common.offload.block_loader import (
        prepare_contiguous_group,
        validate_contiguous_config,
    )
    from lightx2v.utils.envs import GET_DTYPE

    start = perf_counter()
    config = model.config
    if (
        config.get("model_cls") != "minimax_h3"
        or config.get("model_variant") != "ref2av"
        or GET_DTYPE() != torch.bfloat16
        or any(
            config.get(key)
            for key in (
                "dit_quantized",
                "dit_disk_streaming",
                "dit_release_block_offload_buffers",
                "use_fused_qkv",
            )
        )
    ):
        raise ValueError("Expected unquantized BF16 MiniMax-H3 ref2av block offload")
    manager = model.transformer_infer.offload_manager
    group = model.transformer_weights.offload_group
    if group is None or manager.contiguous_transfer is not None:
        raise ValueError("Expected one unpacked H3 block offload group")
    # The original recipe retains lora_configs for provenance. This transfer
    # only sees materialized weights, and rejects live branches and dynamic LoRA.
    sources = _merged_sources(group)
    validate_contiguous_config(
        {**config, "cpu_offload_block_contiguous": True, "lora_configs": []}
    )
    prepare_contiguous_group(group, sources)
    # Slot plans need the original shape metadata before CPU plans consume it.
    for block in (*group.device_slots, *group.blocks):
        block.load(sources)
    if sources:
        raise ValueError("Incomplete H3 block repack")
    manager.init_contiguous_group(group)
    layout = group.blocks[0].block_buffer.layout
    return {
        "enabled": True,
        "blocks": len(group.blocks),
        "block_bytes": layout.nbytes,
        "tensors_per_block": len(layout.tensors),
        "seconds": perf_counter() - start,
    }
