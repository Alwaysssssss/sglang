# SPDX-License-Identifier: Apache-2.0
"""Materialize each H3 tensor once, before the in-place static LoRA merge."""

from time import perf_counter


def _pin_weights(weights):
    from lightx2v.common.offload.shared_weight_map import PinnedWeightViewMap

    # safe_open returns file-backed CPU views. Avoid dirtying their pages and
    # then making a second copy at operator construction. Each operator retains
    # its Torch-owned allocation (or its transposed view) after the map dies.
    if not weights or any(t.device.type != "cpu" for t in weights.values()):
        raise ValueError("Expected CPU H3 checkpoint tensors before LoRA merge")
    pinned = {name: t.pin_memory() for name, t in weights.items()}
    return PinnedWeightViewMap(shared=pinned, owner=pinned)


def load_pinned(config, device):
    from lightx2v.models.networks.minimax_h3.lora import MiniMaxH3LoraAdapter
    from lightx2v.models.networks.minimax_h3.model import MiniMaxH3Model

    if (
        config.get("model_variant") != "ref2av"
        or not config.get("lora_configs")
        or not config.get("cpu_offload")
        or config.get("offload_granularity") != "block"
        or any(
            config.get(k)
            for k in (
                "lora_dynamic_apply",
                "dit_quantized",
                "lazy_load",
                "parallel",
                "shared_cpu_weights",
                "cpu_offload_numa",
                "cpu_offload_block_contiguous",
            )
        )
    ):
        raise ValueError("Pinned merge requires static, block-offloaded H3 FaceSwap")
    model = MiniMaxH3Model(
        model_path=config["model_path"], config=config, device=device
    )
    start = perf_counter()
    weights = _pin_weights(model.original_weight_dict)
    model.original_weight_dict = weights
    ready = perf_counter()
    # Preserve the image's key and alpha validation, GEMM, dtype and add_ order.
    pairs = MiniMaxH3LoraAdapter(model).apply_lora(config["lora_configs"])
    if weights.consumed_shared_keys != set(weights):
        raise RuntimeError("Not all pinned H3 weights were adopted by the operators")
    model.pin_stats = {
        "tensors": len(weights),
        "bytes": sum(t.nbytes for t in weights.values()),
        "pairs": pairs,
        "pin_s": ready - start,
        "merge_and_apply_s": perf_counter() - ready,
    }
    return model
