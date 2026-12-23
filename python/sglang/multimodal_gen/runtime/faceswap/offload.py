# SPDX-License-Identifier: Apache-2.0
"""Single-worker execution options for the image's immutable H3 ref2av model."""

import logging
from contextlib import nullcontext
from importlib import import_module

logger = logging.getLogger(__name__)


def ffn_policy(rows):
    """L40S heuristics for the actual packed shape, before checking free memory."""
    if rows <= 16384:
        return "staged"
    if rows >= 98304:
        return "stream_tiled"
    return "stream"


def _event_manager(model, *, gpu_ffn=False, gpu_adaln=False):
    import torch
    from lightx2v.common.offload.resident import ResidentBlocks

    # This happens *after* init_modules has materialized static LoRA. Native
    # construction checks the pre-merge configuration and only admits fl2av.
    config = model.config
    tr = model.transformer_infer
    if (
        config.get("model_cls") != "minimax_h3"
        or config.get("model_variant") != "ref2av"
        or not model.block_offload
        or not config.get("cpu_offload")
        or config.get("offload_granularity", "block") != "block"
        or tr.infer_dtype != torch.bfloat16
        or config.get("feature_caching", "NoCaching") != "NoCaching"
        or any(
            config.get(k)
            for k in (
                "lora_dynamic_apply",
                "use_compile",
                "dit_quantized",
                "dit_disk_streaming",
                "dit_release_block_offload_buffers",
                "use_fused_qkv",
                "lazy_load",
                "shared_cpu_weights",
                "adapter_model_path",
                "enable_cuda_graph",
                "cfg_parallel",
                "pipefusion_parallel",
                "parallel",
                "tensor_parallel",
                "seq_parallel",
                "changing_resolution",
                "enable_cfg",
            )
        )
    ):
        raise ValueError("Event offload requires fixed, single-GPU BF16 H3 ref2av")
    sizes = set()
    for block in model.transformer_weights.blocks:
        size = 0
        for _, leaf in block.named_weight_leaves():
            if getattr(leaf, "has_lora_branch", False) or getattr(
                leaf, "has_diff", False
            ):
                raise ValueError("Expected merged LoRA weights before offload")
            for _, attr, _ in getattr(leaf, "base_attrs", ()):
                t = getattr(leaf, f"pin_{attr}", None)
                if t is None or t.device.type != "cpu" or t.dtype != torch.bfloat16:
                    raise ValueError("Missing source BF16 block weights")
                size += t.nbytes
        sizes.add(size)
    if len(sizes) != 1 or not size:
        raise ValueError("Expected uniform H3 transformer blocks")
    # Reuse the image's two existing device buffers, with ready/free events
    # protecting each slot. No device-to-host synchronization per layer.
    tr.resident_blocks = ResidentBlocks(0)
    if gpu_adaln:
        from .placement import AdaLNOffload

        tr.offload_manager = AdaLNOffload("block")
    elif gpu_ffn:
        from .placement import FeedForwardOffload

        tr.offload_manager = FeedForwardOffload("block")
    else:
        tr.offload_manager = tr.create_offload_manager()
    model._init_offload_manager()
    return size


def _install_optional(model, module, **kwargs):
    # An image may lack Triton or one of the required LightX2V implementations.
    # Only guard imports here. Never swallow a failure after changing the model.
    try:
        kernels = import_module(f".{module}", __package__)
    except ImportError as exc:
        logger.warning("Using native H3 %s: %s", module, exc)
        return False
    return getattr(kernels, f"install_{module}")(model, **kwargs)


def configure_execution(model, options):
    stats = dict(options)
    gpu_ffn = options.get("gpu_ffn", False)
    gpu_adaln = options.get("gpu_adaln", False)
    adaptive = options.get("adaptive_ffn", False)
    if sum(map(bool, (adaptive, gpu_adaln, gpu_ffn))) > 1:
        raise ValueError("Select one H3 projection group for CUDA placement")
    if adaptive and (
        not options.get("exact_swiglu")
        or options.get("bf16_gemm")
        or options.get("split_prefetch")
    ):
        raise ValueError("Adaptive FFN requires unmodified BF16 projections and SwiGLU")
    if (adaptive or gpu_adaln or options.get("bf16_gemm")) and (
        not options.get("event_offload")
        or not options.get("no_cache")
        or any(
            options.get(k)
            for k in (
                "resident_blocks",
                "contiguous_blocks",
                "fp8_projections",
                "sage_attention",
                "reuse_invariants",
            )
        )
    ):
        raise ValueError(
            "H3 projection options require individual BF16 event transfers without caching"
        )
    if options.get("event_offload"):
        stats["block_bytes"] = _event_manager(
            model, gpu_ffn=gpu_ffn, gpu_adaln=gpu_adaln
        )
        if gpu_ffn or gpu_adaln:
            blocks = model.transformer_weights.blocks
            tr = model.transformer_infer
            key = "gpu_adaln" if gpu_adaln else "gpu_ffn"
            manager = tr.offload_manager
            size = (
                manager.place_adaln(blocks) if gpu_adaln else manager.place_ffn(blocks)
            )
            if not size:
                import torch

                logger.warning(
                    "Insufficient CUDA memory for %s, streaming all projections", key
                )
                torch.cuda.empty_cache()
                tr.offload_manager = tr.create_offload_manager()
                model._init_offload_manager()
                stats[key] = False
            stats[f"{key}_bytes"] = size * len(blocks)
            stats["block_bytes"] -= size
    if options.get("contiguous_blocks"):
        from .contiguous import install_contiguous

        stats["packing"] = install_contiguous(model)
    if options.get("no_cache") or options.get("reuse_invariants"):
        model._faceswap_last_block = options.get("target_only_last_block", False)
        model._faceswap_target_output = bool(options.get("target_output"))
    if options.get("reuse_invariants"):
        from .invariants import install_invariants

        stats["reuse_invariants"] = install_invariants(model)
        if options.get("static_attention"):
            stats["static_attention"] = bool(
                stats["reuse_invariants"]
                and _install_optional(model, "static_attention")
            )
        if options.get("sm89_attention"):
            stats["sm89_attention"] = _install_optional(
                model,
                "sm89_attention",
                wide_kv=options.get("sm89_wide_kv", 0),
                static=options.get("sm89_static", False),
                variant=options.get("sm89_variant", "base"),
            )
    if options.get("exact_rope"):
        stats["exact_rope"] = _install_optional(model, "rotary")
    if options.get("exact_modulation"):
        stats["exact_modulation"] = _install_optional(
            model,
            "modulation",
            block_norm=options.get("exact_block_norm", False),
            fuse=options.get("fused_norm", False),
        )
    if options.get("split_prefetch"):
        # Only the verified modulation implementation waits at both consumers.
        stats["split_prefetch"] = bool(
            stats.get("exact_modulation")
            and stats.get("event_offload")
            and stats.get("no_cache")
            and not stats.get("contiguous_blocks")
            and not stats.get("resident_blocks")
        )
        if stats["split_prefetch"]:
            from .placement import SplitPrefetch

            tr = model.transformer_infer
            tr.offload_manager = SplitPrefetch(
                tr.offload_manager,
                gpu_ffn=stats.get("gpu_ffn", False),
                gpu_adaln=stats.get("gpu_adaln", False),
            )
            tr._faceswap_prefetch = tr.offload_manager
        else:
            logger.warning("Keeping whole-block H3 transfer fences")
    if options.get("exact_block_norm"):
        stats["exact_block_norm"] = getattr(
            model.transformer_infer, "_faceswap_norm", False
        )
    if options.get("fused_norm"):
        stats["fused_norm"] = (
            getattr(model.transformer_infer, "_faceswap_fused_norm", None) is not None
        )
        if options.get("relaxed_norm"):
            from functools import partial

            from . import fused_norm

            stats["relaxed_norm"] = False
            if stats["fused_norm"]:
                try:
                    fused_norm._check(relaxed=True)
                except Exception as exc:  # noqa: BLE001 - optional Triton probe
                    logger.warning("Keeping original RMSNorm. %s", exc)
                else:
                    model.transformer_infer._faceswap_fused_norm = partial(
                        fused_norm.try_norm, relaxed=True
                    )
                    stats["relaxed_norm"] = True
    if options.get("operator_fusion"):
        model._faceswap_cross_block = bool(
            stats.get("fused_norm")
            and stats.get("event_offload")
            and stats.get("reuse_invariants")
        )
        stats["cross_block"] = model._faceswap_cross_block
    if options.get("exact_qk_norm"):
        stats["exact_qk_norm"] = _install_optional(model, "qk_norm")
    if options.get("exact_qk_rope"):
        stats["exact_qk_rope"] = bool(
            stats.get("exact_rope")
            and stats.get("exact_qk_norm")
            and _install_optional(
                model,
                "qk_rope",
                inplace=options.get("inplace_qk", False),
                relaxed=stats.get("relaxed_norm", False),
                head_major=bool(
                    stats.get("sm89_attention")
                    and options.get("sm89_variant") == "head_major"
                ),
            )
        )
        if options.get("inplace_qk"):
            stats["inplace_qk"] = stats["exact_qk_rope"] and getattr(
                model.transformer_infer.qkv_norm_rope, "inplace", False
            )
    if options.get("qkv_bmm"):
        stats["qkv_bmm"] = bool(
            stats.get("inplace_qk")
            and stats.get("reuse_invariants")
            and stats.get("event_offload")
            and not stats.get("contiguous_blocks")
            and _install_optional(model, "qkv_bmm")
        )
    if options.get("exact_swiglu"):
        stats["exact_swiglu"] = _install_optional(
            model, "swiglu", online=options.get("no_cache", False)
        )
    if options.get("sage_attention"):
        if not stats.get("reuse_invariants"):
            raise ValueError(
                "SageAttention requires the single-device H3 attention path"
            )
        mode = options["sage_attention"]
        if mode == "fp8":
            from sageattention import sageattn_qk_int8_pv_fp8_cuda as kernel

            accum = "fp32+fp32"
        elif mode in ("mixed", "fp32"):
            from sageattention import sageattn_qk_int8_pv_fp16_cuda as kernel

            accum = "fp16+fp32" if mode == "mixed" else "fp32"
        else:
            raise ValueError("Unknown SageAttention mode")
        if mode == "fp8" and options.get("operator_fusion"):
            from .sage_v import install as install_v

            packed_kernel = install_v(kernel)
            stats["fused_sage_v"] = packed_kernel is not kernel
            kernel = packed_kernel
        model._faceswap_sage = kernel
        model._faceswap_pv_accum = accum
    if options.get("fp8_projections"):
        from .fp8 import fuse_peaks, install

        stats["fp8_pack"] = install(model, options["fp8_projections"])
        stats["block_bytes"] -= stats["fp8_pack"]["saved_bytes_per_block"]
        if options.get("operator_fusion"):
            stats["fused_fp8_peaks"] = fuse_peaks(model, stats)
    return stats


def resident_count(limit, free_bytes, block_bytes, rows):
    # Reserve activation and allocator headroom. The number of rows reflects
    # the actual packed video, audio and text, not just the input frame count.
    headroom = (5 << 30) + rows * (256 << 10)
    return max(0, min(limit, (free_bytes - headroom) // block_bytes))


def long_ffn_scope(runner):
    """Use one request-scoped long FFN implementation after SwiGLU verification."""
    epilogue = runner.execution.get("ffn_epilogue")
    if not runner.execution_stats.get("exact_swiglu"):
        runner.denoise_stats["ffn_epilogue" if epilogue else "ffn_tiling"] = {
            "fallback": "swiglu_unavailable"
        }
        return nullcontext()
    if epilogue:
        from .swiglu_epilogue import epilogue_scope

        return epilogue_scope(runner)
    from .swiglu import tiled_ffn_scope

    return tiled_ffn_scope(runner, runner.execution["ffn_tile_rows"])


def prepare_residency(runner):
    """Keep selected weights across the 29 steps. H3 releases before VAE decode."""
    if not runner.execution.get("event_offload"):
        return {}
    import torch
    from lightx2v.common.offload.resident import ResidentBlocks

    blocks = runner.model.transformer_weights.blocks
    tr = runner.model.transformer_infer
    rows = runner.scheduler.layout.sequence_length
    size = runner.execution_stats["block_bytes"]
    requested = runner.execution["resident_blocks"]
    count = resident_count(
        min(len(blocks), requested), torch.cuda.mem_get_info()[0], size, rows
    )
    tr.resident_blocks = ResidentBlocks(count)
    try:
        tr.resident_blocks.prepare(blocks)
        if count and runner.execution_stats.get("qkv_bmm"):
            from .qkv_bmm import pack_resident, supports_rows

            if supports_rows(rows):
                pack_resident(blocks, tr.resident_blocks.indices)
    except torch.cuda.OutOfMemoryError:
        # Also restore CPU attributes on a failure during optional repacking.
        tr.resident_blocks.release()
        logger.warning("Not enough memory for %d resident blocks, streaming all", count)
        torch.cuda.empty_cache()
        count = 0
        tr.resident_blocks = ResidentBlocks(0)
    return {
        "resident_blocks": count,
        "rows": rows,
        "streamed_bytes_per_step": (len(blocks) - count) * size,
    }
