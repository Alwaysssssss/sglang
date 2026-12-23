# SPDX-License-Identifier: Apache-2.0
"""Serve MiniMax-H3 guide_inv head swap with one model worker."""

import argparse
import json
import logging
import os
import shutil
import sys
import tempfile
from importlib import metadata
from pathlib import Path

from .denoising import DENOISE_PROFILES, Denoising
from .pipeline import FaceSwapEngine

_DIT_DEGREES = (1, 2, 4, 8)


def _auto_or_int(value):
    return value if value == "auto" else int(value)


def _optional_value(parser, name, **kwargs):
    """Keep the distinction between an absent value and a bare nargs=? option."""
    group = parser.add_mutually_exclusive_group()
    value = group.add_argument(name, **kwargs)
    group.add_argument(
        "--no-" + name[2:],
        dest=value.dest,
        action="store_const",
        const=None,
        help=f"Leave {name} unset",
    )


def add_deployment_args(parser):
    parser.add_argument("--faceswap-root", type=Path, default=Path("/app"))
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--qwen-path", type=Path, required=True)
    parser.add_argument("--lora", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--reference",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use the original step loop and disable all conditioning caches",
    )


def add_preload_args(parser, *, default):
    parser.add_argument(
        "--dit-tp",
        type=int,
        choices=_DIT_DEGREES,
        default=1,
        help="Split H3 attention heads and projections across GPUs in the model worker.",
    )
    parser.add_argument(
        "--dit-sp",
        type=int,
        choices=_DIT_DEGREES,
        default=1,
        help="Split H3 packed rows across GPUs. TP × SP must be 1, 2, 4 or 8.",
    )
    parser.add_argument(
        "--dit-sp-algorithm",
        choices=("ulysses", "hidden", "kv", "ring", "usp"),
        default="ulysses",
        help="H3 sequence parallelism: Ulysses, hidden-state all-gather, "
        "KV all-gather, Ring Attention, or USP (Ulysses 2 × Ring 2 on four GPUs).",
    )
    parser.add_argument(
        "--dit-sp-transport",
        choices=("torch", "p2p"),
        default="torch",
        help="Select H3 sequence-parallel transfers. p2p requires TP=1 and SP=2, 4 or 8.",
    )
    parser.add_argument(
        "--dit-sp-tuned",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use shape-selected L40S dense attention for Ulysses SP2 (torch) or SP4/SP8 (p2p).",
    )
    parser.add_argument(
        "--vae-parallel-size",
        type=_auto_or_int,
        choices=(*range(1, 9), "auto"),
        default=1,
        help="Use the first N DiT GPUs for H3 video tiles or choose by request size with auto.",
    )
    for option, help_text in (
        (
            "early-guide",
            "Encode a validated guide on VAE peers during face description.",
        ),
        (
            "prefetch-vl",
            "Precompute H3 image features and prefetch language weights during description.",
        ),
        (
            "split-vae",
            "Restore only the VAE decoder after sampling, delaying encoder setup.",
        ),
        (
            "stream-media",
            "Stream finalized decoder frames to the ordered media writer.",
        ),
    ):
        parser.add_argument(
            "--" + option,
            action=argparse.BooleanOptionalAction,
            default=False,
            help=help_text,
        )
    parser.add_argument(
        "--vl-prefetch-layers",
        type=int,
        default=8,
        help="Maximum number of H3 language layers to prefetch (0 to 50).",
    )
    parser.add_argument(
        "--vae-decode-size",
        type=int,
        default=0,
        help="Override the decoder width in split mode. 0 follows the encoder.",
    )
    parser.add_argument(
        "--vae-windows",
        type=int,
        choices=(1, 2),
        default=1,
        help="Number of consecutive VAE windows to schedule together.",
    )
    parser.add_argument(
        "--pipeline-cache-entries",
        type=int,
        default=1,
        help="Per-worker capacity for each exact conditioning cache (1 to 32).",
    )
    parser.add_argument(
        "--exact-only",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Require full 29-forward inference and reject approximate overrides.",
    )
    parser.add_argument(
        "--denoise-profile",
        choices=DENOISE_PROFILES,
        default="exact",
        help="Default sampling schedule. Requests may override it. exact runs 29 "
        "forwards, fast runs 15, faster runs 7 for 22/39 frames or 9 for longer "
        "inputs. All retain 29 scheduler updates.",
    )
    _optional_value(
        parser,
        "--faster-steps",
        choices=(7, 9),
        type=int,
        help="Default forward count for faster, overridable per request.",
    )
    parser.add_argument(
        "--fused-norm",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Fuse RMSNorm reductions at model initialization on a single GPU.",
    )
    parser.add_argument(
        "--target-only-last-block",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Skip non-target queries in the last DiT block on a single GPU.",
    )
    parser.add_argument(
        "--operator-fusion",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Fuse FFN residuals across H3 blocks and collect FP8 activation peaks in producer kernels.",
    )
    _optional_value(
        parser,
        "--fp8-projections",
        nargs="?",
        choices=("all", "ffn"),
        const="all",
        help="Experimental E4M3 projections on L40S. Changes model precision.",
    )
    _optional_value(
        parser,
        "--sage-attention",
        nargs="?",
        choices=("mixed", "fp32", "fp8"),
        const="mixed",
        help="Experimental INT8 Q/K attention. Choose mixed or FP32 accumulation for FP16 V, or use FP8 V.",
    )
    parser.add_argument(
        "--preload",
        action=argparse.BooleanOptionalAction,
        default=default,
        help="Load weights and precompute request-independent tensors before serving",
    )
    parser.add_argument(
        "--adaln",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Precompute H3 adaptive normalization projections when preloading",
    )
    cache = parser.add_mutually_exclusive_group()
    cache.add_argument(
        "--cache",
        dest="no_cache",
        action="store_false",
        default=False,
        help="Allow the selected caching policy (default)",
    )
    cache.add_argument(
        "--no-cache",
        action="store_true",
        help="Recompute FaceSwap conditions and DiT inputs without caching predictions.",
    )
    parser.add_argument(
        "--pin-before-merge",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Merge static H3 LoRA directly into the final pinned CPU weights",
    )
    parser.add_argument(
        "--stage-conditioner",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Stream the pageable Qwen3-VL layers through two pinned host buffers",
    )
    parser.add_argument(
        "--pin-conditioner",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Pin all 50 H3 Qwen3-VL decoder layers in host memory "
        "(45.41 GiB of weights per worker). Incompatible with --stage-conditioner.",
    )
    parser.add_argument(
        "--adaptive-ffn",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="L40S --no-cache: stage BF16 FFN weights for short sequences and tile long FFNs. GEMM rounding may differ.",
    )
    parser.add_argument(
        "--sm89-attention",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use the optional SM89 H3 BF16 full-attention library after startup checks.",
    )
    parser.add_argument(
        "--sm89-variant",
        choices=("base", "no_lse", "head_major", "prefetch", "grouped"),
        default="base",
        help="Select the SM89 kernel implementation. Non-base variants require --sm89-static.",
    )
    parser.add_argument(
        "--startup-cache",
        choices=("off", "adaln", "lora", "all"),
        default="off",
        help="Persist verified startup tensors under FACESWAP_STARTUP_DIR.",
    )
    parser.add_argument(
        "--result-cache-entries",
        type=int,
        default=0,
        help="Retain 0 to 32 exact inference results in a private worker.",
    )
    for flag, description in (
        ("ffn-epilogue-mid", "Tune fused FFN for medium H3 sequences."),
        ("fused-residual-gemm", "Apply gated residuals in output projection kernels."),
        (
            "relaxed-norm",
            "Allow floating-point reduction reordering in H3 normalization.",
        ),
        ("inplace-qk", "Normalize independent Q and K buffers in place."),
        ("qkv-bmm", "Batch the three BF16 H3 projections in ordinary blocks."),
        (
            "dynamic-prefix",
            "Expand the first-block condition cache within the free GPU budget.",
        ),
        (
            "static-attention",
            "Reuse the static media part of the first joint attention.",
        ),
        (
            "retain-describer",
            "Reuse the portrait describer on GPU within the available budget.",
        ),
        (
            "early-description",
            "Start portrait description after probing the first frame.",
        ),
        (
            "content-cache",
            "Reuse identical self-contained video content across input paths.",
        ),
    ):
        parser.add_argument(
            "--" + flag,
            action=argparse.BooleanOptionalAction,
            default=False,
            help=description,
        )
    parser.add_argument(
        "--sm89-static",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use SM89 kernels specialized for the contiguous H3 sequence layout.",
    )
    parser.add_argument(
        "--sm89-wide-kv",
        type=lambda value: value if value == "tuned" else _auto_or_int(value),
        choices=("auto", "tuned", 0, 32, 64),
        default=0,
        help="0 keeps the original SM89 kernel. 32/64 select a 256-row tile. 64 changes rounding. "
        "auto uses 32 from 98304 keys. tuned uses 64 from 24576 keys and 20480 queries.",
    )
    parser.add_argument(
        "--ffn-epilogue",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Fuse BF16 FFN up projection and SwiGLU on SM89 for long sequences. Requires cached SwiGLU.",
    )
    parser.add_argument(
        "--ffn-epilogue-tuned",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Tune the fused FFN block traversal order for 32000 to 131072 rows per input or tile.",
    )
    parser.add_argument(
        "--ffn-epilogue-min-rows",
        type=int,
        default=98304,
        help="Minimum packed rows per FFN for --ffn-epilogue (16384 to 98304).",
    )
    parser.add_argument(
        "--ffn-epilogue-tile-rows",
        type=int,
        default=0,
        help="Tile fused FFN at 98304 rows or more. Use 0 (off) or a multiple of 256 in [4096,65536].",
    )
    parser.add_argument(
        "--target-output",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Project only target queries in the last block and run each FP32 output head on its target rows.",
    )
    parser.add_argument(
        "--ffn-tile-rows",
        type=int,
        default=0,
        help="Tile long BF16 FFNs by token rows, preserving the selected cache policy. "
        "Use 0 (off) or a multiple of 256 from 4096 to 65536. GEMM rounding may differ.",
    )
    parser.add_argument(
        "--gpu-ffn",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Move the original BF16 H3 feed-forward weights to CUDA (about 21.5 GiB). Requires --no-cache and event offload.",
    )
    parser.add_argument(
        "--gpu-adaln",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Move the original BF16 AdaLN weights and biases to CUDA (about 24.2 GiB). Requires --no-cache and event offload.",
    )
    _optional_value(
        parser,
        "--bf16-gemm",
        nargs="?",
        const="builtin",
        metavar="PROFILE",
        help="Use verified BF16 cuBLASLt algorithms from bench-bf16 or the built-in L40S profile (--no-cache)",
    )
    parser.add_argument(
        "--verify-bf16-gemm",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Compare every selected projection with native BF16, including after its first check",
    )
    parser.add_argument(
        "--parallel-prepare",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Prepare new videos while describing the reference image.",
    )
    parser.add_argument(
        "--gpu-guide",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="On a guide VAE miss, transfer RGB bytes and expand to verified FP32 on CUDA.",
    )
    parser.add_argument(
        "--overlap-encoders",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Run guide VAE and H3 text conditioning on separate streams on a conditioner miss.",
    )
    parser.add_argument(
        "--exact-vae-encoder",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Fuse VAE encoder padding and layout copies while keeping the native convolution and FP32 GroupNorm.",
    )
    parser.add_argument(
        "--fused-vae-encoder",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Include --exact-vae-encoder and fuse its FP16 SiLU, layout conversion and padding after FP32 GroupNorm.",
    )
    parser.add_argument(
        "--fused-vae-decoder",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Fuse H3 video decoder operations at native precision. Allows rounding differences in the decoded video.",
    )
    parser.add_argument(
        "--parallel-post",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Overlap independent frame probes and preview generation using the original FFmpeg settings.",
    )
    parser.add_argument(
        "--split-prefetch",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Start AdaLN before attention and FFN transfers complete (--no-cache)",
    )
    parser.add_argument(
        "--optimize",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable the single-GPU optimizations (default with preload). "
        "Use --no-optimize for the earlier preloaded implementation.",
    )
    for name, help_text in (
        ("event-offload", "Use device events for the two weight buffers"),
        ("contiguous-blocks", "Pack merged BF16 block weights into pinned slabs"),
        (
            "reuse-invariants",
            "Reuse fixed text, rotary tables and sequence lengths per job",
        ),
        ("exact-rope", "Apply split-half RoPE without contracting FP32 operations"),
        (
            "exact-modulation",
            "Fuse the AdaLN gather and pointwise operations with BF16 rounding",
        ),
        (
            "exact-block-norm",
            "Fold native RMSNorm scaling into modulation on the validated image",
        ),
        ("exact-qk-rope", "Combine the verified Q/K normalization and rotary kernels"),
        ("exact-qk-norm", "Use the verified torch 2.5.1 BF16 Q/K normalization order"),
        (
            "exact-swiglu",
            "Fuse the BF16 SwiGLU activation without changing its output projection",
        ),
        (
            "cache-guide",
            "Cache one prepared video and one guide VAE encoding by content",
        ),
    ):
        parser.add_argument(
            "--" + name,
            action=argparse.BooleanOptionalAction,
            default=None,
            help=help_text,
        )
    parser.add_argument(
        "--resident-blocks",
        type=int,
        default=None,
        help="Maximum BF16 blocks retained during denoising (0–50)",
    )
    parser.add_argument(
        "--trace-latents",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Hash generated audio/video rows at every step (validation only)",
    )
    parser.add_argument(
        "--reuse-conditions",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Cache fixed H3 and VAE inputs. Reuse condition projections within a request.",
    )
    _optional_value(
        parser,
        "--precompute-video",
        metavar="VIDEO",
        help="Warm a fixed source video under data_root for the requested --precompute-frames.",
    )
    _optional_value(
        parser,
        "--precompute-frames",
        type=int,
        help="Warm H3 positions for --precompute-head and a full silent guide. Enables --reuse-conditions.",
    )
    _optional_value(
        parser,
        "--precompute-head",
        nargs=4,
        metavar=("IMAGE", "WIDTH", "HEIGHT", "SEED"),
        help="Warm one optional reference under data_root, using the final canvas size",
    )


def _gemm_plan(path):
    # Read only public configuration IDs. The worker looks them up among
    # supported zero-workspace algorithms on the actual GPU.
    if path == "builtin":
        return {
            "environment": {
                "device": "NVIDIA L40S",
                "capability": [8, 9],
                "torch": "2.5.1+cu124",
                "cublaslt": 120405,
                "reduced_bf16": True,
            },
            "algorithms": {
                "33739x5376x28672": [6, 23, 1, 0, 1, 0, 0, 0, 0],
                "4106x14336x5376": [21, 24, 1, 0, 0, 0, 9, 0, 0],
                "15852x7168x5376": [5, 20, 1, 0, 1, 0, 0, 0, 0],
            },
        }
    data = json.loads(Path(path).read_text())
    if (
        not isinstance(data, dict)
        or not isinstance(data.get("environment"), dict)
        or not isinstance(data.get("algorithms"), dict)
    ):
        raise TypeError("Expected a bench-bf16 profile")
    for shape, config in data["algorithms"].items():
        if (
            len(shape.split("x")) != 3
            or not all(i.isdecimal() for i in shape.split("x"))
            or not isinstance(config, list)
            or len(config) != 9
            or not all(type(v) is int for v in config)
            or config[2] not in (0, 1)
            or config[3] != 0
        ):
            raise ValueError(f"Invalid BF16 algorithm for {shape}")
    return {key: data[key] for key in ("environment", "algorithms")}


_SINGLE_GPU_DIT_HOOKS = (
    "event_offload",
    "reuse_invariants",
    "exact_rope",
    "exact_modulation",
    "exact_qk_norm",
    "exact_qk_rope",
    "exact_block_norm",
    "exact_swiglu",
)


def validate_preload_args(parser, args):
    # Explicitly disabled placement flags can coexist in a complete command.
    if sum((args.adaptive_ffn, args.gpu_ffn, args.gpu_adaln)) > 1:
        parser.error("Choose only one of --adaptive-ffn, --gpu-ffn and --gpu-adaln")
    try:
        Denoising.resolve(
            {"no_cache": args.no_cache, "no_optimize": args.optimize is False},
            args.denoise_profile,
            args.faster_steps,
            reference=args.reference,
        )
    except ValueError as exc:
        parser.error(str(exc))
    devices = args.dit_tp * args.dit_sp
    if devices not in _DIT_DEGREES:
        parser.error("--dit-tp × --dit-sp must be 1, 2, 4 or 8")
    auto_vae = args.vae_parallel_size == "auto"
    vae_size = devices if auto_vae else args.vae_parallel_size
    if vae_size > devices:
        parser.error("--vae-parallel-size cannot exceed --dit-tp × --dit-sp")
    if args.exact_only and (
        args.denoise_profile != "exact" or args.fp8_projections or args.sage_attention
    ):
        parser.error("--exact-only requires exact without FP8 or SageAttention")
    if args.dit_sp_algorithm == "usp" and (args.dit_tp, args.dit_sp) != (1, 4):
        parser.error("--dit-sp-algorithm usp requires --dit-tp 1 and --dit-sp 4")
    if args.dit_sp_algorithm != "ulysses" and args.dit_sp == 1:
        parser.error("--dit-sp-algorithm hidden/kv/ring requires --dit-sp 2, 4 or 8")
    if args.dit_sp_transport == "p2p" and (args.dit_tp != 1 or args.dit_sp == 1):
        parser.error(
            "--dit-sp-transport p2p requires --dit-tp 1 and --dit-sp 2, 4 or 8"
        )
    if args.dit_sp_tuned and (
        args.dit_tp != 1
        or args.dit_sp == 1
        or args.dit_sp_algorithm != "ulysses"
        or args.dit_sp_transport != ("torch" if args.dit_sp == 2 else "p2p")
    ):
        parser.error(
            "--dit-sp-tuned requires Ulysses SP2 (torch) or SP4/SP8 (p2p) with TP=1"
        )
    if devices > 1:
        if args.reference or args.optimize is False:
            parser.error("Parallel DiT conflicts with --reference and --no-optimize")
        for key in (
            *_SINGLE_GPU_DIT_HOOKS,
            "fused_norm",
            "target_only_last_block",
            "operator_fusion",
            "fp8_projections",
            "sage_attention",
            "bf16_gemm",
            "verify_bf16_gemm",
            "gpu_ffn",
            "gpu_adaln",
            "adaptive_ffn",
            "ffn_tile_rows",
            "ffn_epilogue",
            "sm89_attention",
            "target_output",
            "split_prefetch",
            "contiguous_blocks",
            "resident_blocks",
            "reuse_conditions",
        ):
            if getattr(args, key):
                parser.error(f"--{key.replace('_', '-')} requires single-GPU DiT")
    if args.no_cache:
        if (
            args.adaln
            or args.cache_guide
            or args.reuse_conditions
            or args.reuse_invariants
            or args.resident_blocks
            or args.precompute_head
            or args.precompute_video is not None
            or args.precompute_frames is not None
        ):
            parser.error(
                "--no-cache conflicts with precomputation, reuse and resident blocks"
            )
        args.cache_guide = args.reuse_invariants = False
        args.resident_blocks = 0
    if args.adaln is None:
        args.adaln = not args.no_cache
    if args.pin_conditioner and args.stage_conditioner:
        parser.error("--pin-conditioner conflicts with --stage-conditioner")
    if args.reference and (
        args.pin_before_merge or args.stage_conditioner or args.pin_conditioner
    ):
        parser.error("Weight transfer optimizations are unavailable with --reference")
    enabled = args.preload if args.optimize is None else args.optimize
    args.execution = {"trace_latents": args.trace_latents}
    if args.exact_only:
        args.execution["exact_only"] = True
    if args.reference and (
        args.fused_norm
        or args.target_only_last_block
        or args.fp8_projections
        or args.sage_attention
        or args.operator_fusion
    ):
        parser.error("Model optimizations conflict with --reference")
    # The native reference implementation must never acquire accelerated hooks.
    if not args.reference:
        args.execution["denoise_profile"] = args.denoise_profile
        if args.optimize is False:
            args.execution["no_optimize"] = True
        if args.faster_steps is not None:
            args.execution["faster_steps"] = args.faster_steps
        if args.no_cache:
            args.execution["no_cache"] = True
        if args.pin_before_merge:
            args.execution["pin_before_merge"] = True
        if args.stage_conditioner:
            args.execution["stage_conditioner"] = True
        if args.pin_conditioner:
            args.execution["pin_conditioner"] = True
        if devices > 1:
            args.execution.update(dit_tp=args.dit_tp, dit_sp=args.dit_sp)
            if args.dit_sp_algorithm != "ulysses":
                args.execution["dit_sp_algorithm"] = args.dit_sp_algorithm
            if args.dit_sp_transport != "torch":
                args.execution["dit_sp_transport"] = args.dit_sp_transport
            if args.dit_sp_tuned:
                args.execution["dit_sp_tuned"] = True
        args.execution["cache_guide"] = (
            enabled if args.cache_guide is None else args.cache_guide
        )
        for key in _SINGLE_GPU_DIT_HOOKS:
            value = getattr(args, key)
            args.execution[key] = devices == 1 and (enabled if value is None else value)
        # Repacking needs a second set of pinned weights during worker startup.
        args.execution["contiguous_blocks"] = bool(args.contiguous_blocks)
        blocks = args.resident_blocks
        if blocks is None:
            blocks = 16 if enabled and args.execution["event_offload"] else 0
        if not 0 <= blocks <= 50:
            parser.error("--resident-blocks must be in [0, 50]")
        if blocks and not args.execution["event_offload"]:
            parser.error("--resident-blocks requires --event-offload")
        args.execution["resident_blocks"] = blocks
    for key in ("gpu_ffn", "gpu_adaln", "adaptive_ffn", "bf16_gemm"):
        if not getattr(args, key):
            continue
        if (
            not args.no_cache
            or not args.execution.get("event_offload")
            or args.contiguous_blocks
            or args.fp8_projections
            or args.sage_attention
        ):
            parser.error(
                f"--{key.replace('_', '-')} requires --no-cache and non-contiguous BF16 event offload"
            )
        args.execution[key] = True
    if args.sm89_static:
        if not args.sm89_attention:
            parser.error("--sm89-static requires --sm89-attention")
        args.execution["sm89_static"] = True
    if args.sm89_wide_kv:
        if not args.sm89_attention:
            parser.error("--sm89-wide-kv requires --sm89-attention")
        args.execution["sm89_wide_kv"] = args.sm89_wide_kv
    if args.sm89_attention:
        if (
            not args.execution.get("reuse_invariants")
            or args.sage_attention
            or args.fp8_projections
        ):
            parser.error("--sm89-attention requires BF16 with --reuse-invariants")
        args.execution["sm89_attention"] = True
    if args.ffn_epilogue_tuned:
        if not args.ffn_epilogue:
            parser.error("--ffn-epilogue-tuned requires --ffn-epilogue")
        args.execution["ffn_epilogue_tuned"] = True
    if args.ffn_epilogue_min_rows != 98304 or args.ffn_epilogue_tile_rows:
        if not args.ffn_epilogue:
            parser.error("FFN epilogue row settings require --ffn-epilogue")
        if not 16384 <= args.ffn_epilogue_min_rows <= 98304:
            parser.error("--ffn-epilogue-min-rows requires a value in [16384, 98304]")
        if args.ffn_epilogue_tile_rows and (
            not 4096 <= args.ffn_epilogue_tile_rows <= 65536
            or args.ffn_epilogue_tile_rows % 256
        ):
            parser.error(
                "--ffn-epilogue-tile-rows needs a multiple of 256 in [4096, 65536] or 0"
            )
        args.execution.update(
            ffn_epilogue_min_rows=args.ffn_epilogue_min_rows,
            ffn_epilogue_tile_rows=args.ffn_epilogue_tile_rows,
        )
    if args.ffn_tile_rows or args.ffn_epilogue:
        if args.ffn_epilogue and (args.ffn_tile_rows or args.no_cache):
            parser.error(
                "--ffn-epilogue requires caching and conflicts with --ffn-tile-rows"
            )
        if args.ffn_tile_rows and (
            not 4096 <= args.ffn_tile_rows <= 65536 or args.ffn_tile_rows % 256
        ):
            parser.error(
                "--ffn-tile-rows needs a multiple of 256 in [4096, 65536] or 0"
            )
        if (
            not args.execution.get("exact_swiglu")
            or args.adaptive_ffn
            or args.bf16_gemm
            or args.fp8_projections
            or args.sage_attention
        ):
            parser.error(
                "Long FFN kernels require BF16 exact SwiGLU without --adaptive-ffn, "
                "--bf16-gemm, quantization or --reference"
            )
        if args.ffn_epilogue:
            args.execution["ffn_epilogue"] = True
        else:
            args.execution["ffn_tile_rows"] = args.ffn_tile_rows
    if args.adaptive_ffn and (
        not args.execution.get("exact_swiglu") or args.bf16_gemm or args.split_prefetch
    ):
        parser.error(
            "--adaptive-ffn requires exact SwiGLU without --bf16-gemm or --split-prefetch"
        )
    if args.verify_bf16_gemm and not args.bf16_gemm:
        parser.error("--verify-bf16-gemm requires --bf16-gemm")
    if args.bf16_gemm:
        try:
            args.execution["gemm_plan"] = _gemm_plan(args.bf16_gemm)
        except (OSError, TypeError, ValueError) as exc:
            parser.error(f"Cannot load --bf16-gemm profile: {exc}")
        args.execution["verify_bf16_gemm"] = args.verify_bf16_gemm
    if vae_size > 1:
        args.execution["vae_parallel_size"] = vae_size
        if auto_vae and devices == 8:
            args.execution["adaptive_vae"] = True
    if not 1 <= args.pipeline_cache_entries <= 32:
        parser.error("--pipeline-cache-entries must be in [1, 32]")
    if args.pipeline_cache_entries > 1:
        if args.no_cache or args.reference:
            parser.error("Multi-entry caching requires caching without --reference")
        args.execution["pipeline_cache_entries"] = args.pipeline_cache_entries
    if not 0 <= args.vl_prefetch_layers <= 50:
        parser.error("--vl-prefetch-layers must be in [0, 50]")
    if args.vae_decode_size and not 2 <= args.vae_decode_size <= devices:
        parser.error("--vae-decode-size must be 0 or between 2 and the GPU count")
    if args.vae_decode_size:
        args.execution["vae_decode_size"] = args.vae_decode_size
        args.split_vae = True
    if (
        args.split_vae
        or args.stream_media
        or args.vae_windows > 1
        or args.prefetch_vl
        or args.early_guide
    ) and vae_size <= 1:
        parser.error(
            "Parallel pipeline options require --vae-parallel-size >= 2 or multi-GPU auto"
        )
    if (args.prefetch_vl or args.early_guide) and not (
        args.preload and args.parallel_prepare
    ):
        parser.error("Input prefetch requires --preload and --parallel-prepare")
    if args.early_guide and not (args.gpu_guide and args.execution.get("cache_guide")):
        parser.error("--early-guide requires --gpu-guide and --cache-guide")
    if args.prefetch_vl:
        args.execution["vl_prefetch_layers"] = args.vl_prefetch_layers
    if args.vae_windows > 1:
        args.execution["vae_windows"] = args.vae_windows
    for key in (
        "early_guide",
        "prefetch_vl",
        "split_vae",
        "stream_media",
        "parallel_prepare",
        "gpu_guide",
        "overlap_encoders",
        "exact_vae_encoder",
        "fused_vae_encoder",
        "fused_vae_decoder",
        "parallel_post",
    ):
        if getattr(args, key):
            if args.reference or args.fp8_projections or args.sage_attention:
                parser.error(
                    f"--{key.replace('_', '-')} requires BF16 without --reference"
                )
            args.execution[key] = True
    if args.split_prefetch:
        if (
            not args.no_cache
            or args.reference
            or args.fp8_projections
            or args.sage_attention
        ):
            parser.error(
                "--split-prefetch requires BF16 --no-cache without --reference"
            )
        if (
            not args.execution["event_offload"]
            or not args.execution["exact_modulation"]
            or args.contiguous_blocks
        ):
            parser.error(
                "--split-prefetch requires --event-offload and --exact-modulation "
                "without --contiguous-blocks"
            )
        args.execution["split_prefetch"] = True
    if args.fused_norm or args.operator_fusion:
        if not (
            args.execution.get("exact_modulation")
            and args.execution.get("exact_block_norm")
        ):
            parser.error(
                "Fused RMSNorm requires --exact-modulation and --exact-block-norm"
            )
        args.execution["fused_norm"] = True
    if args.target_only_last_block:
        if not args.execution.get("exact_modulation") or not (
            args.no_cache or args.execution.get("reuse_invariants")
        ):
            parser.error(
                "--target-only-last-block requires --exact-modulation and either --reuse-invariants or --no-cache"
            )
        args.execution["target_only_last_block"] = True
    if args.target_output:
        if (
            not args.execution.get("target_only_last_block")
            or not args.execution.get("reuse_invariants")
            or args.fp8_projections
            or args.sage_attention
        ):
            parser.error(
                "--target-output requires BF16, --target-only-last-block and --reuse-invariants"
            )
        args.execution["target_output"] = True
    if args.operator_fusion:
        if not (
            args.execution.get("event_offload")
            and args.execution.get("reuse_invariants")
        ):
            parser.error("--operator-fusion requires event offload and invariant reuse")
        args.execution["operator_fusion"] = True
    if args.fp8_projections or args.sage_attention:
        if args.fp8_projections:
            if not args.execution["event_offload"] or args.contiguous_blocks:
                parser.error("FP8 requires event offload and unpacked block storage")
            args.execution["fp8_projections"] = args.fp8_projections
        if args.sage_attention:
            if not args.execution["reuse_invariants"]:
                parser.error("SageAttention requires --reuse-invariants")
            args.execution["sage_attention"] = args.sage_attention
    if args.reuse_conditions or args.precompute_frames is not None:
        if not args.preload or not args.execution.get("reuse_invariants"):
            parser.error(
                "Condition reuse requires preload and invariant reuse without --reference"
            )
        args.execution["reuse_conditions"] = True
        if args.precompute_frames is not None:
            if not args.precompute_head or args.precompute_frames not in range(
                22, 363, 17
            ):
                parser.error(
                    "--precompute-frames requires --precompute-head and a length 17k+5 in [22,362]"
                )
            args.execution["precompute_frames"] = args.precompute_frames
    if args.precompute_video is not None:
        if args.precompute_frames is None or not args.execution.get("cache_guide"):
            parser.error(
                "--precompute-video requires --precompute-frames and guide caching"
            )
        args.execution["precompute_video"] = args.precompute_video
    _validate_acceleration(parser, args, devices)
    if args.precompute_head:
        if not args.preload or args.reference:
            parser.error("--precompute-head requires --preload without --reference")
        path, w, h, seed = args.precompute_head
        if (
            not all(s.isdecimal() for s in (w, h, seed))
            or any(int(s) not in range(32, 1025, 32) for s in (w, h))
            or int(seed) >= 2**32
        ):
            parser.error("Expected 32-aligned canvas up to 1024x1024 and uint32 seed")
        args.precompute_head = [path, int(w), int(h), int(seed)]


def _validate_acceleration(parser, args, devices):
    e = args.execution
    if not 0 <= args.result_cache_entries <= 32:
        parser.error("--result-cache-entries must be in [0, 32]")
    if args.result_cache_entries and args.trace_latents:
        parser.error("Result caching cannot provide per-step --trace-latents")
    dependencies = {
        "sm89_variant": ("sm89_static",),
        "ffn_epilogue_mid": ("ffn_epilogue",),
        "fused_residual_gemm": ("fused_norm", "reuse_invariants", "ffn_epilogue"),
        "relaxed_norm": ("fused_norm",),
        "inplace_qk": ("exact_qk_rope", "reuse_invariants"),
        "qkv_bmm": ("inplace_qk", "event_offload"),
        "dynamic_prefix": ("reuse_conditions",),
        "static_attention": ("reuse_conditions",),
        "retain_describer": (),
        "early_description": ("parallel_prepare",),
        "content_cache": ("cache_guide",),
        "result_cache_entries": (),
        "startup_cache": (),
    }
    for key, required in dependencies.items():
        value = getattr(args, key)
        if not value or value in ("off", "base"):
            continue
        name = "--" + key.replace("_", "-")
        if (
            devices != 1
            or args.reference
            or args.fp8_projections
            or args.sage_attention
        ):
            parser.error(f"{name} requires a single BF16 worker without --reference")
        if key in ("retain_describer", "startup_cache") and not args.preload:
            parser.error(f"{name} requires --preload")
        if (
            key in ("result_cache_entries", "content_cache", "startup_cache")
            and args.no_cache
        ):
            parser.error(f"{name} conflicts with --no-cache")
        for option in required:
            if not e.get(option):
                parser.error(f"{name} requires --{option.replace('_', '-')}")
        e[key] = value
    if args.startup_cache in ("all", "adaln") and not args.adaln:
        parser.error("Persistent AdaLN requires --adaln")
    if args.qkv_bmm and args.contiguous_blocks:
        parser.error("--qkv-bmm conflicts with --contiguous-blocks")
    if args.startup_cache in ("all", "lora") and not args.pin_before_merge:
        parser.error("Persistent LoRA requires --pin-before-merge")


def check_weights(args):
    """Check component indexes, shard presence and sizes without loading weights."""
    components = [
        args.model_path / name
        for name in ("transformer_ref", "text_encoder", "vae", "audio_vae")
    ]
    for folder in [*components, args.qwen_path]:
        if not (folder / "config.json").is_file():
            raise FileNotFoundError(folder / "config.json")
        indexes = list(folder.glob("*.safetensors.index.json"))
        if indexes:
            index = json.loads(indexes[0].read_text())
            paths = [folder / p for p in set(index["weight_map"].values())]
        else:
            paths = list(folder.glob("*.safetensors"))
        if not paths:
            raise ValueError(f"Missing weights under {folder}")
        total = 0
        for path in paths:
            with path.open("rb") as f:
                length = int.from_bytes(f.read(8), "little")
                if not 0 < length <= 100_000_000:
                    raise ValueError(f"Invalid safetensors header in {path}")
                header = json.loads(f.read(length))
                header.pop("__metadata__", None)
                end = max(t["data_offsets"][1] for t in header.values())
                size = path.stat().st_size
                if size != f.tell() + end:
                    raise ValueError(f"Unexpected weight file size for {path}")
                total += size
        print(f"{folder}: {len(paths)} shard(s), {total} bytes")
    for folder in ("processor", "tokenizer"):
        if not (args.model_path / folder / "tokenizer.json").is_file():
            raise FileNotFoundError(args.model_path / folder / "tokenizer.json")


def _configure_allocator(execution):
    devices = execution.get("dit_tp", 1) * execution.get("dit_sp", 1)
    key = "PYTORCH_CUDA_ALLOC_CONF"
    config = os.environ.setdefault(
        key, "expandable_segments:False" if devices > 1 else "expandable_segments:True"
    )
    if devices > 1 and "torch" not in sys.modules:
        # Keep pinned-memory options. If torch was already imported, Exchange
        # must still see True to switch the allocator in the live CUDA runtime.
        os.environ[key] = config.replace(
            "expandable_segments:True", "expandable_segments:False"
        )
    return devices


def build_pipeline(args):
    from .image_worker import ENGINE_PYTHON, ImageEngine

    if os.environ.get(ENGINE_PYTHON):
        return ImageEngine(args)
    devices = _configure_allocator(getattr(args, "execution", {}))
    os.environ.update(PLATFORM="cuda", TOKENIZERS_PARALLELISM="false", DTYPE="BF16")
    for name in ("MUSA_VISIBLE_DEVICES", "PYTORCH_MUSA_ALLOC_CONF"):
        os.environ.pop(name, None)
    if devices > 1:
        import torch

        visible = torch.cuda.device_count()
        if visible < devices:
            raise RuntimeError(
                f"Parallel DiT requires {devices} visible CUDA devices, got {visible}. "
                f"Select GPU={','.join(map(str, range(devices)))} when using run.sh."
            )
    # infer_headswap.py prepends this same directory in the L40S image.
    if Path("/opt/conda/bin/ffmpeg").is_file():
        os.environ["PATH"] = "/opt/conda/bin:" + os.environ.get("PATH", "")
    for name in ("ffmpeg", "ffprobe"):
        if not shutil.which(name):
            raise FileNotFoundError(name)
    base = args.faceswap_root.resolve(strict=True)
    for name in (
        "infer_headswap.py",
        "headswap/batch_headswap_prepare.py",
        "headswap/batch_headswap_post.py",
        "lightx2v/models/runners/minimax_h3/minimax_h3_runner.py",
    ):
        if not (base / name).is_file():
            raise FileNotFoundError(base / name)
    sys.path[:0] = [str(base), str(base / "headswap")]
    check_weights(args)
    return FaceSwapEngine(args)


def serve_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    add_deployment_args(parser)
    add_preload_args(parser, default=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument(
        "--runtime",
        choices=("sglang", "direct"),
        default="sglang",
        help="Use direct only for images without the SGLang HTTP dependencies",
    )
    return parser


def parse_serve_args(argv=None, *, snapshot=None):
    parser = serve_parser()
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(argv)
    # Track explicit defaults separately, without retaining arbitrary env/argv.
    provided = {}
    for token in argv:
        name = token.partition("=")[0]
        action = parser._option_string_actions.get(name)
        if action is None:
            continue
        previous = provided.get(action.dest)
        if previous:
            parser.error(f"Duplicate or conflicting options: {previous} and {name}")
        provided[action.dest] = name
    if snapshot is not None:
        snapshot["options"] = provided
        snapshot["requested"] = vars(args).copy()
    validate_preload_args(parser, args)
    return args


def _deployment_value(value):
    """Do not persist signed locations even if later path validation fails."""
    if isinstance(value, dict):
        return {key: _deployment_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_deployment_value(item) for item in value]
    if isinstance(value, (str, Path)):
        text = str(value)
        if "://" in text or "?" in text or ":/" in text and "@" in text:
            return "[redacted]"
        return text
    return value


def _write_deployment(args, snapshot):
    """Write one private record per start, including lazy-load deployments."""
    settings = vars(args).copy()
    execution = settings.pop("execution")
    settings["optimize"] = not args.reference and (
        args.preload if args.optimize is None else args.optimize
    )
    settings["no_cache"] = args.no_cache or args.reference
    settings["adaln"] = bool(args.preload and args.adaln and not args.reference)
    for key in (*_SINGLE_GPU_DIT_HOOKS, "cache_guide", "contiguous_blocks"):
        settings[key] = bool(execution.get(key))
    settings["resident_blocks"] = execution.get("resident_blocks", 0)
    settings["fused_norm"] = bool(execution.get("fused_norm"))
    settings["exact_vae_encoder"] = args.exact_vae_encoder or args.fused_vae_encoder
    settings["reuse_conditions"] = bool(execution.get("reuse_conditions"))
    versions = {"python": sys.version.split()[0]}
    for name in ("torch", "sglang", "flash-attn"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    environment = {
        key: os.environ[key]
        for key in (
            "FACESWAP_HOST_GPUS",
            "FACESWAP_HOST_PORT",
            "FACESWAP_PIPELINE",
            "FACESWAP_MAX_INPUT_BYTES",
            "NVIDIA_VISIBLE_DEVICES",
            "CUDA_VISIBLE_DEVICES",
            "SGLANG_FACESWAP_ENGINE_CUDA_VISIBLE_DEVICES",
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "PYTORCH_CUDA_ALLOC_CONF",
        )
        if key in os.environ
    }
    environment["cloud_storage_configured"] = bool(
        os.environ.get("SGLANG_CLOUD_STORAGE_TYPE")
        or any(k.startswith("SGLANG_S3_") and v for k, v in os.environ.items())
    )
    snapshot.update(
        resolved=settings,
        execution=execution,
        controller_versions=versions,
        environment=environment,
    )
    args.output_root.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        prefix="deployment-",
        suffix=".json",
        dir=args.output_root,
        delete=False,
    ) as fp:
        json.dump(_deployment_value(snapshot), fp, indent=2, allow_nan=False)
        fp.write("\n")
    return Path(fp.name).name


def serve_main(argv=None):
    snapshot = {}
    args = parse_serve_args(argv, snapshot=snapshot)
    # Both launch_server and the direct availability probe import torch.
    _configure_allocator(args.execution)
    os.environ["FACESWAP_DEPLOYMENT_FILE"] = _write_deployment(args, snapshot)
    logging.basicConfig(level=logging.INFO)
    if args.runtime == "sglang":
        from sglang.multimodal_gen.runtime.launch_server import launch_server

        from .native import server_args

        launch_server(server_args(args))
        return

    import torch

    from .server import serve

    if not torch.cuda.is_available():
        raise SystemExit("FaceSwap requires a visible CUDA device")
    serve(build_pipeline(args), args.host, args.port)


if __name__ == "__main__":
    serve_main()
