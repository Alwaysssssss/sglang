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
        "--adaptive-ffn",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="L40S --no-cache: stage BF16 FFN weights for short sequences and tile long FFNs. GEMM rounding may differ.",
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
    if args.dit_sp_algorithm == "usp" and (args.dit_tp, args.dit_sp) != (1, 4):
        parser.error("--dit-sp-algorithm usp requires --dit-tp 1 and --dit-sp 4")
    if args.dit_sp_algorithm != "ulysses" and args.dit_sp == 1:
        parser.error("--dit-sp-algorithm hidden/kv/ring requires --dit-sp 2, 4 or 8")
    if args.dit_sp_transport == "p2p" and (args.dit_tp != 1 or args.dit_sp == 1):
        parser.error(
            "--dit-sp-transport p2p requires --dit-tp 1 and --dit-sp 2, 4 or 8"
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
    if (args.pin_before_merge or args.stage_conditioner) and args.reference:
        parser.error("Weight transfer optimizations are unavailable with --reference")
    enabled = args.preload if args.optimize is None else args.optimize
    args.execution = {"trace_latents": args.trace_latents}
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
        if devices > 1:
            args.execution.update(dit_tp=args.dit_tp, dit_sp=args.dit_sp)
            if args.dit_sp_algorithm != "ulysses":
                args.execution["dit_sp_algorithm"] = args.dit_sp_algorithm
            if args.dit_sp_transport != "torch":
                args.execution["dit_sp_transport"] = args.dit_sp_transport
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
    for key in (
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
