"""Autoregressive video SR with a train_sr_ar.py checkpoint, on one latent stream.

The LQ is encoded as ONE continuous causal latent stream and the output decoded the
same way (wan21/stream_vae.StreamingVAE, caches carried across calls, a window at a
time). The DiT runs on windows of 9 latents of that stream (sr_cond.plan_windows):

    window 0 : latents 0..8            no prefix, or --reference (an already
                                       super-resolved frame 0, pinned as latent 0)
    window k : 9 latents starting      the first --n_prefix_latents (2 / 3) are the
               n_prefix before the     previous window's OUTPUT latents, pinned as
               first new latent        history; the rest are generated
    last     : shorter, ends on the last latent

History is handed over as latents: no decode -> re-encode at window boundaries, and
since the decoder streams too, there is no VAE seam and every frame is encoded and
decoded exactly once. Memory holds one window plus the VAE caches, whatever the
video length. The LQ is bicubic-upsampled to the output size before VAE encode,
exactly like the Real-ESRGAN pipeline's upsample_back. Every window is the full 9 latents:
past the last frame the video is mirrored (n-2, n-3, ..., ping-pong for clips shorter than
33 frames), so the last window / a short clip is filled up; only the real frames are written.
An output size that is not a multiple of 16 (64 with --fp8_linears) is edge-padded on the
right / bottom and cropped back.

Resolution buckets (default --res_bucket 2k, or --buckets HxW,...; --scale / --target_size opt
out): no fixed upscale factor, the input is
resized (aspect kept; antialiased when shrinking) to fit the bucket of the nearest aspect
ratio -- 8 landscape + 7 portrait sizes of ~1440x2560 pixels each (RES_BUCKETS) -- padded
(--pad_mode) to it, generated and cropped back. With the fixed window length and an always
per-frame timestep, the generation size is the only shape the DiT sees, so --compile_blocks
builds (buckets x attention kinds) block graphs in all (15 x 2 for STA + global every 5),
checked against torch._dynamo's recompile_limit at load; --warmup_buckets compiles them all
up front, --compile_cache_dir keeps them for the next run / the other GPU workers.

Step grid (--step_grid). Default `auto` follows the training draw of b:
  logit_normal run -> `logit_normal`: steps at equal probability mass of the trained
                      sigmoid(N(mean, std)), e.g. 10 steps at (-0.3, 1):
                      b = 1 .73 .63 .56 .49 .43 .37 .31 .24 .17 0
  uniform_shift run (or older) -> `shift` with the trained --flow_shift.
`shift` on a logit_normal run defaults to SAMPLER_SHIFT_DEFAULT (2), for comparison.

48 GB cards (L40S / L20): use SGLang's --dit-layerwise-offload to stream DiT blocks
from host memory. Attention needs no changes on sm89: dense self-attention goes to
SDPA (FA2), the STA / sparse-global layers to FlexAttention's Triton backend (FA3 / FA4
are only used on sm90). --fp8_linears + --compile_blocks are the training's speed-ups
(sm89 has FP8), both optional.

Batch mode: --input a directory -> every video below it (--exts), --output a directory
(same relative layout, .mp4). --gpus 0,1,2,3 (or `all`) starts one worker per GPU, each
with its own share of the videos (largest first, greedy by file size), logs under
<output>/_logs/. Existing outputs are skipped (--overwrite to redo); outputs are written
to a .partial file and renamed when complete, so an interrupted run resumes cleanly.

--parallel pp (pipeline parallel, wan21/pipeline_parallel.py): ONE process, the 40 DiT blocks
split over the --gpus (5 per card on 8) and kept resident -- no block offload, no 28 GB per
step and card over PCIe; only the 2K window's token stream (~1.3 GB) moves card to card (P2P).
One video per card in flight (--pp_videos_per_gpu), each with its VAE / CLIP / sampler on its
own card, all videos from one queue. Same output as the default dp (bit-identical without
--compile_blocks). Needs P2P between the cards to pay off.

Examples:
    # merged export (<output_dir>/final/transformer); output = the input resized to the 2K bucket
    python scripts_wan21/infer_sr_ar.py --transformer_path outputs_wan21/sr_ar/final \\
        --input lq.mp4 --output sr.mp4
    # LoRA adapter of an intermediate step (base = lora_config.json base_transformer)
    python scripts_wan21/infer_sr_ar.py --lora_dir outputs_wan21/sr_ar/step_5000/lora \\
        --input lq.mp4 --output sr.mp4
    # fixed factor instead of the bucket (old behaviour)
    python scripts_wan21/infer_sr_ar.py --lora_dir ... --input lq.mp4 --output sr.mp4 --scale 4
    # quick test on an HQ clip: bicubic x4 down first, then SR back up
    python scripts_wan21/infer_sr_ar.py --lora_dir ... --input hq.mp4 --synthetic_lq_scale 4 ...
    # L40S: 2K buckets, STA, compiled blocks with layerwise weight offload
    python scripts_wan21/infer_sr_ar.py --lora_dir ... --input lq.mp4 --output sr.mp4 \\
        --compile_blocks --warmup_buckets --compile_cache_dir ~/.cache/sr_inductor
    # a folder on 8 GPUs
    python scripts_wan21/infer_sr_ar.py --lora_dir ... --input lq_dir/ --output sr_dir/ --gpus all
    # the same folder, pipeline parallel (DiT resident across the 8 cards)
    python scripts_wan21/infer_sr_ar.py --lora_dir ... --input lq_dir/ --output sr_dir/ --gpus all \\
        --parallel pp
"""

import argparse
import json
import math
import os
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

# before torch: the 2K VAE decode allocates multi-GB blocks of varying size, which fragments
# the default allocator on 48 GB cards (OOM with GBs reserved but unallocated)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
import torch.nn.functional as F


from sglang.multimodal_gen.runtime.wan21_vsr.autoencoder_kl_wan import AutoencoderKLWan  # noqa: E402
from sglang.multimodal_gen.runtime.wan21_vsr.lora import _LORA_A, ADAPTER_CONFIG_NAME, load_adapter, lora_scale  # noqa: E402
from sglang.multimodal_gen.runtime.wan21_vsr.sr_cond import (  # noqa: E402
    DEFAULT_SR_PROMPT, SAMPLERS, SR_IN_CH, bridge_sigmas, bridge_sigmas_logit_normal, bridge_start,
    bridge_step, bridge_timestep, parse_step_bs,
    build_cond_mask, build_condition_latents, build_model_input, encode_clip_frame, encode_prompt,
    latent_frames, num_latent_frames, per_frame_timestep, plan_windows, stream_latents,
    vae_encode, window_new_latents, window_write_frames,
)
from sglang.multimodal_gen.runtime.wan21_vsr.sparse_attn import SparseConfig  # noqa: E402
from sglang.multimodal_gen.runtime.wan21_vsr.stream_vae import StreamingVAE  # noqa: E402
from tqdm.auto import tqdm  # noqa: E402
from sglang.multimodal_gen.runtime.wan21_vsr.transformer_wan import WanTransformer3DModel  # noqa: E402
from sglang.multimodal_gen.runtime.wan21_vsr.video_io_ffmpeg import (  # noqa: E402
    SequentialReader, VideoWriterFfmpeg, encode_profile, probe_video, remux_like_source,
)
from sglang.multimodal_gen.runtime.wan21_vsr import video_io_ffmpeg as video_io  # noqa: E402

# accurate rounding + full chroma interpolation for every YUV <-> RGB conversion: ffmpeg's
# defaults darken by ~0.6/255 per read -> write round trip (more on 10-bit 4:2:2)
video_io.SWS_FLAGS = video_io.ACCURATE_SWS_FLAGS

# Knobs that must match training. None on the CLI = take them from train_args.json
# (written by train_sr_ar.py next to the checkpoint), else these fallbacks.
RECIPE_KEYS = ("clip_len", "prefix_in_x", "prefix_timestep_zero", "bridge_sigma0", "prompt",
               "max_sequence_length",
               "sparse_attn", "sparse_window", "sparse_shift", "sparse_global_pool",
               "sparse_dense_every", "sparse_keep", "sparse_tile", "sparse_group_tokens",
               "sparse_global_every", "sparse_global_keep", "sparse_global_band",
               "sparse_sta_tile", "sparse_sta_kernel")
RECIPE_DEFAULTS = {
    "clip_len": 33,
    "prefix_in_x": True,
    "prefix_timestep_zero": True,
    "bridge_sigma0": 0.8,
    "prompt": DEFAULT_SR_PROMPT,
    "max_sequence_length": 512,
    # wan21/sparse_attn.py; runs from before sparse attention trained dense
    "sparse_attn": "dense",
    "sparse_window": "30x40",
    "sparse_shift": True,
    "sparse_global_pool": 10,
    "sparse_dense_every": 0,
    "sparse_keep": 0.10,
    "sparse_tile": "9x8",
    "sparse_group_tokens": 1440,
    "sparse_global_every": 0,
    "sparse_global_keep": 0.10,
    "sparse_global_band": 8,
    "sparse_sta_tile": "8x16",
    "sparse_sta_kernel": "3x3",
}
# Step-grid shift when training did not fix it (logit_normal, see the module doc).
SAMPLER_SHIFT_DEFAULT = 2.0
VIDEO_EXTS = "mp4,mov,mkv,avi,webm,m4v,flv,ts,mpg,mpeg,wmv"
# Park continuous VAE caches on the host below this device capacity.
OFFLOAD_AUTO_BELOW_GIB = 64
# --res_bucket 2k: generation sizes of about the pixels of 1440x2560 (95-100 %), one per
# aspect ratio (landscape H x W; the portrait ones are these transposed). Sides are multiples
# of 16 and every frame has a multiple of 16 tokens ((H/16)(W/16) % 16 == 0), so a window's
# token count also suits the FP8 matmuls. Equal area -> equal cost and memory per bucket.
RES_BUCKETS = {
    "2k": [(1920, 1920),   # 1:1
           (1664, 2112),   # 5:4  (1.27)
           (1632, 2176),   # 4:3
           (1536, 2304),   # 3:2
           (1504, 2432),   # 16:10 (1.62)
           (1440, 2560),   # 16:9 (the training 2K)
           (1344, 2688),   # 2:1
           (1248, 2944)],  # 21:9 (2.36)
}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Autoregressive Wan2.1-I2V video SR inference")
    p.add_argument("--model_path", default="/afs-mt/shanhai-ai/liuh/Wan2.1-I2V-14B-720P-Diffusers",
                   help="Wan2.1-I2V diffusers root (vae / text_encoder / tokenizer / image_encoder)")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--transformer_path", help="root holding a 36-ch SR transformer/ (merged export)")
    g.add_argument("--lora_dir", help="<output_dir>/<tag>/lora[_ema] adapter dir")
    p.add_argument("--base_transformer", default=None,
                   help="LoRA base root (default: base_transformer recorded in lora_config.json)")
    p.add_argument("--transformer_subfolder", default="transformer",
                   help="e.g. transformer_ema for the EMA export")
    p.add_argument("--train_args", default=None,
                   help="train_args.json of the run (default: searched above the checkpoint)")

    p.add_argument("--input", required=True,
                   help="LQ video (or HQ with --synthetic_lq_scale), or a directory of them (batch mode)")
    p.add_argument("--output", required=True, help="output .mp4, or a directory in batch mode")
    p.add_argument("--exts", default=VIDEO_EXTS, help="batch mode: video extensions, comma-separated")
    p.add_argument("--overwrite", action="store_true", help="batch mode: redo videos whose output exists")
    p.add_argument("--gpus", default=None,
                   help="batch mode: `0,1,2,3` or `all` -> one worker process per GPU, videos split "
                        "between them. Single-video mode: the first one is used")
    p.add_argument("--max_parallel_loads", type=int, default=2,
                   help="multi-GPU: workers loading models at the same time (host RAM / disk peak)")
    p.add_argument("--parallel", default="dp", choices=["dp", "pp"],
                   help="multi-GPU (--gpus): dp = one worker process per GPU, each with the whole DiT "
                        "(block-offloaded from host RAM on 48 GB cards: 28 GB over PCIe per step and card); "
                        "pp = one process, the DiT blocks split over the GPUs and kept resident, one "
                        "video per GPU in flight, only activations cross the cards (P2P) -- "
                        "wan21/pipeline_parallel.py")
    p.add_argument("--pp_split", default=None,
                   help="pp: blocks per GPU, e.g. 4,5,5,5,5,5,5,6 (default: as even as possible)")
    p.add_argument("--pp_videos_per_gpu", type=int, default=1,
                   help="pp: videos in flight per GPU (2 fills pipeline bubbles if memory allows)")
    p.add_argument("--shard", default=None, help=argparse.SUPPRESS)   # "k/n", set by the launcher
    p.add_argument("--scale", type=float, default=None,
                   help="output = input size * scale, instead of the default 2K bucket "
                        "(--res_bucket none alone = scale 1)")
    p.add_argument("--target_size", default=None, help="HxW output size, instead of the default 2K bucket")
    p.add_argument("--res_bucket", default=None, choices=["none", *RES_BUCKETS],
                   help="default 2k (unless --scale / --target_size / --buckets): the input is resized "
                        "(aspect kept, up or down) to fit the bucket of the nearest aspect ratio, all of "
                        "about the same pixel count (2k: ~1440x2560), edge-padded to it, generated, "
                        "and cropped back; the output is that resized size. No fixed x4 upscale")
    p.add_argument("--buckets", default=None,
                   help="custom bucket list 'HxW,HxW,...' (landscape; the transposes are added)")
    p.add_argument("--pad_mode", default="replicate", choices=["replicate", "reflect"],
                   help="spatial padding up to the generation size (right / bottom)")
    p.add_argument("--warmup_buckets", action="store_true",
                   help="with --compile_blocks: one DiT forward per bucket at load time, so no video "
                        "waits on a compile")
    p.add_argument("--compile_cache_dir", default=None,
                   help="TORCHINDUCTOR_CACHE_DIR (shared by the GPU workers and later runs)")
    p.add_argument("--synthetic_lq_scale", type=float, default=None,
                   help="Bicubic-downscale the input by this factor first (testing on HQ clips)")
    p.add_argument("--max_frames", type=int, default=None)
    p.add_argument("--fps", type=float, default=None, help="default: input fps")
    # output encode: format / colour tags follow the input (wan21/video_io_ffmpeg.py)
    p.add_argument("--crf", type=float, default=12,
                   help="x264 / x265 CRF (ignored with --video_bitrate). 12 ~ visually lossless at 2K "
                        "(roughly 40-100 Mbps at 30 fps, content-dependent); 16 ~ half of that")
    p.add_argument("--video_bitrate", default=None,
                   help="fixed bitrate instead of CRF, e.g. 60M (2K 30 fps: 50-80M is a safe range)")
    p.add_argument("--x264_preset", default="slow", help="x264 / x265 -preset")
    p.add_argument("--no_audio", action="store_true",
                   help="do not copy the input's audio (default: stream-copied, cut to --max_frames)")
    p.add_argument("--color_fix", default="mean_std", choices=["mean_std", "mean", "none"],
                   help="per-frame, per-RGB-channel global affine pulling the output's mean (and std) "
                        "to the bicubic-upsampled LQ's. Stats are taken on 1/8-scale versions, so "
                        "only the tone moves, not the texture")
    p.add_argument("--color_fix_max_gain", type=float, default=1.5,
                   help="mean_std: std gain clamped to [1/g, g] (guards near-flat frames)")

    p.add_argument("--reference", default=None,
                   help="Already super-resolved frame 0 (image, any size; resized to the output "
                        "size). Pinned as a 1-latent I2V keyframe of chunk 0, so the clip continues "
                        "its texture. Must show the same content as LQ frame 0. Single-video mode only")
    p.add_argument("--n_prefix_latents", type=int, default=2, choices=[2, 3],
                   help="Window overlap in latents: the previous window's last 2 / 3 output "
                        "latents (8 / 12 frames) are the next window's history. 2 = stride 7 "
                        "latents (28 frames), 3 = stride 6 (24 frames, more context, ~17%% more "
                        "windows). Must be one the model was trained on")
    p.add_argument("--num_inference_steps", type=int, default=None,
                   help="default: the run's val_steps (train_args.json; 20 for the current teacher), "
                        "else 10. A distilled student's grid sets it")
    p.add_argument("--step_grid", default="auto", choices=["auto", "logit_normal", "shift", "custom"],
                   help="auto = the grid matching the training draw of b (see the module doc), or the "
                        "student grid of a distill_sr_dmd.py run; custom = --step_bs")
    p.add_argument("--step_bs", default=None,
                   help="--step_grid custom: bridge coordinates b of the steps, '1,0.5,0.25' (noise "
                        "levels s0*b = 0.6/0.3/0.15 at s0 0.6); 0 is appended, sets the step count")
    p.add_argument("--sampler", default=None, choices=list(SAMPLERS),
                   help="euler = the ODE step (multi-step models); renoise = predict x0, put it back "
                        "on the bridge with fresh noise (DMD students). Default: the run's "
                        "(distill_sampler in train_args.json), else euler")
    p.add_argument("--flow_shift", type=float, default=None,
                   help="Shift of the `shift` grid. Default: the trained shift for a "
                        f"uniform_shift run, else {SAMPLER_SHIFT_DEFAULT}")
    p.add_argument("--logit_mean", type=float, default=None, help="`logit_normal` grid; default: trained")
    p.add_argument("--logit_std", type=float, default=None, help="`logit_normal` grid; default: trained")
    p.add_argument("--guidance_scale", type=float, default=1.0,
                   help="CFG on the prompt / CLIP tokens (2 DiT forwards per step); 1 = off, as trained "
                        "and validated. The LQ in y is never dropped")
    p.add_argument("--cfg_uncond", default="text", choices=["text", "clip", "both"],
                   help="what the unconditional branch drops: the prompt (empty-prompt T5), the CLIP "
                        "tokens (mid-gray frame) or both (rarest in training)")
    p.add_argument("--seed", type=int, default=42)
    # Recipe knobs stay None unless passed, so resolve_recipe() can tell "not given"
    # (take it from train_args.json) from "given, and it disagrees with training".
    for k in RECIPE_KEYS:
        if isinstance(RECIPE_DEFAULTS[k], bool):
            p.add_argument(f"--{k}", default=None, action=argparse.BooleanOptionalAction)
        else:
            p.add_argument(f"--{k}", default=None, type=type(RECIPE_DEFAULTS[k]))
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--vae_tiling", action="store_true",
                   help="Spatial tiling for the reference encode only; the stream is untiled")
    p.add_argument("--device", default=None)

    # memory / speed (do not change the result, except FP8 rounding)
    p.add_argument("--dit-layerwise-offload", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--dit-offload-prefetch-size", type=float, default=1)
    p.add_argument("--pin-cpu-memory", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--vae_cache_offload", default="auto", choices=["auto", "none", "cpu"],
                   help="cpu = park each stream VAE's conv caches (several GB at 2K) in pinned host RAM "
                        "while the other stage runs (LQ encode / DiT / output decode); exact. "
                        f"auto = cpu below {OFFLOAD_AUTO_BELOW_GIB} GB of device memory, else none")
    p.add_argument("--vae_stream_tiling", default="none", choices=["none", "decode", "both"],
                   help="spatial tiles for the stream VAE (wan21/stream_vae.py; each tile keeps its own conv "
                        "caches, overlaps cross-faded): decode = the output decode only (the DiT input is "
                        "unchanged), both = the LQ encode too (changes the DiT's condition slightly). At 2K one "
                        "untiled decoder call nearly fills a 48 GB card. Not exact (tile seams)")
    p.add_argument("--vae_tile", type=int, default=960, help="--vae_stream_tiling: tile side in pixels")
    p.add_argument("--vae_tile_overlap", type=int, default=128,
                   help="--vae_stream_tiling: overlap between tiles in pixels (cross-faded)")
    p.add_argument("--fp8_linears", action="store_true",
                   help="torchao FP8 block linears, as in training (sm89 / sm90; use with --compile_blocks). "
                        "Generation size is then padded to multiples of 64")
    p.add_argument("--infer_chunk_tokens", type=int, default=28800,
                   help="cross-attn + FFN of each block in chunks of this many tokens (same output, "
                        "lower peak memory; 28800 = 2 frames at 2K, as distill_sr_dmd.py's validation; "
                        "without it a 2K window's FFN intermediate is ~3.6 GB, ~7 GB fp32 with FP8); 0 = off")
    p.add_argument("--compile_blocks", action="store_true",
                   help="torch.compile each block (first window of each new shape compiles)")

    # diagnostics (defaults = the trained behaviour)
    p.add_argument("--clip_frame", default="first", choices=["first", "mid", "last", "null"],
                   help="CLIP image tokens from the window's first LQ frame (trained), its middle / "
                        "last frame, or the mid-gray null frame of --clip_dropout")
    p.add_argument("--prefix_mode", default="carry", choices=["carry", "gt", "none"],
                   help="history of windows >= 1: the previous output (trained), the GT latents "
                        "(--gt_video, oracle), or none (window restored from the LQ alone)")
    p.add_argument("--gt_video", default=None, help="--prefix_mode gt: the HQ video, same size as the output")
    return p.parse_args(argv)


def _search_train_args(start):
    start = Path(start).resolve()
    for d in [start, *start.parents][:4]:
        cand = d / "train_args.json"
        if cand.is_file():
            return str(cand)
    return None


def resolve_lora_base(args, recorded):
    """Resolve the merged base without depending on the source repository checkout."""
    if args.base_transformer:
        return args.base_transformer
    if not recorded or os.path.isdir(recorded):
        return recorded
    raise ValueError(f"Recorded base does not exist: {recorded}; set base_transformer explicitly")


def _teacher_export_recipe(export_dir):
    """train_args.json of the teacher behind a distill_sr_dmd.py merged export
    (outputs_wan21/teachers/<slug>): its DONE file names the teacher LoRA it was merged
    from (relative to the repo root when the trainer ran from there)."""
    done = Path(export_dir) / "DONE"
    if not done.is_file():
        return None
    own = Path(export_dir) / "train_args.json"
    if own.is_file():
        return str(own)
    src = done.read_text().strip().splitlines()
    if not src:
        return None
    for cand in (Path(src[0]), Path(export_dir) / src[0]):
        if cand.exists():
            return _search_train_args(cand)
    return None


def find_train_args(args):
    if args.train_args:
        return args.train_args
    path = _search_train_args(args.lora_dir or args.transformer_path)
    if path:
        return path
    # merged teacher export: outputs_wan21/teachers/<slug> has no train_args.json above it
    # (the defaults would be s0 0.8 + dense attention), so follow DONE to the teacher run
    if args.transformer_path:
        path = _teacher_export_recipe(args.transformer_path)
    elif args.lora_dir:
        # a DMD student adapter copied away from its run: its base is the teacher export
        try:
            with open(os.path.join(args.lora_dir, ADAPTER_CONFIG_NAME)) as f:
                base = resolve_lora_base(args, json.load(f).get("base_transformer"))
        except OSError:
            base = None
        path = _teacher_export_recipe(base) if base else None
    if path:
        print(f"[Infer] no train_args.json next to the checkpoint: teacher recipe via the merged export")
    return path


def is_distill_teacher_export(args):
    """--transformer_path is outputs_wan21/teachers/<slug>, the merged teacher
    distill_sr_dmd.py writes as the student's base (marked by its DONE file)."""
    if not args.transformer_path:
        return False
    return (Path(args.transformer_path).resolve() / "DONE").is_file()


def resolve_recipe(args):
    path = find_train_args(args)
    trained = {}
    if path:
        with open(path) as f:
            trained = json.load(f)
        print(f"[Infer] recipe from {path}")
    for k in RECIPE_KEYS:
        if getattr(args, k) is None:
            setattr(args, k, trained.get(k, RECIPE_DEFAULTS[k]))
        elif k in trained and trained[k] != getattr(args, k):
            print(f"[Infer] WARNING --{k}={getattr(args, k)!r} differs from training ({trained[k]!r})")
    trained_prefix = trained.get("prefix_latents")
    if args.n_prefix_latents < 2:
        raise SystemExit("--n_prefix_latents is the carry prefix of chunks >= 1: 2 (5 frames) or "
                         "3 (9 frames); a 1-latent prefix is the --reference keyframe")
    if trained_prefix is not None and args.n_prefix_latents not in trained_prefix:
        print(f"[Infer] WARNING n_prefix_latents={args.n_prefix_latents} was never trained "
              f"(trained: {trained_prefix})")
    if trained_prefix is not None and args.reference and 1 not in trained_prefix:
        print("[Infer] WARNING --reference needs prefix_latents 1, never trained "
              f"(trained: {trained_prefix})")
    if trained_prefix is not None and not args.reference and 0 not in trained_prefix:
        print("[Infer] WARNING the model never trained the no-prefix first chunk")
    # Runs older than --timestep_sampling trained on shift(U); with no train_args.json
    # at all, assume the current trainer.
    sampling = trained.get("timestep_sampling", "uniform_shift") if trained else "logit_normal"
    # distill_sr_dmd.py runs record the student grid / sampler they were trained for
    distill_bs, distill_sampler = trained.get("distill_step_bs"), trained.get("distill_sampler")
    if distill_bs and is_distill_teacher_export(args):
        # <dmd run>/teacher is the merged multi-step teacher: the run's train_args.json
        # (found one level up) is its recipe, but the student grid / sampler are not its own
        print("[Infer] DMD teacher export: student grid / sampler of the run ignored "
              "(teacher recipe: multi-step, euler)")
        distill_bs = distill_sampler = None
    if not distill_bs and args.lora_dir:
        # a student adapter copied away from its run: lora_config.json keeps the grid
        cfg_path = os.path.join(args.lora_dir, ADAPTER_CONFIG_NAME)
        with open(cfg_path) as f:
            lcfg = json.load(f)
        distill_bs = lcfg.get("distill_step_bs")
        if distill_bs:
            # adapters from before distill_sampler was recorded: euler (renoise leaves dirty
            # dense texture even on renoise-trained students, docs/dmd_distill.md §10.3)
            distill_sampler = lcfg.get("distill_sampler", "euler")
            if not trained:
                print(f"[Infer] WARNING DMD student without train_args.json: grid from {cfg_path}, the "
                      "other recipe keys are defaults -- pass --train_args <dmd run>/train_args.json")
    if args.step_grid == "auto" and distill_bs:
        args.step_grid, args.step_bs = "custom", distill_bs
        print(f"[Infer] distilled student: grid b = {args.step_bs}")
    if args.sampler is None:
        args.sampler = distill_sampler or "euler"
    if args.step_grid == "custom":
        if not args.step_bs:
            raise SystemExit("--step_grid custom needs --step_bs (e.g. 1,0.5,0.25)")
        args.num_inference_steps = len(parse_step_bs(args.step_bs)) - 1
    elif args.num_inference_steps is None:
        # what the run validated with (the teacher's baseline: 20 steps), else 10
        args.num_inference_steps = int(trained.get("val_steps") or 10)
    if args.step_grid == "auto":
        args.step_grid = "shift" if sampling == "uniform_shift" else "logit_normal"
    if args.logit_mean is None:
        args.logit_mean = trained.get("logit_mean", -0.3)
    if args.logit_std is None:
        args.logit_std = trained.get("logit_std", 1.0)
    if sampling == "uniform_shift":
        shift = trained.get("flow_shift", 5.0)
        if args.flow_shift is None:
            args.flow_shift = shift
        elif args.flow_shift != shift:
            print(f"[Infer] WARNING --flow_shift={args.flow_shift} differs from training ({shift}, "
                  "uniform_shift: the trained timestep density)")
    elif args.flow_shift is None:
        args.flow_shift = SAMPLER_SHIFT_DEFAULT
    if (args.step_grid != "custom" and trained.get("val_steps")
            and trained["val_steps"] != args.num_inference_steps):
        print(f"[Infer] note: --num_inference_steps {args.num_inference_steps}, training validated "
              f"with {trained['val_steps']} steps")


@torch.no_grad()
def merge_lora_inplace(model, adapter_sd, scale, device):
    """Fold the adapter into `model`'s weights in place (same math as
    wan21.lora.merge_lora_state_dict: W + scale * B @ A in fp32, rounded to W's dtype; the
    non-LoRA adapter tensors -- full-train modules -- overwrite the base ones). In place, so
    the host never holds a second 28 GB copy of the DiT (matters with one process per GPU);
    the matmuls run on `device`."""
    named = dict(model.named_parameters())
    named.update(dict(model.named_buffers()))
    n_lora = n_full = 0
    for k, v in adapter_sd.items():
        m = _LORA_A.match(k)
        if m:
            prefix, adapter = m.group("prefix"), m.group("adapter")
            b = adapter_sd[f"{prefix}.lora_B.{adapter}.weight"]
            w = named[f"{prefix}.weight".replace(".base_layer.", ".")]
            delta = b.to(device, torch.float32) @ v.to(device, torch.float32)
            w.data.copy_((w.data.to(device, torch.float32) + scale * delta).to(w.dtype))
            n_lora += 1
        elif ".lora_" not in k:
            key = k.replace(".base_layer.", ".")
            if key not in named:
                raise KeyError(f"adapter tensor {k} has no counterpart in the base weights")
            if named[key].shape != v.shape:
                raise ValueError(f"adapter tensor {k} {tuple(v.shape)} vs base {tuple(named[key].shape)}")
            named[key].data.copy_(v.to(named[key].dtype))
            n_full += 1
    return n_lora, n_full


def load_transformer(args, dtype, device):
    """The 36-ch SR transformer on the CPU (LoRA merged in place)."""
    if args.transformer_path:
        model = WanTransformer3DModel.from_pretrained(
            args.transformer_path, subfolder=args.transformer_subfolder, torch_dtype=dtype,
            low_cpu_mem_usage=True)
    else:
        adapter_sd, cfg = load_adapter(args.lora_dir)
        base = resolve_lora_base(args, cfg["base_transformer"])
        print(f"[Infer] LoRA {args.lora_dir} on base {base} (scale {lora_scale(cfg):.3f})")
        model = WanTransformer3DModel.from_pretrained(base, subfolder="transformer", torch_dtype=dtype,
                                                      low_cpu_mem_usage=True)
        n_lora, n_full = merge_lora_inplace(model, adapter_sd, lora_scale(cfg), device)
        print(f"[Infer] merged {n_lora} LoRA layers + {n_full} full-train tensors")
        del adapter_sd
    if model.config.in_channels != SR_IN_CH:
        raise ValueError(f"transformer has in_channels={model.config.in_channels}, expected {SR_IN_CH} "
                         "(native I2V layout; 52-ch exports of the old layout are not compatible)")
    return model


# ffprobe codec -> encoder; anything else (ProRes, DNxHD, VP9 ...) is written as x264
_SR_ENCODERS = {"h264": "libx264", "hevc": "libx265"}
# pixel formats x264 / x265 encode directly
_SR_PIX_FMTS = {"yuv420p", "yuvj420p", "yuv422p", "yuvj422p", "yuv444p", "yuvj444p",
                "yuv420p10le", "yuv422p10le", "yuv444p10le"}


def fill_color_tags(meta):
    """Make the colour tags explicit. Missing primaries / transfer follow the matrix when
    that is tagged; a fully untagged source gets what players assume for the SOURCE size
    (bt601 below 720 lines, bt709 from 720 up). Readers decode with that matrix and the
    output is tagged with it -- an untagged 2K output would otherwise be shown as bt709
    whatever the source was (the classic SD -> HD hue shift)."""
    meta = dict(meta)
    cs = meta.get("color_space")
    if not cs:
        cs = meta["color_space"] = "bt709" if meta["height"] >= 720 else "smpte170m"
    family = ("bt709" if "709" in cs else "bt2020" if "2020" in cs
              else "smpte170m" if any(k in cs for k in ("170m", "601", "470")) else None)
    if family and not meta.get("color_primaries"):
        meta["color_primaries"] = family
    if family and not meta.get("color_transfer"):
        meta["color_transfer"] = "bt709" if family == "bt2020" else family   # SDR bt2020 uses the 709 curve
    return meta


def sr_encode_profile(meta, args, output_ext=".mp4"):
    """The input's format (codec family, pixel format / range, colour matrix + tags, SAR)
    at a rate suited to the upscaled output: the input's own bitrate is far too low for
    4x the pixels, so CRF (default) or an explicit --video_bitrate."""
    vcodec = _SR_ENCODERS.get(meta["codec_name"], "libx264")
    pix_fmt = meta["pix_fmt"]
    if pix_fmt not in _SR_PIX_FMTS:
        sub = "444" if "444" in pix_fmt else "422" if "422" in pix_fmt else "420"
        pix_fmt = f"yuv{sub}p" + ("10le" if meta["is_high_bit"] else "")
    codec_opts = {"preset": args.x264_preset}
    crf = args.crf
    if output_ext == ".webm":
        vcodec = "libvpx-vp9"
        codec_opts = {} if args.video_bitrate else {"b:v": "0"}
    elif output_ext in (".mpg", ".mpeg", ".wmv"):
        vcodec = "wmv2" if output_ext == ".wmv" else "mpeg2video"
        pix_fmt = "yuv420p"
        # These encoders use a quantizer (2..31) instead of CRF (0..51).
        codec_opts = {} if args.video_bitrate else {"q:v": round(2 + 29 * crf / 51)}
        crf = None
    elif output_ext == ".flv":
        vcodec = "libx264"
    profile = encode_profile(meta, vcodec=vcodec, pix_fmt=pix_fmt,
                             codec_opts=codec_opts,
                             field_order="progressive", field_order_kwargs={})
    profile["bit_rate"] = args.video_bitrate or None
    profile["crf"] = None if args.video_bitrate else crf
    return profile


class LQReader:
    """Frames by index, decoded with ffmpeg in one forward pass (host memory stays at one
    chunk however long the video is), YUV -> RGB with the source's colour matrix (the one
    the output is encoded with). Requests must move forward (a small overlap is served
    from a lookback buffer). `synthetic_scale` bicubic-downscales every frame first, for
    testing on HQ clips."""

    def __init__(self, path, max_frames=None, synthetic_scale=None, lookback=16):
        frame_limit = max_frames if os.getenv("SGLANG_WAN21_VSR_MEDIA_OPT") == "1" else None
        self.meta = fill_color_tags(probe_video(str(path), frame_limit=frame_limit)
                                    if frame_limit else probe_video(str(path)))
        # pad_tail: nb_frames can count samples an edit list hides; the few missing tail
        # frames are repeated while reading and not written (see `decoded`)
        self.reader = SequentialReader(self.meta, lookback=lookback, pad_tail=8)
        self.fps = float(self.meta["fps"])
        n = self.meta["num_frame"]
        self.num_frames = n if max_frames is None else min(n, max_frames)
        self.synthetic_scale = synthetic_scale
        self.height, self.width = self.meta["height"], self.meta["width"]
        if synthetic_scale:
            self.height, self.width = round(self.height / synthetic_scale), round(self.width / synthetic_scale)

    def get(self, idx):
        """-> uint8 [len(idx), H, W, 3] CPU tensor."""
        idx = list(idx)
        lo, hi = min(idx), max(idx) + 1
        block = self.reader.read_range(lo, hi)
        if len(idx) != hi - lo or idx != list(range(lo, hi)):
            block = block[[i - lo for i in idx]]
        frames = torch.from_numpy(block)
        if not self.synthetic_scale:
            return frames
        x = frames.permute(0, 3, 1, 2).float()
        x = F.interpolate(x, size=(self.height, self.width), mode="bicubic", align_corners=False, antialias=True)
        return x.round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).contiguous()

    @property
    def decoded(self):
        """Frames the decoder actually produced (num_frames until it ended early)."""
        d = self.reader.decoded
        return self.num_frames if d is None else min(d, self.num_frames)

    def close(self):
        self.reader.close()


def _tone_stats(x):
    """(C, T, H, W) -> per-frame, per-channel (mean, std), each (C, T), on a 1/8-scale
    version: the global tone without the fine texture the SR adds."""
    c, t, h, w = x.shape
    small = F.interpolate(x.float().permute(1, 0, 2, 3), size=(max(1, h // 8), max(1, w // 8)), mode="area")
    small = small.permute(1, 0, 2, 3).flatten(2)
    return small.mean(-1), small.std(-1)


def color_fix(sr, ref_mean, ref_std, mode, max_gain):
    """Per-frame, per-channel affine on (C, T, H, W) pixels: out = (sr - m) * g + m_ref,
    g = std_ref / std (mean_std) or 1 (mean). Global per frame, so texture is untouched
    (only scaled by g, which stays near 1)."""
    if mode == "none":
        return sr
    m, sd = _tone_stats(sr)
    if mode == "mean":
        g = torch.ones_like(m)
    else:
        eps = 0.01   # ~1.3 / 255 in [-1, 1] units: flat (e.g. black) frames keep g ~ 1
        g = ((ref_std + eps) / (sd + eps)).clamp(1 / max_gain, max_gain)
    return (sr.float() - m[..., None, None]) * g[..., None, None] + ref_mean[..., None, None]


def default_device():
    """MUSA (S5000) when torch_musa is installed, else CUDA (L20 / L40S), else CPU."""
    try:
        import torch_musa  # noqa: F401
        if torch.musa.is_available():
            return "musa"
    except ImportError:
        pass
    return "cuda" if torch.cuda.is_available() else "cpu"


def u8_to_bcfhw(frames_u8, device):
    """uint8 [T, H, W, 3] -> float (1, 3, T, H, W) in [-1, 1] on device."""
    x = frames_u8.to(device).permute(3, 0, 1, 2).unsqueeze(0).float()
    return x / 127.5 - 1.0


def fit_pixels(x, out_hw, gen_hw, pad_mode="replicate"):
    """(B, C, F, H, W) -> bicubic to the output size (antialiased when shrinking), then
    padded right / bottom to the generation size (`pad_mode`), clamped to [-1, 1]. Resizing
    straight to the padded size would stretch the picture and the crop back would cut off
    its bottom / right rows."""
    b, c, f, h, w = x.shape
    if (h, w) != tuple(out_hw):
        y = x.permute(0, 2, 1, 3, 4).reshape(b * f, c, h, w)
        y = F.interpolate(y, size=tuple(out_hw), mode="bicubic", align_corners=False,
                          antialias=out_hw[0] < h or out_hw[1] < w)
        x = y.reshape(b, f, c, *out_hw).permute(0, 2, 1, 3, 4)
    dh, dw = gen_hw[0] - out_hw[0], gen_hw[1] - out_hw[1]
    if dh or dw:
        if pad_mode == "reflect" and (dh >= out_hw[0] or dw >= out_hw[1]):
            pad_mode = "replicate"   # reflect needs pad < side
        x = F.pad(x, (0, dw, 0, dh, 0, 0), mode=pad_mode)
    return x.clamp(-1, 1)


def parse_buckets(args):
    """[(H, W), ...] generation sizes of the bucket mode (landscape ones + their transposes),
    or None without --res_bucket / --buckets."""
    if args.buckets:
        base = [tuple(map(int, b.lower().split("x"))) for b in args.buckets.split(",") if b.strip()]
    elif args.res_bucket != "none":
        base = RES_BUCKETS[args.res_bucket]
    else:
        return None
    for h, w in base:
        if h % 16 or w % 16 or (h // 16) * (w // 16) % 16:
            raise SystemExit(f"bucket {h}x{w}: sides must be multiples of 16 with (H/16)*(W/16) % 16 == 0")
    out = []
    for h, w in base:
        for b in ((h, w), (w, h)):
            if b not in out:
                out.append(b)
    return out


def pick_bucket(h, w, buckets):
    """(output size, generation size) for an h x w input: the bucket of the nearest aspect
    ratio (in log), the picture resized to fit inside it with its aspect kept (up or down;
    even sides), the rest edge-padded right / bottom and cropped off again."""
    bh, bw = min(buckets, key=lambda b: (abs(math.log((b[1] / b[0]) / (w / h))), -b[0] * b[1]))
    s = min(bh / h, bw / w)
    oh, ow = min(bh, max(2, 2 * round(h * s / 2))), min(bw, max(2, 2 * round(w * s / 2)))
    return (oh, ow), (bh, bw)


def reflect_index(i, n):
    """Frame index i of an n-frame video, mirrored past the end (n-2, n-3, ..., then back
    up again for videos shorter than the padding): fills the last window to full length."""
    if n <= 1 or i < n:
        return min(i, n - 1)
    period = 2 * (n - 1)
    i %= period
    return i if i < n else period - i


def _mem_mod(device):
    return getattr(torch, device.type, None) if device.type != "cpu" else None


# ──────────────────────────────────────────────────────────────────────────────
# Engine: models loaded once, then any number of videos
# ──────────────────────────────────────────────────────────────────────────────

def _offload_vae_cache(policy, vae):
    if policy == "auto":
        mem = _mem_mod(vae.device)
        total = mem.get_device_properties(vae.device).total_memory / 2**30 if mem else 0
        policy = "cpu" if mem and total < OFFLOAD_AUTO_BELOW_GIB else "none"
        print(f"[Infer] --vae_cache_offload auto -> {policy}")
    return policy == "cpu"


class Engine:
    """Models on `device`, then any number of videos. Pipeline parallel (--parallel pp):
    `pp_devices` = the GPUs the DiT blocks are split over (wan21/pipeline_parallel.py); the
    first Engine builds the pipeline, the others (`shared` = that Engine, one per further
    home GPU) only load their own VAE / CLIP and reuse its DiT and prompt embeddings."""

    def __init__(self, args, device, pp_devices=None, shared=None):
        from transformers import AutoTokenizer, CLIPImageProcessor, CLIPVisionModel, UMT5EncoderModel

        self.args, self.device = args, device
        self.vae_device = device
        secondary = os.getenv("SGLANG_WAN21_VSR_VAE_DEVICE")
        if secondary is not None:
            index = int(secondary)
            if (args.vae_stream_tiling != "decode" or pp_devices or shared is not None
                    or not 0 <= index < torch.cuda.device_count() or index == device.index):
                raise ValueError("VAE_DEVICE requires a separate visible GPU and tiled decode")
            self.vae_device = torch.device("cuda", index)
        self.dtype = dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
        mem = _mem_mod(device)
        self.pp = shared.pp if shared is not None else None

        if shared is not None:
            self.prompt_embeds = shared.prompt_embeds.to(device)
            self.empty_prompt_embeds = (None if shared.empty_prompt_embeds is None
                                        else shared.empty_prompt_embeds.to(device))
        else:
            def generate_prompts():
                tokenizer = AutoTokenizer.from_pretrained(args.model_path, subfolder="tokenizer")
                encoder = UMT5EncoderModel.from_pretrained(
                    args.model_path, subfolder="text_encoder", torch_dtype=dtype
                ).to(device).eval()
                positive = encode_prompt(tokenizer, encoder, args.prompt, args.max_sequence_length, device, dtype)
                empty = (encode_prompt(tokenizer, encoder, "", args.max_sequence_length, device, dtype)
                         if args.guidance_scale != 1.0 else None)
                return positive, empty

            started = time.monotonic()
            cache = os.getenv("SGLANG_WAN21_VSR_STARTUP_CACHE")
            if cache:
                from .startup_cache import load_prompts

                self.prompt_embeds, self.empty_prompt_embeds = load_prompts(
                    cache, args, device, dtype, generate_prompts)
            else:
                self.prompt_embeds, self.empty_prompt_embeds = generate_prompts()
            print(f"[Wan21VSR] prompt ready in {time.monotonic() - started:.3f}s", flush=True)
        if mem:
            mem.empty_cache()
        self.vae = AutoencoderKLWan.from_pretrained(args.model_path, subfolder="vae",
                                                    torch_dtype=dtype).to(self.vae_device).eval()
        if args.vae_stream_tiling == "decode" and os.getenv("SGLANG_WAN21_VSR_VAE_EXPERIMENT"):
            from .vae_experiments import configure_vae_experiments

            configure_vae_experiments(self.vae)
        if args.vae_tiling:
            self.vae.enable_tiling()
        self.image_encoder = CLIPVisionModel.from_pretrained(args.model_path, subfolder="image_encoder",
                                                             torch_dtype=torch.float32).to(self.vae_device).eval()
        self._active_vae_device = self.vae_device
        self.image_processor = CLIPImageProcessor.from_pretrained(args.model_path, subfolder="image_processor")
        if pp_devices or shared is not None:
            # pipeline parallel: load CLIP's kernels while the card is still empty -- loaded lazily
            # later, the driver may find no memory left next to the VAE / DiT stage
            with torch.no_grad():
                encode_clip_frame(self.image_encoder, self.image_processor,
                                  torch.zeros(1, 3, 224, 224, device=device), device, dtype)

        if shared is not None:
            self.transformer = self.dit = shared.transformer
            self.vae_cache_offload = shared.vae_cache_offload
            self.buckets = shared.buckets
        else:
            started = time.monotonic()
            if cache and args.lora_dir and not args.transformer_path:
                from .startup_cache import load_merged

                transformer = load_merged(cache, args, dtype, device, WanTransformer3DModel,
                                          lambda: load_transformer(args, dtype, device))
            else:
                transformer = load_transformer(args, dtype, device)
            print(f"[Wan21VSR] merged transformer ready in {time.monotonic() - started:.3f}s", flush=True)
            if args.fp8_linears:
                from sglang.multimodal_gen.runtime.wan21_vsr.speedup import enable_fp8
                print(f"[Infer] FP8 (torchao tensorwise) on {enable_fp8(transformer)} block linears")
            if args.dit_layerwise_offload and not pp_devices:
                # Configure from CPU weights, without a full-model GPU allocation.
                with torch.cuda.device(device):
                    transformer.configure_layerwise_offload(args)
                    for manager in transformer.layerwise_offload_managers:
                        manager.release_all()
                    for name, child in transformer.named_children():
                        if name != "blocks":
                            child.to(device)
                    for tensor in list(transformer.parameters(recurse=False)) + list(
                        transformer.buffers(recurse=False)
                    ):
                        tensor.data = tensor.data.to(device)
            elif not pp_devices:
                transformer.to(device)
            self.vae_cache_offload = _offload_vae_cache(args.vae_cache_offload, self.vae)
            self.transformer = transformer.eval()
            self.dit = self.transformer   # what the sampler calls (CFG wrapper below)
            sparse_cfg = SparseConfig.from_args(args)
            sparse_layers = transformer.enable_sparse_attention(sparse_cfg)
            transformer.set_infer_chunk_tokens(args.infer_chunk_tokens)
            print(f"[Infer] self-attention: {sparse_cfg.describe()}"
                  + (f" ({len(sparse_layers)} of {len(transformer.blocks)} blocks sparse)" if sparse_layers else ""))
            self.buckets = parse_buckets(args)
            if self.buckets:
                print(f"[Infer] {len(self.buckets)} resolution buckets: "
                      + " ".join(f"{h}x{w}" for h, w in self.buckets))
            if args.compile_blocks:
                import importlib; importlib.import_module("torch._dynamo")  # NOT `import torch._dynamo`: that makes `torch` local to __init__ and breaks every earlier use when --compile_blocks is off
                from sglang.multimodal_gen.runtime.wan21_vsr.speedup import compile_blocks
                print(f"[Infer] torch.compile on {compile_blocks(transformer)} block forwards")
                # One block graph per (generation size, kind of attention layer): every window is
                # full length with a per-frame timestep, so the size is the only shape that varies.
                # All blocks share one code object, so this is what counts against recompile_limit.
                kinds = len({sparse_cfg.canonical_layer(i) for i in range(len(transformer.blocks))})
                # pipeline parallel: the graphs are per device too (one stage's blocks each)
                n_dev = len(pp_devices) if pp_devices else 1
                if n_dev > 1:
                    torch._dynamo.config.recompile_limit = max(
                        torch._dynamo.config.recompile_limit, (len(self.buckets) or 4) * kinds * n_dev + 8)
                    torch._dynamo.config.accumulated_recompile_limit = max(
                        torch._dynamo.config.accumulated_recompile_limit,
                        torch._dynamo.config.recompile_limit * 4)
                limit = torch._dynamo.config.recompile_limit
                if self.buckets:
                    need = len(self.buckets) * kinds * n_dev
                    print(f"[Infer] compile budget: {len(self.buckets)} buckets x {kinds} attention kinds "
                          + (f"x {n_dev} devices " if n_dev > 1 else "")
                          + f"= {need} block graphs (recompile_limit {limit})")
                    if need > limit:
                        raise SystemExit(f"{need} block graphs exceed torch._dynamo recompile_limit {limit}: "
                                         f"use fewer --buckets")
                else:
                    print(f"[Infer] compile: {kinds} block graphs per output size (recompile_limit {limit}); "
                          f"--res_bucket keeps the number of sizes bounded")
            if pp_devices:
                from sglang.multimodal_gen.runtime.wan21_vsr.pipeline_parallel import PipelineDiT
                t0 = time.time()
                self.pp = PipelineDiT(transformer, pp_devices, args.pp_split)
                self.transformer = self.dit = self.pp
                print(f"[Infer] pipeline parallel over {len(pp_devices)} GPUs ({self.pp.describe()}) "
                      f"| {time.time() - t0:.0f}s", flush=True)
        if mem:
            mem.empty_cache()

        s0 = args.bridge_sigma0
        if args.step_grid == "custom":
            self.b_grid = parse_step_bs(args.step_bs)
            grid_desc = f"custom b={args.step_bs}"
        elif args.step_grid == "logit_normal":
            self.b_grid = bridge_sigmas_logit_normal(args.num_inference_steps, args.logit_mean, args.logit_std)
            grid_desc = f"logit_normal({args.logit_mean}, {args.logit_std})"
        else:
            self.b_grid = bridge_sigmas(args.num_inference_steps, args.flow_shift)
            grid_desc = f"shift {args.flow_shift}"
        self.steps = [
            (float(b), float(bn), torch.tensor([bridge_timestep(float(b), s0)], device=device))
            for b, bn in zip(self.b_grid, self.b_grid[1:])
        ]
        if self.pp is None and args.guidance_scale == 1.0:
            # The serving recipe fixes the merged weights and prompt for this worker.
            with torch.no_grad():
                self.projected_text = self.transformer.condition_embedder.text_embedder(self.prompt_embeds)
        if args.guidance_scale != 1.0:
            from sglang.multimodal_gen.runtime.wan21_vsr.dmd import CFGModel
            null_img = encode_clip_frame(self.image_encoder, self.image_processor,
                                         torch.zeros(1, 3, 224, 224, device=device), device, dtype)
            self.dit = CFGModel(self.transformer, args.guidance_scale, self.empty_prompt_embeds, null_img,
                                args.cfg_uncond)
            print(f"[Infer] CFG {args.guidance_scale} (uncond drops {args.cfg_uncond}), 2 forwards per step")
        print(f"[Infer] step grid {grid_desc}, sampler {args.sampler}, noise levels s0*b: "
              + " ".join(f"{s0 * float(b):.3f}" for b in self.b_grid))
        if shared is None and args.warmup_buckets and args.compile_blocks and self.buckets:
            from sglang.multimodal_gen.runtime.wan21_vsr.pipeline_parallel import HomeLock
            with HomeLock(self.pp, device):
                self.warmup()

    def place_vae_and_clip(self, device):
        """Select the request's device while the worker holds its request lock."""
        if self._active_vae_device == device:
            return
        # A partial move (for example an OOM halfway through CLIP) must retry
        # both full modules on the next request, including a switch back.
        self._active_vae_device = None
        self.vae.to(device)
        self.image_encoder.to(device)
        self.vae_cache_offload = _offload_vae_cache(self.args.vae_cache_offload, self.vae)
        self._active_vae_device = device

    def home_released(self):
        """Context: give up the home card's lock (pipeline parallel) around a host-side wait."""
        from sglang.multimodal_gen.runtime.wan21_vsr.pipeline_parallel import HomeLock
        return HomeLock(self.pp, self.device).released()

    @torch.no_grad()
    def warmup(self):
        """One DiT forward per bucket (full window, per-frame timestep with the carry prefix,
        as in run()): compiles every block graph up front."""
        args, device, dtype = self.args, self.device, self.dtype
        n_lat = num_latent_frames(args.clip_len)
        img = encode_clip_frame(self.image_encoder, self.image_processor,
                                torch.zeros(1, 3, 224, 224, device=device), device, dtype)
        ts = per_frame_timestep(torch.tensor([500.0], device=device), 1, n_lat, args.n_prefix_latents)
        t_all = time.time()
        for bh, bw in self.buckets:
            t0 = time.time()
            x = torch.zeros(1, SR_IN_CH, n_lat, bh // 8, bw // 8, device=device, dtype=dtype)
            self.transformer(hidden_states=x, timestep=ts, encoder_hidden_states=self.prompt_embeds,
                             encoder_hidden_states_image=img, return_dict=False)
            del x
            print(f"[Infer] warmup {bh}x{bw}: {time.time() - t0:.0f}s", flush=True)
        mem = _mem_mod(device)
        if mem:
            mem.empty_cache()
        print(f"[Infer] warmup of {len(self.buckets)} buckets done in {time.time() - t_all:.0f}s", flush=True)

