"""GPU-only inference engine for the independent API worker."""

import argparse
import json
import logging
import os
import math
from uuid import uuid4
from fractions import Fraction
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image

from sglang.multimodal_gen.runtime.lipsync.diffsynth.pipelines.lip_sync import LipSyncPipeline, ModelConfig
from sglang.multimodal_gen.runtime.lipsync.video_utils import (
    blend_crop_video_with_ref,
    color_correction,
    make_pingpong_indices,
    paste_video_back,
    save_video_with_audio,
)

from sglang.multimodal_gen.runtime.lipsync import timings
from sglang.multimodal_gen.runtime.lipsync.parallel_cfg import ParallelCFG

log = logging.getLogger(__name__)

CLIP_NUM_FRAMES = 77
MOTION_NUM_FRAMES = 5


@dataclass
class PreprocessedLipSyncSample:
    raw_video: list[Image.Image]
    ref_video: list[Image.Image]
    bboxes: list[list[int]]
    audio_path: str
    frame_times: list[float]
    frame_durations: list[float] | None = None
    timeline: object | None = None


def sample_timeline(sample):
    from sglang.multimodal_gen.runtime.lipsync.timeline import VideoTimeline

    if sample.timeline is not None:
        if sample.timeline.times != list(sample.frame_times):
            raise ValueError("sample timeline does not match frame_times")
        return sample.timeline
    times = list(sample.frame_times)
    durations = sample.frame_durations
    if durations is None:
        if len(times) < 2:
            raise ValueError("single-frame samples require frame_durations")
        durations = [b - a for a, b in zip(times, times[1:])]
        durations.append(durations[-1])
    if len(durations) != len(times) or any(not math.isfinite(d) or d <= 0 for d in durations):
        raise ValueError("invalid frame_durations")
    scale = 1_000_000_000
    return VideoTimeline([round(t * scale) for t in times],
                         [round(d * scale) for d in durations], Fraction(1, scale))


def _env_int(name, default):
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def load_model(checkpoint):
    root = checkpoint.parent
    # LIP_VRAM_OFFLOAD=0 keeps all weights resident on GPU (needs enough VRAM,
    # e.g. L20 46GB) and skips per-stage CPU<->GPU transfers.
    keep_on_gpu = os.environ.get("LIP_VRAM_OFFLOAD", "1") == "0"
    compile_dit = LipSyncPipeline._env_flag("LIP_COMPILE_DIT")
    if compile_dit and not keep_on_gpu:
        raise ValueError("LIP_COMPILE_DIT requires LIP_VRAM_OFFLOAD=0")
    compute_device = "cuda" if keep_on_gpu else "cpu"
    vram = dict(
        offload_dtype=torch.bfloat16,
        offload_device=compute_device,
        onload_dtype=torch.bfloat16,
        onload_device=compute_device,
        preparing_dtype=torch.bfloat16,
        preparing_device="cuda",
        computation_dtype=torch.bfloat16,
        computation_device="cuda",
    )
    # The loader skips all VRAM wrappers when the offload fields are unset.
    dit_vram = dict(vram, offload_dtype=None, offload_device=None) if compile_dit else vram
    steps = _env_int("LIP_INFERENCE_STEPS", 30)
    rope_precision = os.environ.get("LIP_ROPE_PRECISION", "fp64")
    if rope_precision not in {"fp64", "fp32"}:
        raise ValueError("LIP_ROPE_PRECISION must be fp64 or fp32")
    pipe = LipSyncPipeline().from_pretrained(
        torch_dtype=torch.bfloat16,
        device="cuda",
        model_configs=[
            ModelConfig(path=str(checkpoint), **dit_vram),
            ModelConfig(path=str(root / "models_t5_umt5-xxl-enc-bf16.safetensors"), **vram),
            ModelConfig(path=str(root / "Wan2.2_VAE.safetensors"), **vram),
        ],
        tokenizer_config=ModelConfig(path=str(root / "umt5-xxl")),
        args=argparse.Namespace(
            ref_cfg_scale=2.5,
            audio_cfg_scale=10.0,
            audio_feat_window_size=0,
            num_inference_steps=steps,
            seed=42,
        ),
        whisper_ckpt_path=str(root / "whisper/large-v2.pt"),
        wav2vec_ckpt_path=str(root / "wav2vec2-base-960h"),
    )
    pipe.rope_precision = rope_precision
    pipe.rope_real = os.environ.get("LIP_ROPE_REAL", "0") == "1"
    log.info("RoPE计算精度: %s, 实数旋转: %s", rope_precision, pipe.rope_real)
    pipe.whisper_processor.to(dtype=torch.float32)
    pipe.wav2vec_processor.to(dtype=torch.float32)
    return pipe


def smooth_transition_latent(previous_segment, current_segment):
    boundary = 0.5 * (previous_segment[:, :, -1:] + current_segment[:, :, 1:2])
    previous_segment = previous_segment.clone()
    previous_segment[:, :, -1:] = boundary
    return previous_segment, current_segment[:, :, 2:]


def infer_frames(
    pipe,
    sample,
    ref_cfg_scale=2.5,
    audio_cfg_scale=10.0,
    num_inference_steps=None,
    seed=42,
    progress=None,
    *,
    denoise_stage=None,
    whisper_feat=None,
    wav2vec_feat=None,
):
    """Run lip-sync inference for one sample; returns the pasted full frames.

    The caller decides how to persist: ``infer_one_sample`` saves a single
    video with the clip's audio; the sync worker composites several segments
    into one full video before encoding. ``progress`` is called after each
    diffusion step as ``progress(window_done, window_total, step, num_steps)``.
    """
    assert len(sample.raw_video) == len(sample.ref_video)
    blended = infer_face_frames(
        pipe, sample, ref_cfg_scale, audio_cfg_scale, num_inference_steps, seed,
        progress, denoise_stage=denoise_stage, whisper_feat=whisper_feat,
        wav2vec_feat=wav2vec_feat,
    )
    with timings.stage('postprocess.paste'):
        return paste_video_back(blended, sample.raw_video, sample.bboxes)


def infer_face_frames(
    pipe, sample, ref_cfg_scale=2.5, audio_cfg_scale=10.0,
    num_inference_steps=None, seed=42, progress=None, *,
    denoise_stage=None, whisper_feat=None, wav2vec_feat=None,
):
    if num_inference_steps is None:
        num_inference_steps = _env_int("LIP_INFERENCE_STEPS", 30)
    tea_cache_kwargs = {}
    threshold = os.environ.get("LIP_TEACACHE_L1_THRESH", "").strip()
    calibration_id = None
    if os.environ.get("LIP_TEACACHE_CALIBRATE", "0").strip() == "1":
        if threshold:
            raise ValueError("Clear LIP_TEACACHE_L1_THRESH before enabling TeaCache calibration")
        tea_cache_kwargs["tea_cache_calibrate"] = True
        calibration_id = uuid4().hex
    if threshold:
        try:
            threshold = float(threshold)
        except ValueError:
            raise ValueError("LIP_TEACACHE_L1_THRESH must be a finite positive number") from None
        if not math.isfinite(threshold) or threshold <= 0:
            raise ValueError("LIP_TEACACHE_L1_THRESH must be a finite positive number")
        model_id = os.environ.get("LIP_TEACACHE_MODEL_ID", "").strip()
        if not model_id:
            raise ValueError("LIP_TEACACHE_MODEL_ID is required when TeaCache is enabled")
        tea_cache_kwargs = dict(tea_cache_l1_thresh=threshold, tea_cache_model_id=model_id)
        log.info("Experimental TeaCache enabled: model_id=%s l1_thresh=%s", model_id, threshold)
    assert os.path.exists(sample.audio_path)
    assert len(sample.ref_video) == len(sample.bboxes) > 0
    assert all(len(box) == 4 for box in sample.bboxes)
    ref_video, bboxes = sample.ref_video, sample.bboxes
    original_num_frames = len(ref_video)
    needs_resize = ref_video[0].size != (512, 512)
    original_sizes = [(b[2] - b[0], b[3] - b[1]) for b in bboxes]
    resized = (
        [f.resize((512, 512), Image.BILINEAR) for f in ref_video]
        if needs_resize
        else ref_video
    )
    frame_times = list(sample.frame_times)
    if len(frame_times) != original_num_frames or any(not math.isfinite(t) for t in frame_times) or any(b <= a for a, b in zip(frame_times, frame_times[1:])):
        raise ValueError("frame_times must contain one finite, increasing time per frame")
    timeline = sample_timeline(sample)
    total_length = 77 + ((max(0, original_num_frames - 77) + 71) // 72) * 72
    num_clips = 1 + (total_length - 77) // 72
    tail_step = timeline.durations[-1]
    tail_start = frame_times[-1]
    frame_times.extend(tail_start + tail_step * i for i in range(1, total_length - original_num_frames + 1))
    indices = make_pingpong_indices(len(resized), total_length)
    resized = [resized[i] for i in indices]
    motion_video = None
    segments = []
    log.info(
        "Lip-sync inference start: %d frame(s), %d x 77-frame window(s), %d step(s)",
        original_num_frames,
        num_clips,
        num_inference_steps,
    )
    cfg = getattr(pipe, "model_fn", None)
    for clip_idx in range(num_clips):
        start_idx = clip_idx * 72
        ref_clip = resized[start_idx : start_idx + 77]

        def progress_bar(iterable, clip_idx=clip_idx):
            # Wrapped around scheduler.timesteps by the pipeline; reports each
            # diffusion step so callers can show sub-window progress.
            for i, timestep in enumerate(iterable):
                if progress:
                    progress(clip_idx + 1, num_clips, i + 1, num_inference_steps)
                yield timestep

        cfg_window = cfg.window() if isinstance(cfg, ParallelCFG) else nullcontext()
        with cfg_window, timings.stage('window.pipeline', window_index=clip_idx):
            output, features = pipe(
                ref_video=ref_clip,
                start_idx=start_idx,
                frame_times=frame_times[start_idx:start_idx + 77],
                audio_npy_path=None,
                audio_wav_path=sample.audio_path,
                whisper_feat=whisper_feat,
                wav2vec_feat=wav2vec_feat,
                prompt="",
                motion_video=motion_video,
                height=512,
                width=512,
                num_frames=77,
                motion_latents_num_frames=2,
                ref_cfg_scale=ref_cfg_scale,
                audio_cfg_scale=audio_cfg_scale,
                num_inference_steps=num_inference_steps,
                seed=seed,
                use_dynamic_cfg=True,
                replace_border_latents=True,
                replace_border_latents_width=1,
                progress_bar_cmd=progress_bar,
                decode_output=clip_idx < num_clips - 1,
                **({"denoise_stage": denoise_stage} if denoise_stage is not None else {}),
                stage_factory=lambda name: timings.stage(name, window_index=clip_idx),
                **tea_cache_kwargs,
            )
        if calibration_id is not None:
            log.info("TEACACHE_CALIBRATION %s", json.dumps({
                "sample_id": calibration_id,
                "window": clip_idx + 1,
                "windows": num_clips,
                "num_steps": num_inference_steps,
                "rows": features["tea_cache_calibration_rows"],
            }, allow_nan=False))
        if "tea_cache_skipped_steps" in features:
            log.info("TeaCache window %d/%d: skipped DiT blocks on %d/%d steps",
                     clip_idx + 1, num_clips, features["tea_cache_skipped_steps"], num_inference_steps)
        if whisper_feat is None:
            whisper_feat = features.get("whisper_feat")
        if wav2vec_feat is None:
            wav2vec_feat = features.get("wav2vec_feat")
        motion_video = []
        if clip_idx < num_clips - 1:
            with timings.stage('window.motion_postprocess', window_index=clip_idx):
                output = color_correction(output, ref_clip, global_align=False)
                motion_video = output[-5:]
        latent = features["latents"]
        if segments:
            segments[-1], latent = smooth_transition_latent(segments[-1], latent)
        segments.append(latent)
        log.info(
            "Inference window %d/%d done (%d source frames covered)",
            clip_idx + 1,
            num_clips,
            min(original_num_frames, start_idx + 77),
        )
        if progress:
            progress(clip_idx + 1, num_clips)
    with timings.stage('vae.load'):
        pipe.load_models_to_device(["vae"])
    with timings.stage('vae.decode'):
        decoded = pipe.vae.decode(
            torch.cat(segments, dim=2),
            device=pipe.device,
            tiled=False,
            tile_size=(32, 32),
            tile_stride=(16, 16),
        )
    with timings.stage('postprocess'):
        output = color_correction(
            pipe.vae_output_to_video(decoded)[:original_num_frames],
            resized[:original_num_frames],
            global_align=False,
        )
        if needs_resize:
            output = [
                f.resize(size, Image.BILINEAR) if min(size) > 0 else f
                for f, size in zip(output, original_sizes[:total_length])
            ]
        return blend_crop_video_with_ref(
            output, ref_video, replace_border_latents_width=1
        )


def infer_one_sample(
    pipe,
    sample,
    sample_name,
    output_dir,
    ref_cfg_scale=2.5,
    audio_cfg_scale=10.0,
    num_inference_steps=30,
    seed=42,
):
    pasted = infer_frames(
        pipe,
        sample,
        ref_cfg_scale=ref_cfg_scale,
        audio_cfg_scale=audio_cfg_scale,
        num_inference_steps=num_inference_steps,
        seed=seed,
    )
    return save_video_with_audio(
        pasted, sample.audio_path, f"{sample_name}_output", output_dir,
        timeline=sample_timeline(sample),
    )
