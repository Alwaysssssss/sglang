"""Request-local continuous VAE state; the pipeline advances one window at a time.

All numerical operations follow scripts_wan21/infer_sr_ar.py. Handles, caches,
and tensors are constructed in the worker and never serialized by the scheduler.
"""

from __future__ import annotations

import copy
import json
import os
import resource
import time
from tempfile import TemporaryDirectory
from threading import Event
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import torch

from . import model as m
from .output_format import metadata_path
from .window_writer import WindowWriter


@dataclass
class WindowState:
    index: int
    start: int
    end: int
    prefix: int
    lq: torch.Tensor | None
    y: torch.Tensor | None
    mask: torch.Tensor
    context: torch.Tensor
    latents: torch.Tensor | None = None
    noise: torch.Tensor | None = None
    decoded: torch.Tensor | None = None
    decode_seconds: float = 0
    condition_seconds: float = 0
    step_seconds: list = field(default_factory=list)


@dataclass
class RequestState:
    engine: object
    params: object
    output_path: Path
    check: Callable[[], None]
    report: Callable[[dict], None]
    reader: object | None = None
    writer: object | None = None
    lq_stream: object | None = None
    out_stream: object | None = None
    window: WindowState | None = None
    history: torch.Tensor | None = None
    lq_latents: dict = field(default_factory=dict)
    clip_frames: dict = field(default_factory=dict)
    tones: dict = field(default_factory=dict)
    resources: list = field(default_factory=list)
    completed_steps: int = 0
    dit_forwards: int = 0
    frames_written: int = 0
    first_write_seconds: float | None = None
    stage: str = "prepare"
    window_index: int = -1
    group_index: int = -1
    pixels: torch.Tensor | None = None
    condition_started: float = 0
    work_dir: TemporaryDirectory | None = None
    trace_enabled: bool = False
    trace: object | None = None
    tail_reuse_v2_requested: bool = field(
        default_factory=lambda: os.getenv("SGLANG_WAN21_VSR_TAIL_REUSE_V2") == "1"
    )
    stage_transferred_bytes: int = 0
    stage_fallback_reason: str | None = None
    decode_pool: object | None = None
    decode_future: object | None = None
    decode_stop: Event = field(default_factory=Event)
    offline_group_size: int = 0
    prepared_contexts: dict = field(default_factory=dict)
    media_opt: bool = False
    group_reader: object | None = None
    batch_opt: bool = False
    window_writer: WindowWriter | None = None
    pending_output: dict | None = None

    def __post_init__(self):
        # Older pipeline images pass only trace_enabled when a newer Wan21
        # runtime directory is mounted. Keep their synchronous writer contract.
        if self.trace is None and self.trace_enabled:
            self.trace = getattr(m, "_wan21_alignment_trace", None)
        self.trace_enabled = self.trace_enabled or self.trace is not None

    def sync(self):
        torch.cuda.synchronize(self.engine.device)
        return time.monotonic()

    def tail_reuse_v2_blocked(self):
        if self.engine.vae_device != self.engine.device:
            # The certified two-GPU worker stays lossless, including requests
            # whose geometry routes its VAE back to the primary GPU.
            return "dual_gpu_lossless"
        if self.args.vae_stream_tiling != "decode" or self.args.sampler != "euler" or len(self.engine.steps) != 3:
            return "requires_r1_three_step_euler"
        if self.trace_enabled and self.trace is None:
            return "missing_velocity_trace"
        return None

    def progress(self, stage, window_index=None):
        self.stage = stage
        self.check()
        if window_index is None:
            window_index = self.window_index
        self.report(
            dict(
                stage=stage,
                progress=1
                + int(94 * self.completed_steps / max(1, len(self.plan) * 3)),
                current_window=window_index + 1,
                total_windows=len(self.plan),
                completed_steps=self.completed_steps,
                total_steps=len(self.plan) * 3,
                frames_written=self.frames_written,
            )
        )

    @torch.no_grad()
    def prepare(self):
        self.check()
        self.started = time.monotonic()
        self.args = a = copy.copy(self.engine.args)
        for key in (
            "target_size",
            "scale",
            "max_frames",
            "seed",
            "color_fix",
            "color_fix_max_gain",
            "crf",
            "x264_preset",
            "video_bitrate",
        ):
            setattr(a, key, getattr(self.params, key))
        a.no_audio = not self.params.preserve_audio
        self.output_path = self.output_path.resolve()
        if self.output_path == Path(self.params.video_input_path).resolve():
            raise ValueError("Input and output must be different files")
        if self.output_path.exists() and not self.params.overwrite:
            raise FileExistsError(f"Output already exists: {self.output_path}")
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.work_dir = TemporaryDirectory(prefix=".wan21-", dir=self.output_path.parent)
        self.tmp = Path(self.work_dir.name) / f"encoded{self.output_path.suffix}"
        self.mux = Path(self.work_dir.name) / f"mux{self.output_path.suffix}"
        self.vae_device = self.engine.vae_device
        self.decoder_calls_before = getattr(self.engine.vae.decoder, "vsr_compiled_calls", 0)
        self.clip_calls_before = getattr(self.engine.image_encoder, "vsr_early_exit_calls", 0)
        self.n_lat = m.num_latent_frames(a.clip_len)
        self.reader = m.LQReader(
            self.params.video_input_path, a.max_frames, lookback=4 * self.n_lat + 4
        )
        r = self.reader
        if r.num_frames <= 0 or r.fps <= 0:
            raise ValueError("Input has no decodable video frames/FPS")
        if a.target_size or a.scale is not None:
            if a.target_size:
                oh, ow = map(int, a.target_size.lower().split("x"))
            else:
                oh, ow = round(r.height * a.scale), round(r.width * a.scale)
            if min(oh, ow) <= 0 or oh % 2 or ow % 2:
                raise ValueError("Output dimensions must be positive and even")
            self.out_hw = (oh, ow)
            self.gen_hw = (-(-oh // 16) * 16, -(-ow // 16) * 16)
        else:
            self.out_hw, self.gen_hw = m.pick_bucket(
                r.height, r.width, self.engine.buckets
            )
        oh, ow = self.out_hw
        self.n_stream = m.stream_latents(r.num_frames)
        self.plan = m.plan_windows(self.n_stream, self.n_lat, a.n_prefix_latents, 0)
        # Full-frame 2K decoding is sensitive to allocation history. Preserve
        # its reference encoder and pixel lifetimes, also for a single tile.
        tiled_decode = a.vae_stream_tiling == "decode" and max(self.gen_hw) > a.vae_tile
        self.batch_opt = tiled_decode and os.environ.get("SGLANG_WAN21_VSR_BATCH_OPT") == "1"
        if not self.batch_opt and os.getenv("SGLANG_WAN21_VSR_WORKER_TEXT_KV") == "1":
            self.engine.transformer.clear_fixed_text_cache()
        if tiled_decode:
            self.offline_group_size = int(os.getenv("SGLANG_WAN21_VSR_OFFLINE_WINDOWS", "0"))
            if self.offline_group_size < 0:
                raise ValueError("SGLANG_WAN21_VSR_OFFLINE_WINDOWS must be nonnegative")
        overlap_requested = os.getenv("SGLANG_WAN21_VSR_STAGE_OVERLAP") == "1"
        if self.engine.vae_device != self.engine.device:
            # Only this landscape bucket, crop and causal window schedule have
            # passed both RGB boundaries with stage splitting on two cards.
            if not (tiled_decode and self.gen_hw == (1440, 2560) and self.out_hw == (1440, 2508)
                    and (a.vae_tile, a.vae_tile_overlap) == (960, 128)
                    and r.num_frames == 121 and self.n_lat == 9
                    and self.plan == [(0, 0), (7, 2), (14, 2), (21, 2), (28, 2)]):
                self.stage_fallback_reason = "unverified_geometry"
            elif not (a.vae_cache_offload == "cpu" and self.engine.dtype == torch.bfloat16
                      and a.dit_layerwise_offload and a.dit_offload_prefetch_size == 1
                      and a.infer_chunk_tokens == 28800 and "forward" not in vars(self.engine.vae.decoder)
                      and all("L40S" in torch.cuda.get_device_name(d) for d in (self.engine.device, self.vae_device))):
                self.stage_fallback_reason = "unverified_execution_config"
            elif self.offline_group_size < len(self.plan) and (
                self.offline_group_size or overlap_requested or os.getenv("SGLANG_WAN21_VSR_DUAL_TILE") == "1"
            ):
                self.stage_fallback_reason = "incomplete_window_group"
            if self.stage_fallback_reason:
                self.vae_device = self.engine.device
                self.offline_group_size = 0
            self.engine.place_vae_and_clip(self.vae_device)
        if tiled_decode and overlap_requested and not self.stage_fallback_reason:
            if self.vae_device == self.engine.device or not self.offline_group_size:
                raise ValueError("Stage overlap requires VAE_DEVICE and OFFLINE_WINDOWS >= 1")
            from concurrent.futures import ThreadPoolExecutor

            self.decode_pool = ThreadPoolExecutor(max_workers=1)
        self.media_opt = tiled_decode and os.getenv("SGLANG_WAN21_VSR_MEDIA_OPT") == "1"
        if self.media_opt:
            from .group_reader import GroupReader

            self.group_reader = GroupReader(r, self.vae_device, self.check)
        self.clip_group_indices = {start for start, _ in self.plan} if tiled_decode else None
        self.new_latents = m.window_new_latents(self.plan, self.n_stream, self.n_lat)
        self.write_frames = m.window_write_frames(self.plan, r.num_frames, self.n_lat)
        self.encode_profile = m.sr_encode_profile(r.meta, a, self.output_path.suffix)
        self.writer = m.VideoWriterFfmpeg(
            str(self.tmp), ow, oh, r.fps,
            profile=self.encode_profile,
        )
        self.window_writer = WindowWriter(
            self.writer, self.check, threaded=len(self.plan) > 1 and (self.media_opt or not self.trace_enabled)
        )
        tiles = dict(tile=a.vae_tile, overlap=a.vae_tile_overlap)
        self.lq_stream = m.StreamingVAE(
            self.engine.vae, self.engine.vae_cache_offload, optimize_encode=tiled_decode, **tiles
        )
        dual_tiles = (
            tiled_decode and self.gen_hw == (1440, 2560) and (a.vae_tile, a.vae_tile_overlap) == (960, 128)
            and self.vae_device != self.engine.device and self.decode_pool is None
            # Live decoder histories changed later LQ encodes on the 2K bucket.
            # Keep all encoding ahead of the first GPU-resident tile history.
            and self.offline_group_size >= len(self.plan)
            and os.getenv("SGLANG_WAN21_VSR_DUAL_TILE") == "1"
            # Compiled/search wrappers capture the original decoder instance.
            and "forward" not in vars(self.engine.vae.decoder)
        )
        self.out_stream = m.StreamingVAE(
            self.engine.vae,
            self.engine.vae_cache_offload and not dual_tiles,
            tile_decode=a.vae_stream_tiling == "decode",
            **tiles,
        )
        if dual_tiles:
            from .dual_tile_decoder import DualTileDecoder

            self.out_stream.dual_decoder = DualTileDecoder(self.engine.vae, self.engine.device)
        if self.vae_device != self.engine.device:
            self.out_stream.decode_check = self.check_decoder
            torch.cuda.reset_peak_memory_stats(self.vae_device)
        torch.cuda.reset_peak_memory_stats(self.engine.device)
        self.progress("prepare")
        print(
            f"[Wan21VSR] {r.num_frames} frames -> {self.out_hw}, gen={self.gen_hw}, "
            f"{len(self.plan)} windows, mode={a.vae_stream_tiling}",
            flush=True,
        )

    def begin_window(self, index):
        self.window_index = index
        if self.pending_output is None:
            self.progress("condition")
        else:
            self.check()
        self.condition_started = self.sync()
        start, _ = self.plan[index]
        self.lq_stream.load()
        return range(max(self.lq_latents, default=-1) + 1, start + self.n_lat)

    @torch.no_grad()
    def read_pixels(self):
        self.check()
        if self.group_reader is None:
            lo, hi = m.latent_frames(self.group_index)
            idx = [m.reflect_index(i, self.reader.num_frames) for i in range(lo, hi)]
            frames = self.reader.get(idx)
        else:
            end = self.plan[self.window_index][0] + self.n_lat - 1
            frames = self.group_reader.take(self.group_index, end)
        self.pixels = m.fit_pixels(
            m.u8_to_bcfhw(frames, self.vae_device),
            self.out_hw,
            self.gen_hw,
            self.args.pad_mode,
        )

    @torch.no_grad()
    def encode_lq(self):
        j, px = self.group_index, self.pixels
        if getattr(self.engine.vae, "vsr_terminal_history", False) is True:
            self.lq_latents[j] = self.lq_stream.encode(
                px, self.engine.dtype, final=j + 1 == self.plan[-1][0] + self.n_lat)
        else:
            self.lq_latents[j] = self.lq_stream.encode(px, self.engine.dtype)
        self.lq_latents[j] = self.stage_copy(self.lq_latents[j], self.engine.device)
        oh, ow = self.out_hw
        if self.clip_group_indices is None:
            self.clip_frames[j] = px[:, :, 0, :oh, :ow]
        elif j in self.clip_group_indices:
            # An overlapping window can need a frame encoded in the prior
            # window. Keep just its cropped pixels, not the backing group.
            self.clip_frames[j] = px[:, :, 0, :oh, :ow].clone(memory_format=torch.contiguous_format)
        # Reflected groups beyond the real stream never contribute output frames.
        if self.args.color_fix != "none" and j < self.n_stream:
            lo, hi = m.latent_frames(j)
            mean, std = m._tone_stats(px[0, :, :, :oh, :ow])
            for t, frame in enumerate(range(lo, min(hi, self.reader.num_frames))):
                self.tones[frame] = (mean[:, t], std[:, t])
        self.pixels = None

    @torch.no_grad()
    def condition(self):
        # Prep for this window has overlapped the previous CPU write. Confirm
        # its frame count before announcing progress for the new window.
        if self.pending_output is not None:
            self._finish_window_output()
            self.progress("condition")
        e = self.engine
        index = self.window_index
        start, prefix = self.plan[index]
        end = start + self.n_lat
        if start not in self.prepared_contexts:
            if index + 1 == len(self.plan) and self.lq_stream.offload_cache:
                self.lq_stream.reset()
            else:
                self.lq_stream.park()
        lq = torch.cat([self.lq_latents[j] for j in range(start, end)], dim=2)
        y = m.build_condition_latents(self.history if prefix else None, lq, prefix)
        _, _, f, h, w = lq.shape
        mask = m.build_cond_mask(1, f, prefix, h, w, e.device, e.dtype)
        context = self.prepared_contexts.pop(start) if start in self.prepared_contexts else self.clip_context(start)
        self.window = WindowState(index, start, end, prefix, lq, y, mask, context)
        self.window.condition_seconds = self.sync() - self.condition_started
        self.check()

    def check_decoder(self):
        if self.decode_stop.is_set():
            raise RuntimeError("Wan21 VSR decoder stopped")
        self.check()

    def stage_copy(self, tensor, device):
        if tensor.device != device:
            self.stage_transferred_bytes += tensor.numel() * tensor.element_size()
            return tensor.to(device)
        return tensor

    @torch.no_grad()
    def clip_context(self, start):
        e = self.engine
        # The untiled 2K decoder needs the memory occupied by the FP32 CLIP
        # weights. CLIP is only used here, once per window.
        park_clip = self.args.vae_stream_tiling == "none"
        if park_clip:
            e.image_encoder.to(self.vae_device)
        image = m.encode_clip_frame(
            e.image_encoder,
            e.image_processor,
            self.clip_frames[start] if self.clip_group_indices is None else self.clip_frames.pop(start),
            self.vae_device,
            e.dtype,
        )
        if park_clip:
            e.image_encoder.cpu()
        image = e.transformer.condition_embedder.image_embedder(self.stage_copy(image, e.device))
        return torch.cat((image, e.projected_text), dim=1)

    def execute_grouped(self, execute):
        """Bounded offline schedule, preserving each causal stream's window order."""
        for first in range(0, len(self.plan), self.offline_group_size):
            indices = range(first, min(first + self.offline_group_size, len(self.plan)))
            windows = []
            for index in indices:
                for group in self.begin_window(index):
                    self.group_index = group
                    execute(1, 3)
                start = self.plan[index][0]
                self.prepared_contexts[start] = self.clip_context(start)
            if indices.stop == len(self.plan):
                self.lq_stream.reset()
            else:
                self.lq_stream.park()
            for index in indices:
                self.window_index = index
                self.condition_started = self.sync()
                execute(3, 5)
                window = self.window
                # Only the fresh HQ and the separately retained carry have consumers.
                window.noise = window.lq = window.y = window.context = window.mask = None
                if self.decode_pool is not None:
                    if windows:
                        self.window = windows.pop()
                        self.window_index = self.window.index
                        execute(5, 7)
                    self.decode_future = self.decode_pool.submit(self.decode_window, window)
                windows.append(window)
            for window in windows:
                if self.pending_output is not None:
                    self._finish_window_output()
                self.window = window
                self.window_index = window.index
                execute(5, 7)

    @torch.no_grad()
    def denoise(self):
        a, e, w = self.args, self.engine, self.window
        self.progress("denoise")
        gen = torch.Generator(device=e.device).manual_seed(a.seed + w.index)
        noise = torch.randn(
            w.lq.shape, generator=gen, device=e.device, dtype=torch.float32
        )
        # Upstream keeps the FP32 noise alive through decode. Match that
        # allocation lifetime too: cuDNN selects convolution workspaces based
        # on available memory, so early release can change BF16 rounding.
        w.noise = noise
        latents = m.bridge_start(w.lq.float(), noise, a.bridge_sigma0)
        packed_input = None
        dit_kwargs = {}
        if self.batch_opt and e.dit is e.transformer and not e.dit.training:
            dit_kwargs["cross_kv_cache"] = {}
            if os.getenv("SGLANG_WAN21_VSR_WORKER_TEXT_KV") == "1":
                dit_kwargs["fixed_text_context"] = e.projected_text
        sampler_opt = self.batch_opt and os.getenv("SGLANG_WAN21_VSR_SAMPLER_OPT") == "1"
        if sampler_opt:
            self.sync()
        reuse_tail = self.tail_reuse_v2_requested and w.index == len(self.plan) - 1 and not self.tail_reuse_v2_blocked()
        second_velocity = None
        for step_index, (b, bn, t) in enumerate(e.steps):
            self.check()
            if self.decode_future is not None and self.decode_future.done():
                self.decode_future.result()
            if sampler_opt:
                begin = torch.cuda.Event(enable_timing=True)
                finish = torch.cuda.Event(enable_timing=True)
                begin.record()
            else:
                started = self.sync()
            ts_zero = 0
            if a.prefix_in_x and w.prefix > 0:
                latents[:, :, : w.prefix] = w.y[:, :, : w.prefix].float()
                if a.prefix_timestep_zero:
                    ts_zero = w.prefix
            ts = m.per_frame_timestep(t, 1, w.lq.shape[2], ts_zero)
            model_input = m.build_model_input(
                latents.to(e.dtype) if packed_input is None else latents,
                w.mask,
                w.y,
                previous_input=packed_input,
            )
            if self.batch_opt:
                packed_input = model_input
            if second_velocity is None:
                v = e.dit(
                    hidden_states=model_input,
                    timestep=ts,
                    encoder_hidden_states=w.context,
                    context_projected=True,
                    return_dict=False,
                    **dit_kwargs,
                )[0]
                self.dit_forwards += 1
                if reuse_tail and step_index == 1:
                    second_velocity = v
            else:
                # Keep the third interval, its own prefix pin and timestep/input
                # taps. Only its velocity comes from the second DiT evaluation.
                v, second_velocity = second_velocity, None
                if self.trace is not None:
                    self.trace.emit("velocity", v)
            self.check()
            latents = m.bridge_step(
                latents, v, b, bn, a.bridge_sigma0, a.sampler, w.lq, gen, fused=sampler_opt
            )
            del v, model_input
            if sampler_opt:
                finish.record()
                # Wait only for the step's consumer stream. Preserve completed-step
                # progress and poll the request deadline during long device work.
                while not finish.query():
                    self.check()
                    time.sleep(0.02)
                w.step_seconds.append(begin.elapsed_time(finish) / 1000)
            else:
                w.step_seconds.append(self.sync() - started)
            self.completed_steps += 1
            self.progress("denoise")
            if self.params.profile:
                from sglang.multimodal_gen.runtime.utils.profiler import (
                    SGLDiffusionProfiler,
                )

                profiler = SGLDiffusionProfiler.get_instance()
                if profiler is not None:
                    profiler.step_denoising_step()
        if w.prefix:
            latents[:, :, : w.prefix] = w.y[:, :, : w.prefix].float()
        self.history = latents[:, :, -a.n_prefix_latents :].to(e.dtype).clone()
        w.latents = latents

    @torch.no_grad()
    def decode(self):
        e, w = self.engine, self.window
        self.progress("decode")
        if self.decode_future is not None:
            self.decode_future.result()
            self.decode_future = None
            self.check()
            return
        started = self.sync()
        for manager in e.transformer.layerwise_offload_managers:
            manager.release_all()
        torch.cuda.empty_cache()
        self.decode_window(w)
        w.decode_seconds = time.monotonic() - started
        self.check()

    @torch.no_grad()
    def decode_window(self, w):
        # A single decoder thread owns all tiles and their causal state. Starting
        # transfers only after denoise has completed keeps the carry on the DiT GPU.
        with torch.cuda.device(self.vae_device):
            self._decode_window(w)

    def _decode_window(self, w):
        started = time.monotonic()
        lo, hi = self.new_latents[w.index]
        self.out_stream.load()
        w.decoded = self.out_stream.decode(
            self.stage_copy(w.latents[:, :, lo - w.start : hi - w.start], self.vae_device), final=w.index + 1 == len(self.plan)
        )
        self.out_stream.park()
        torch.cuda.synchronize(self.vae_device)
        w.decode_seconds = time.monotonic() - started
        w.latents = w.noise = w.y = w.lq = None
        self.check()

    @torch.no_grad()
    def write_output(self):
        a, e, w = self.args, self.engine, self.window
        f_lo, f_hi = self.write_frames[w.index]
        oh, ow = self.out_hw
        frames = w.decoded[0, :, : f_hi - f_lo, :oh, :ow]
        if a.color_fix != "none":
            tone = [self.tones.pop(i) for i in range(f_lo, f_hi)]
            frames = m.color_fix(
                frames,
                torch.stack([t[0] for t in tone], 1),
                torch.stack([t[1] for t in tone], 1),
                a.color_fix,
                a.color_fix_max_gain,
            )
        if self.batch_opt:
            # Keep the original rounding boundaries. Convert directly into the
            # contiguous RGB24 order consumed by the writer.
            pixels = (frames + 1.0).mul_(127.5).round_().clamp_(0, 255)
            frames = pixels.permute(1, 2, 3, 0).to(
                dtype=torch.uint8, memory_format=torch.contiguous_format
            )
            del pixels
        else:
            frames = ((frames + 1.0) * 127.5).round().clamp(0, 255)
            frames = frames.to(torch.uint8).permute(1, 2, 3, 0).contiguous()
        self.progress("encode")
        available = max(0, self.reader.decoded - f_lo)
        if self.media_opt:
            self.window_writer.submit_cuda(frames[:available])
        else:
            self.window_writer.submit(frames.cpu().numpy()[:available])
        for j in [j for j in self.lq_latents if j < w.end - a.n_prefix_latents]:
            del self.lq_latents[j]
            self.clip_frames.pop(j, None)
        self.sync()
        self.resources.append(
            dict(
                window=w.index,
                elapsed=time.monotonic() - self.started,
                allocated=torch.cuda.memory_allocated(e.device),
                reserved=torch.cuda.memory_reserved(e.device),
                peak_allocated=torch.cuda.max_memory_allocated(e.device),
                rss_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                cache_bytes=self.lq_stream.cache_bytes()
                + self.out_stream.cache_bytes(),
                retained_latents=len(self.lq_latents),
                retained_clip_frames=len(self.clip_frames),
                decoder_tiles=len(self.out_stream._dec_caches),
            )
        )
        self.resources[-1].update(
            condition_seconds=w.condition_seconds,
            step_seconds=w.step_seconds,
            decode_seconds=w.decode_seconds,
            block_pinned_bytes=sum(
                manager.pinned_weight_bytes
                for manager in e.transformer.layerwise_offload_managers
            ),
            cache_pinned_bytes=sum(
                t.numel() * t.element_size()
                for stream in (self.lq_stream, self.out_stream)
                for t in stream._pinned.values()
            ),
            buffered_input_frames=(
                len(self.reader.reader._tail)
                if self.reader.reader._tail is not None
                else 0
            ),
            host_allocator=torch.cuda.memory.host_memory_stats(),
        )
        if self.out_stream.dual_decoder is None:
            self.resources[-1]["decoder_tile_cache_moved_bytes"] = self.out_stream.moved_bytes
            if getattr(self.out_stream.vae, "vsr_hot_tile", False):
                tile_history = self.out_stream._dec_caches.get((0, 0), ())
                self.resources[-1]["hot_tile_cuda_bytes"] = sum(
                    t.numel() * t.element_size() for t in tile_history
                    if isinstance(t, torch.Tensor) and t.is_cuda
                )
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                self.resources[-1]["rss_kib"] = int(line.split()[1])
        if self.media_opt or self.offline_group_size or self.vae_device != e.device:
            with open("/proc/self/smaps_rollup") as rollup:
                for line in rollup:
                    if line.startswith("Pss:"):
                        self.resources[-1]["pss_kib"] = int(line.split()[1])
                        break
            self.resources[-1]["peak_reserved"] = torch.cuda.max_memory_reserved(e.device)
            self.resources[-1]["vae_peak_reserved"] = torch.cuda.max_memory_reserved(self.vae_device)
            self.resources[-1]["vae_peak_allocated"] = torch.cuda.max_memory_allocated(self.vae_device)
        self.pending_output = self.resources[-1]
        self.window = None
        if self.trace_enabled or self.decode_pool is not None or w.index + 1 == len(self.plan):
            self._finish_window_output()

    def _finish_window_output(self):
        self.window_writer.wait()
        self.frames_written = self.writer.frames_written
        if self.window_writer.first_write_at is not None:
            self.first_write_seconds = self.window_writer.first_write_at - self.started
        record = self.pending_output
        record["frames_written"] = self.frames_written
        record["elapsed"] = max(record["elapsed"], self.window_writer.completed_at - self.started)
        index = record["window"]
        self.pending_output = None
        print(
            f"[Wan21VSR] window {index + 1}/{len(self.plan)}: {self.frames_written} frames",
            flush=True,
        )
        self.progress("window_done", index)

    def finalize(self):
        self.progress("remux")
        if self.frames_written != self.reader.decoded:
            raise RuntimeError(
                f"Wrote {self.frames_written} of {self.reader.decoded} decoded frames"
            )
        self.writer.close()
        self.reader.close()
        self.check()
        m.remux_like_source(
            str(self.tmp),
            str(self.mux),
            self.reader.meta,
            n_frames=self.frames_written,
            fps=self.reader.fps,
            audio=not self.args.no_audio,
        )
        self.check()
        metadata = dict(
            source_size=[self.reader.height, self.reader.width],
            output_size=list(self.out_hw),
            generation_size=list(self.gen_hw),
            frames_written=self.frames_written,
            fps=self.reader.fps,
            source_fps=self.reader.fps,
            output_fps=self.reader.fps,
            model_version=self.args.checkpoint_identity,
            model_load_seconds=self.args.model_load_seconds,
            windows=len(self.plan),
            steps=self.completed_steps,
            dit_forwards=self.dit_forwards,
            tail_reuse_v2_requested=self.tail_reuse_v2_requested,
            tail_reuse_v2_active=self.dit_forwards < self.completed_steps,
            tail_reuse_v2_blocked_reason=self.tail_reuse_v2_blocked() if self.tail_reuse_v2_requested else None,
            decode_mode=self.args.vae_stream_tiling,
            compiled_decoder_calls=getattr(self.engine.vae.decoder, "vsr_compiled_calls", 0) - self.decoder_calls_before,
            clip_early_exit_calls=getattr(self.engine.image_encoder, "vsr_early_exit_calls", 0) - self.clip_calls_before,
            output_encoder=self.encode_profile["vcodec"],
            output_encoder_preset=self.encode_profile.get("codec_opts", {}).get("preset"),
            batch_opt=self.batch_opt,
            media_opt=self.media_opt,
            offline_group_size=self.offline_group_size,
            stage_overlap_requested=os.getenv("SGLANG_WAN21_VSR_STAGE_OVERLAP") == "1",
            stage_overlap_active=self.decode_pool is not None and self.offline_group_size > 1 and len(self.plan) > 1,
            configured_vae_device=str(self.engine.vae_device),
            stage_fallback_reason=self.stage_fallback_reason,
            vae_device=str(self.vae_device),
            vae_peak_allocated=torch.cuda.max_memory_allocated(self.vae_device),
            stage_transferred_bytes=self.stage_transferred_bytes,
            dual_tile_requested=os.getenv("SGLANG_WAN21_VSR_DUAL_TILE") == "1",
            dual_tile_active=self.out_stream.dual_decoder is not None,
            dual_tile_bytes=(dict(latents=self.out_stream.dual_decoder.latent_bytes,
                                  rgb=self.out_stream.dual_decoder.rgb_bytes)
                             if self.out_stream.dual_decoder is not None else None),
            tile=self.args.vae_tile,
            overlap=self.args.vae_tile_overlap,
            elapsed=time.monotonic() - self.started,
            first_write_seconds=self.first_write_seconds,
            resources=self.resources,
            recipe={key: getattr(self.args, key) for key in m.RECIPE_KEYS},
            grid=[float(b) for b in self.engine.b_grid],
            seed=self.args.seed,
        )
        # A completed video is the commit marker; failure never replaces an old output.
        sidecar = metadata_path(self.output_path)
        metadata_tmp = Path(self.work_dir.name) / "metadata.json"
        try:
            metadata_tmp.write_text(json.dumps(metadata, indent=2) + "\n")
            os.replace(self.mux, self.output_path)
            os.replace(metadata_tmp, sidecar)
        finally:
            metadata_tmp.unlink(missing_ok=True)
        return metadata

    def close(self):
        # Called for success, validation errors, cancellation and CUDA failures.
        self.decode_stop.set()
        if self.decode_pool is not None:
            self.decode_pool.shutdown(wait=True, cancel_futures=True)
        self.decode_future = None
        if self.out_stream is not None and self.out_stream.dual_decoder is not None:
            self.out_stream.dual_decoder.close()
        self.prepared_contexts.clear()
        if self.window_writer is not None:
            self.window_writer.shutdown()
        if self.writer is not None and self.writer._proc is not None:
            proc, self.writer._proc = self.writer._proc, None
            if proc.poll() is None:
                proc.kill()
            proc.communicate()
        if self.group_reader is not None:
            self.group_reader.close()
        if self.reader is not None:
            self.reader.close()
        if self.work_dir is not None:
            self.work_dir.cleanup()
        self.window = self.history = self.pixels = None
        self.lq_latents.clear()
        self.clip_frames.clear()
        self.tones.clear()
        self.lq_stream = self.out_stream = None
        torch.cuda.synchronize(self.engine.device)
        vae_device = getattr(self, "vae_device", self.engine.device)
        if vae_device != self.engine.device:
            torch.cuda.synchronize(vae_device)
        for manager in self.engine.transformer.layerwise_offload_managers:
            manager.release_all()
        torch.cuda.empty_cache()
