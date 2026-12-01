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
    frames_written: int = 0
    first_write_seconds: float | None = None
    stage: str = "prepare"
    window_index: int = -1
    group_index: int = -1
    pixels: torch.Tensor | None = None
    condition_started: float = 0
    work_dir: TemporaryDirectory | None = None
    trace_enabled: bool = False
    window_writer: WindowWriter | None = None
    pending_output: dict | None = None

    def sync(self):
        torch.cuda.synchronize(self.engine.device)
        return time.monotonic()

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
        self.clip_group_indices = {start for start, _ in self.plan} if tiled_decode else None
        self.new_latents = m.window_new_latents(self.plan, self.n_stream, self.n_lat)
        self.write_frames = m.window_write_frames(self.plan, r.num_frames, self.n_lat)
        self.writer = m.VideoWriterFfmpeg(
            str(self.tmp), ow, oh, r.fps,
            profile=m.sr_encode_profile(r.meta, a, self.output_path.suffix),
        )
        self.window_writer = WindowWriter(
            self.writer, self.check, threaded=len(self.plan) > 1 and not self.trace_enabled
        )
        tiles = dict(tile=a.vae_tile, overlap=a.vae_tile_overlap)
        self.lq_stream = m.StreamingVAE(
            self.engine.vae, self.engine.vae_cache_offload, optimize_encode=tiled_decode, **tiles
        )
        self.out_stream = m.StreamingVAE(
            self.engine.vae,
            self.engine.vae_cache_offload,
            tile_decode=a.vae_stream_tiling == "decode",
            **tiles,
        )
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
        lo, hi = m.latent_frames(self.group_index)
        idx = [m.reflect_index(i, self.reader.num_frames) for i in range(lo, hi)]
        self.pixels = m.fit_pixels(
            m.u8_to_bcfhw(self.reader.get(idx), self.engine.device),
            self.out_hw,
            self.gen_hw,
            self.args.pad_mode,
        )

    @torch.no_grad()
    def encode_lq(self):
        j, px = self.group_index, self.pixels
        self.lq_latents[j] = self.lq_stream.encode(px, self.engine.dtype)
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
        if index + 1 == len(self.plan) and self.lq_stream.offload_cache:
            # All LQ groups (including reflected tail groups) are encoded. No
            # subsequent window will reload the encoder's convolution history.
            self.lq_stream.reset()
        else:
            self.lq_stream.park()
        lq = torch.cat([self.lq_latents[j] for j in range(start, end)], dim=2)
        y = m.build_condition_latents(self.history if prefix else None, lq, prefix)
        _, _, f, h, w = lq.shape
        mask = m.build_cond_mask(1, f, prefix, h, w, e.device, e.dtype)
        # The untiled 2K decoder needs the memory occupied by the FP32 CLIP
        # weights. CLIP is only used here, once per window.
        park_clip = self.args.vae_stream_tiling == "none"
        if park_clip:
            e.image_encoder.to(e.device)
        image = m.encode_clip_frame(
            e.image_encoder,
            e.image_processor,
            self.clip_frames[start] if self.clip_group_indices is None else self.clip_frames.pop(start),
            e.device,
            e.dtype,
        )
        if park_clip:
            e.image_encoder.cpu()
        image = e.transformer.condition_embedder.image_embedder(image)
        context = torch.cat((image, e.projected_text), dim=1)
        self.window = WindowState(index, start, end, prefix, lq, y, mask, context)
        self.window.condition_seconds = self.sync() - self.condition_started
        self.check()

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
        for b, bn, t in e.steps:
            self.check()
            started = self.sync()
            ts_zero = 0
            if a.prefix_in_x and w.prefix > 0:
                latents[:, :, : w.prefix] = w.y[:, :, : w.prefix].float()
                if a.prefix_timestep_zero:
                    ts_zero = w.prefix
            ts = m.per_frame_timestep(t, 1, w.lq.shape[2], ts_zero)
            model_input = m.build_model_input(latents.to(e.dtype), w.mask, w.y)
            v = e.dit(
                hidden_states=model_input,
                timestep=ts,
                encoder_hidden_states=w.context,
                context_projected=True,
                return_dict=False,
            )[0]
            self.check()
            latents = m.bridge_step(
                latents, v, b, bn, a.bridge_sigma0, a.sampler, w.lq, gen
            )
            del v, model_input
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
        started = self.sync()
        for manager in e.transformer.layerwise_offload_managers:
            manager.release_all()
        torch.cuda.empty_cache()
        lo, hi = self.new_latents[w.index]
        self.out_stream.load()
        w.decoded = self.out_stream.decode(
            w.latents[:, :, lo - w.start : hi - w.start], final=w.index + 1 == len(self.plan)
        )
        self.out_stream.park()
        w.decode_seconds = self.sync() - started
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
        frames = ((frames + 1.0) * 127.5).round().clamp(0, 255)
        frames = frames.to(torch.uint8).permute(1, 2, 3, 0).contiguous().cpu().numpy()
        self.progress("encode")
        available = max(0, self.reader.decoded - f_lo)
        self.window_writer.submit(frames[:available])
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
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                self.resources[-1]["rss_kib"] = int(line.split()[1])
        self.pending_output = self.resources[-1]
        self.window = None
        if self.trace_enabled or w.index + 1 == len(self.plan):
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
            decode_mode=self.args.vae_stream_tiling,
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
        if self.window_writer is not None:
            self.window_writer.shutdown()
        if self.writer is not None and self.writer._proc is not None:
            proc, self.writer._proc = self.writer._proc, None
            if proc.poll() is None:
                proc.kill()
            proc.communicate()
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
        for manager in self.engine.transformer.layerwise_offload_managers:
            manager.release_all()
        torch.cuda.empty_cache()
