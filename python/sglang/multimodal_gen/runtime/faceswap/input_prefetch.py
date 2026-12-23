# SPDX-License-Identifier: Apache-2.0
"""Coordinate input branches for one serial FaceSwap request."""

from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from time import perf_counter
from types import SimpleNamespace

from .frames import frame_buckets
from .prepare import _check_version, _digest, _version


def guide_key(path, size, frames):
    """Key the compressed guide that the native processor would decode."""
    version = _version(path)
    digest = _digest(path, version, 128 << 20)
    key = (
        ("guide.mp4", digest, size[1], size[0], frames) if digest is not None else None
    )
    return version, key


def prepare_media(runner, frames, canvas):
    """Never resize or capture graphs concurrently with either branch."""
    media = runner.parallel_vae
    media.stats.update(encode_tiles=0, decode_tiles=0)
    media.stats.pop("streamed_frames", None)
    start = perf_counter()
    if runner.execution.get("adaptive_vae"):
        media.select_width(frames, canvas)
    if runner.execution.get("split_vae"):
        media.prepare_encode()
    return perf_counter() - start


class InputPrefetch:
    """Only the main thread selects devices and publishes outputs to the runner."""

    def __init__(self, runner):
        self.runner = runner
        self.stats = {}
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="h3-input")
        self._lock = Lock()
        self._canvas = None
        self._guide = self._vl = self._path = None
        self._start = perf_counter()
        self.resize_s = 0.0
        self.setup_failed = False

    def on_head(self, padded, n, warm):
        # The final video may correct the preview geometry. In this case
        # finish both speculative branches and use the ordinary input path.
        if self._canvas is not None:
            self.close()
            return
        import torch

        size = (padded.height, padded.width)
        frames = max(frame_buckets(n))
        runner = self.runner
        try:
            self.resize_s = prepare_media(runner, frames, size)
        except BaseException:
            # A partially captured graph or replica must not survive a retry.
            self.setup_failed = True
            raise
        if not warm and runner.execution.get("prefetch_vl"):
            from .vl_overlap import prefetch

            self._vl = self._pool.submit(prefetch, runner, padded.copy())
        self._stream = None
        if (
            not warm
            and runner.execution.get("early_guide")
            and runner.execution_stats.get("gpu_guide")
            and frames in runner.silence
            and min(size) >= 256
        ):
            # H3's graph path is deterministic even while the 4B model
            # uses its own cuDNN flags. Do not use eager tiles for tiny inputs.
            self._stream = torch.cuda.Stream(device=0)
            self._stream.wait_stream(torch.cuda.current_stream(0))
        with self._lock:
            self._canvas = size, frames
            self._schedule()

    def on_guide(self, path, size, frames):
        # Called by the writer after validating the actual encoded media.
        with self._lock:
            self._path = path, tuple(size), frames
            self._schedule()

    def _schedule(self):
        if self._canvas is None or self._path is None or self._stream is None:
            return
        if self._canvas != self._path[1:] or self._guide is not None:
            return
        self._guide = self._pool.submit(self._encode, *self._path)

    def _encode(self, path, size, frames):
        import torch
        from lightx2v.models.runners.minimax_h3.minimax_h3_runner import MiniMaxH3Runner
        from lightx2v.utils.profiler import no_sync_profiling

        from .guide import try_encode_guide

        start = perf_counter()
        self.stats["guide_start_s"] = start - self._start
        version, key = guide_key(path, size, frames)
        runner = self.runner
        if (
            key is None
            or (runner.guide_latent is not None and runner.guide_latent[0] == key)
            or (
                runner.input_cache is not None
                and runner.input_cache.get("guide_latent", key) is not None
            )
        ):
            return None
        # The native packer only needs this private request geometry. Never
        # mutate runner.input_info or its scheduler from a preparation thread.
        context = SimpleNamespace(
            input_info=SimpleNamespace(
                guide_video_path=str(path), guide_audio="silence"
            ),
            request_width=size[1],
            request_height=size[0],
            request_num_frames=frames,
            audio_vae=runner.audio_vae,
        )
        with (
            torch.cuda.device(0),
            torch.cuda.stream(self._stream),
            torch.no_grad(),
            no_sync_profiling(),
        ):
            try:
                guides = MiniMaxH3Runner._prepare_guides(context)
                _check_version(path, version, "Encoded guide")
                if len(guides) != 1 or guides[0].frames.shape[0] != frames:
                    return None
                guides[0].waveform = None
                with runner.parallel_vae.peer_only():
                    result = try_encode_guide(
                        guides, runner.video_vae, runner.audio_vae
                    )
                if result is None:
                    return None
                video, _, transferred = result
                self.stats.update(
                    guide_bytes=transferred, guide_s=perf_counter() - start
                )
                return key, video[0]
            except torch.cuda.OutOfMemoryError:
                self.stats["guide_fallback"] = "cuda_oom"
                return None
            finally:
                self._stream.synchronize()

    def attach(self):
        if self._vl is not None:
            self.runner.vl_plan = self._vl.result()
            self._vl = None
            if self.runner.vl_plan is not None:
                self.stats["vl"] = self.runner.vl_plan.stats
        self.stats["prepare_done_s"] = perf_counter() - self._start

    def take_guide(self, key):
        if self._guide is None:
            return None
        start = perf_counter()
        item = self._guide.result()
        self._guide = None
        self.stats["guide_wait_s"] = perf_counter() - start
        self.stats["guide_used"] = item is not None and item[0] == key
        if self.stats["guide_used"]:
            return item[1]
        return None

    def close(self):
        with self._lock:
            runner = self.runner
            if runner is None:
                return
            # A writer can still be finishing its guide after a 4B retry.
            self._canvas = None
        self._pool.shutdown(wait=True)
        self.runner = None
        runner.ahead = None
        if self._vl is not None and self._vl.exception() is None:
            runner.vl_plan = self._vl.result()
        if runner.vl_plan is not None:
            from .vl_overlap import discard

            discard(runner)
        self._guide = self._vl = None
