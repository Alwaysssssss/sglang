"""Optional host-clock measurements for the serial SAM3 worker.

Enable with SGLANG_SAM3_BENCHMARK_METRICS=1 before starting the service.
These durations include existing model synchronizations, decoding and output IO;
they are not CUDA kernel timings. No additional CUDA synchronization is issued.
"""

from __future__ import annotations

import os
import time
from functools import wraps


def measured_stage(method):
    """Measure the same stage methods used by both run_job and the pipeline."""

    @wraps(method)
    def measured(run, *args, **kwargs):
        metrics = run.benchmark
        if metrics is None:
            return method(run, *args, **kwargs)
        started = time.perf_counter()
        try:
            result = method(run, *args, **kwargs)
        finally:
            metrics.stage_seconds[method.__name__] = time.perf_counter() - started
        if method.__name__ == "export":
            result["benchmark_metrics"] = metrics.finish(run)
        return result

    return measured


class RequestBenchmark:
    """Measure one request while RuntimeOwner's serial lock is held.

    CUDA peaks belong to the PyTorch allocator in this worker process. They do
    not include other CUDA processes or all driver/device allocations.
    """

    @classmethod
    def create(cls, owner, legacy):
        if legacy or os.getenv("SGLANG_SAM3_BENCHMARK_METRICS") != "1":
            return None
        return cls(owner)

    def __init__(self, owner):
        self.started = time.perf_counter()
        self.owner = owner
        self.stage_seconds = {}
        self.first_frame_ready_seconds = None
        self.first_frame_index = None
        self.first_frame_object_count = None
        self.frame_write_seconds = 0.0
        self.frames_written = 0
        torch = owner._torch
        self.cuda = (
            torch.cuda
            if torch is not None and str(owner.config.device).startswith("cuda")
            else None
        )
        self.memory_before = None
        if self.cuda is not None:
            # Requests share a serial Owner lock, so this reset cannot overlap
            # another request in this worker. It does not empty the allocator.
            self.cuda.reset_peak_memory_stats(0)
            self.memory_before = {
                "allocated_before_bytes": int(self.cuda.memory_allocated(0)),
                "reserved_before_bytes": int(self.cuda.memory_reserved(0)),
            }

    def write_frame(self, sink, frame, result):
        if self.first_frame_ready_seconds is None:
            self.first_frame_ready_seconds = time.perf_counter() - self.started
            self.first_frame_index = int(frame)
            self.first_frame_object_count = len(result["ids"])
        started = time.perf_counter()
        sink.write(frame, result)
        self.frame_write_seconds += time.perf_counter() - started
        self.frames_written += 1

    def finish(self, run):
        # Export has finished; ExitStack still owns the live video session.
        # Metadata assembly and subsequent session cleanup are excluded here.
        elapsed = time.perf_counter() - self.started
        config = self.owner.config
        torch = self.owner._torch
        memory = None
        environment = {
            "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
            "torch_version": str(torch.__version__) if torch is not None else None,
            "cuda_version": getattr(getattr(torch, "version", None), "cuda", None),
            "gpu_name": None,
            "gpu_total_memory_bytes": None,
        }
        if self.cuda is not None:
            memory = {
                **self.memory_before,
                "peak_allocated_bytes": int(self.cuda.max_memory_allocated(0)),
                "peak_reserved_bytes": int(self.cuda.max_memory_reserved(0)),
                "allocated_at_export_bytes": int(self.cuda.memory_allocated(0)),
                "reserved_at_export_bytes": int(self.cuda.memory_reserved(0)),
            }
            properties = self.cuda.get_device_properties(0)
            environment["gpu_name"] = properties.name
            environment["gpu_total_memory_bytes"] = int(properties.total_memory)
        loader = None
        if run.video:
            predictor = self.owner.video_predictor
            state = predictor._get_session(run.sid)["state"]
            frame_cache = getattr(state.get("input_batch"), "img_batch", None)
            loader = {
                "video_loader_type": getattr(predictor, "video_loader_type", None),
                "async_loading_frames": getattr(
                    predictor, "async_loading_frames", None
                ),
                "frame_cache_class": (
                    type(frame_cache).__name__ if frame_cache is not None else None
                ),
            }
        return {
            "schema_version": 1,
            "timing_scope": (
                "runtime_creation_through_export_excludes_session_cleanup_and_http_queue"
            ),
            "runtime_seconds": elapsed,
            "stage_seconds": dict(self.stage_seconds),
            "first_frame_ready_seconds": self.first_frame_ready_seconds,
            "first_frame_index": self.first_frame_index,
            "first_frame_object_count": self.first_frame_object_count,
            # Only sink.write calls; ZIP finalization stays in propagate's time.
            "frame_write_seconds": self.frame_write_seconds,
            "frames_written": self.frames_written,
            "runtime_config": {
                "checkpoint": str(config.checkpoint),
                "device": str(config.device),
                "compile": config.compile,
                "threads": config.threads,
                "seed": config.seed,
                "offload_video_to_cpu": config.offload_video_to_cpu,
            },
            "video_loader": loader,
            "owner_status": self.owner.status(),
            "cuda_memory": memory,
            "environment": environment,
        }
