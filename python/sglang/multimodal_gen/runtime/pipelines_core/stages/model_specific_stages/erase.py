# SPDX-License-Identifier: Apache-2.0
"""Prepare once, run all SP ranks, then restore the original audio streams."""

import subprocess
import time
from pathlib import Path

from sglang.multimodal_gen.runtime.managers.progress_reporter import (
    get_progress_reporter,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import PipelineStage


class _EraseStage(PipelineStage):
    def __init__(self, group):
        super().__init__()
        self.group = group

    def dispatch(self, batch, operation, inputs):
        def report(percent):
            reporter = get_progress_reporter()
            if reporter is not None and batch.report_progress:
                reporter.step(batch.client_request_ids(), percent, 100)

        return self.group.dispatch(
            operation,
            inputs,
            check=lambda: self.check_cancelled(batch),
            report=report,
            deadline=batch.extra["erase_deadline"],
        )


class ErasePrepareStage(_EraseStage):
    def forward(self, batch: Req, server_args) -> Req:
        inputs = batch.sampling_params.erase_inputs
        timeout = inputs.get("timeout")
        batch.extra.setdefault(
            "erase_deadline", time.monotonic() + timeout if timeout else None
        )
        batch.extra["erase"] = self.dispatch(batch, "prepare", inputs)
        return batch


class EraseInferenceStage(_EraseStage):
    def forward(self, batch: Req, server_args) -> Req:
        # V3 interleaves crop, denoising and composition per temporal window.
        # The following window consumes the previous window's overlap.
        self.dispatch(batch, "infer", batch.extra["erase"])
        return batch


class EraseMuxStage(PipelineStage):
    def forward(self, batch: Req, server_args) -> Req:
        req = batch.extra["erase"]
        src = Path(req["videoUrl"])
        generated = Path(req["final_video_save_path"])
        result = src.with_name("result" + src.suffix)
        if not generated.stat().st_size:
            raise RuntimeError("Empty erase video")
        ffmpeg = (
            Path(server_args.pipeline_config.erase_root) / "ffmpeg-linux-x64/ffmpeg"
        )
        if not ffmpeg.is_file():
            ffmpeg = Path("/usr/local/ffmpeg7.1/bin/ffmpeg")
        deadline = batch.extra["erase_deadline"]
        proc = subprocess.run(
            [
                str(ffmpeg),
                "-hide_banner",
                "-i",
                str(generated),
                "-i",
                str(src),
                "-c",
                "copy",
                "-map",
                "0:v",
                "-map",
                "1:a?",
                "-y",
                str(result),
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=max(0.0, deadline - time.monotonic()) if deadline else None,
        )
        if proc.returncode or not result.stat().st_size:
            raise RuntimeError(f"Failed to mux erase video: {proc.stderr[-1000:]}")
        batch.extra["erase_result"] = str(result)
        return batch
