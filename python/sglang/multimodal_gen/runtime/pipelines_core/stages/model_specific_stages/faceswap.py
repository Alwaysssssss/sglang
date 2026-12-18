# SPDX-License-Identifier: Apache-2.0
"""SGLang stages for a single guide video and head reference."""

from sglang.multimodal_gen.runtime.faceswap.pipeline import FaceSwapEngine
from sglang.multimodal_gen.runtime.managers.progress_reporter import (
    get_progress_reporter,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import PipelineStage
from sglang.multimodal_gen.runtime.server_args import ServerArgs


class _FaceSwapStage(PipelineStage):
    def __init__(self, engine: FaceSwapEngine):
        super().__init__()
        self.engine = engine

    def report(self, batch: Req, percent: int):
        self.check_cancelled(batch)
        reporter = get_progress_reporter()
        if reporter is not None and batch.report_progress:
            reporter.step(batch.client_request_ids(), percent, 100)


class FaceSwapPrepareStage(_FaceSwapStage):
    def forward(self, batch: Req, server_args: ServerArgs) -> Req:
        params = batch.sampling_params
        request = self.engine.request(
            {
                "video": params.video_input_path,
                "head_image": params.head_image_path,
                "num_frames": params.swap_num_frames,
                "frame_strategy": params.frame_strategy,
                "denoise_profile": params.denoise_profile,
                "faster_steps": params.faster_steps,
                "seed": params.seed,
                "staged_dir": params.staged_dir,
                "preserve_audio": params.preserve_audio,
                "source_format": params.source_format,
            }
        )
        batch.sampling_params.runtime_job = self.engine.prepare(
            request, batch.request_id
        )
        self.report(batch, 5)
        return batch


class FaceSwapInferenceStage(_FaceSwapStage):
    def forward(self, batch: Req, server_args: ServerArgs) -> Req:
        self.engine.infer(
            batch.sampling_params.runtime_job, lambda p: self.report(batch, p)
        )
        return batch


class FaceSwapPostprocessStage(_FaceSwapStage):
    def forward(self, batch: Req, server_args: ServerArgs) -> Req:
        job = batch.sampling_params.runtime_job
        self.engine.post(job)
        return batch
