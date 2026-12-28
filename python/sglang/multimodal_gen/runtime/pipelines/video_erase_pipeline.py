# SPDX-License-Identifier: Apache-2.0
"""Explicit V3 pipeline. Wan and LTX's ordinary Diffusers registrations stay intact."""

from typing import ClassVar

from sglang.multimodal_gen.configs.pipeline_configs.erase import ErasePipelineConfig
from sglang.multimodal_gen.configs.sample.erase import EraseSamplingParams
from sglang.multimodal_gen.runtime.erase.group import EraseGroup
from sglang.multimodal_gen.runtime.pipelines_core.composed_pipeline_base import (
    ComposedPipelineBase,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch, Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.erase import (
    EraseInferenceStage,
    EraseMuxStage,
    ErasePrepareStage,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs


class VideoErasePipeline(ComposedPipelineBase):
    pipeline_name = "VideoErasePipeline"
    pipeline_config_cls = ErasePipelineConfig
    sampling_params_cls = EraseSamplingParams
    is_video_pipeline = True
    _required_config_modules: ClassVar[list[str]] = []

    def load_modules(self, server_args: ServerArgs, loaded_modules=None):
        cfg = server_args.pipeline_config
        if not isinstance(cfg, ErasePipelineConfig):
            raise TypeError("VideoErasePipeline needs ErasePipelineConfig")
        cfg.validate_server_args(server_args)
        self.group = EraseGroup(cfg, self.model_path)
        self.group.start()
        return dict(loaded_modules or {})

    def create_pipeline_stages(self, server_args: ServerArgs):
        self.add_stages(
            [
                ErasePrepareStage(self.group),
                EraseInferenceStage(self.group),
                EraseMuxStage(),
            ]
        )

    def forward(self, batch: Req, server_args: ServerArgs) -> OutputBatch:
        control = batch.sampling_params.erase_control
        if control:
            if control in ("kill", "restart"):
                self.group.close()
            if control in ("start", "restart"):
                self.group.start()
            return OutputBatch(output_file_paths=[], metrics=batch.metrics)
        self._install_component_residency_manager(server_args)
        result = self.executor.execute_with_profiling(self.stages, batch, server_args)
        return OutputBatch(
            output_file_paths=[result.extra["erase_result"]], metrics=result.metrics
        )


EntryClass = VideoErasePipeline
