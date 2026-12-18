# SPDX-License-Identifier: Apache-2.0
"""Explicitly selected H3 guide_inv pipeline. Leave ordinary MiniMax-H3 routing intact."""

from argparse import Namespace
from pathlib import Path
from typing import ClassVar

import torch
from sglang.multimodal_gen.configs.pipeline_configs.faceswap import (
    FaceSwapPipelineConfig,
)
from sglang.multimodal_gen.configs.sample.faceswap import FaceSwapSamplingParams
from sglang.multimodal_gen.runtime.faceswap.cli import build_pipeline
from sglang.multimodal_gen.runtime.pipelines_core.composed_pipeline_base import (
    ComposedPipelineBase,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch, Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.faceswap import (
    FaceSwapInferenceStage,
    FaceSwapPostprocessStage,
    FaceSwapPrepareStage,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs


class MiniMaxH3FaceSwapPipeline(ComposedPipelineBase):
    pipeline_name = "MiniMaxH3FaceSwapPipeline"
    pipeline_config_cls = FaceSwapPipelineConfig
    sampling_params_cls = FaceSwapSamplingParams
    is_video_pipeline = True
    _required_config_modules: ClassVar[list[str]] = []

    def load_modules(self, server_args: ServerArgs, loaded_modules=None) -> dict:
        cfg = server_args.pipeline_config
        if not isinstance(cfg, FaceSwapPipelineConfig):
            raise TypeError("FaceSwap requires FaceSwapPipelineConfig")
        cfg.validate_server_args(server_args)
        # Wait for the model worker before publishing the scheduler as ready.
        self.engine = build_pipeline(
            Namespace(
                faceswap_root=Path(cfg.faceswap_root),
                model_path=Path(self.model_path),
                qwen_path=Path(cfg.qwen_path),
                lora=Path(cfg.faceswap_lora),
                data_root=Path(cfg.data_root),
                output_root=Path(server_args.output_path),
                reference=cfg.reference,
                preload=cfg.preload,
                adaln=cfg.adaln,
                precompute_head=cfg.precompute_head,
                execution=cfg.execution,
            )
        )
        return dict(loaded_modules or {})

    def create_pipeline_stages(self, server_args: ServerArgs):
        self.add_stages(
            [
                FaceSwapPrepareStage(self.engine),
                FaceSwapInferenceStage(self.engine),
                FaceSwapPostprocessStage(self.engine),
            ]
        )

    @torch.inference_mode(False)
    @torch.no_grad()
    def forward(self, batch: Req, server_args: ServerArgs) -> OutputBatch:
        # In-place prefetch copies require ordinary tensors. Keep the original
        # runner's grad mode even when invoked from an inference-mode worker.
        self._install_component_residency_manager(server_args)
        result = self.executor.execute_with_profiling(self.stages, batch, server_args)
        params = result.sampling_params
        ext = (
            Path(params.video_input_path).suffix.lower()
            if params.source_format
            else ".mp4"
        )
        return OutputBatch(
            output_file_paths=[str(params.runtime_job.out / ("result" + ext))],
            metrics=result.metrics,
        )


EntryClass = MiniMaxH3FaceSwapPipeline
