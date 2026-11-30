from contextlib import ExitStack
from pathlib import Path

from sglang.multimodal_gen.configs.pipeline_configs.sam3 import Sam3PipelineConfig
from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.runtime.pipelines_core.composed_pipeline_base import (
    ComposedPipelineBase,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import PipelineStage
from sglang.multimodal_gen.runtime.platforms import current_platform


class PrepareInputs(PipelineStage):
    def forward(self, batch, server_args):
        batch.segmentation.prepare()
        return batch


class EncodeMedia(PipelineStage):
    def forward(self, batch, server_args):
        batch.segmentation.encode()
        return batch


class SegmentPrompts(PipelineStage):
    def forward(self, batch, server_args):
        batch.segmentation.segment()
        return batch


class PropagateVideo(PipelineStage):
    def forward(self, batch, server_args):
        batch.segmentation.propagate()
        return batch


class ExportMasks(PipelineStage):
    def forward(self, batch, server_args):
        batch.output = batch.segmentation.export()
        return batch


class Sam3Pipeline(ComposedPipelineBase):
    pipeline_name = "Sam3Pipeline"
    pipeline_config_cls = Sam3PipelineConfig
    sampling_params_cls = SamplingParams
    _required_config_modules = []

    def load_modules(self, server_args, loaded_modules=None):
        from sglang.multimodal_gen.runtime.sam3.inputs import SUITES
        from sglang.multimodal_gen.runtime.sam3.runtime import (
            RuntimeConfig,
            RuntimeOwner,
        )

        if server_args.num_gpus != 1:
            raise ValueError("SAM3 serving currently uses one GPU per worker")
        owner = RuntimeOwner(
            RuntimeConfig(
                checkpoint=Path(self.model_path), device=current_platform.device_type
            )
        )
        owner.initialize(set(SUITES))
        return {"sam3": owner}

    def prepare_service(self):
        from sglang.multimodal_gen.runtime.sam3.inputs import SUITES

        if not current_platform.is_cpu() or self.server_args.warmup:
            self.modules["sam3"].warm_up(set(SUITES))

    def create_pipeline_stages(self, server_args):
        self.add_stages(
            [
                PrepareInputs(),
                EncodeMedia(),
                SegmentPrompts(),
                PropagateVideo(),
                ExportMasks(),
            ]
        )

    def forward(self, batch, server_args):
        from sglang.multimodal_gen.runtime.sam3.inference import SegmentationRun

        if batch.is_warmup:
            return OutputBatch(metrics=batch.metrics)
        owner = self.modules["sam3"]
        with owner.locked(), ExitStack() as stack:
            batch.segmentation = SegmentationRun(
                owner, batch.extra["segmentation"], stack
            )
            try:
                super().forward(batch, server_args)
                return OutputBatch(output=batch.output, metrics=batch.metrics)
            finally:
                del batch.segmentation


EntryClass = Sam3Pipeline
