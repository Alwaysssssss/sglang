from dataclasses import dataclass

from sglang.multimodal_gen.configs.pipeline_configs.base import (
    ModelTaskType,
    PipelineConfig,
)


@dataclass
class Sam3PipelineConfig(PipelineConfig):
    task_type: ModelTaskType = ModelTaskType.SEGMENTATION

    @staticmethod
    def create_http_router():
        from sglang.multimodal_gen.runtime.sam3.api import create_router

        return create_router()
