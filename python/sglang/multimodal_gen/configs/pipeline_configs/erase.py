# SPDX-License-Identifier: Apache-2.0
"""Video erasure deployment settings. Model ranks use the V3 CUDA environment."""

from dataclasses import dataclass

from sglang.multimodal_gen.configs.pipeline_configs.base import PipelineConfig
from sglang.multimodal_gen.configs.task_type import ModelTaskType


@dataclass
class ErasePipelineConfig(PipelineConfig):
    task_type: ModelTaskType = ModelTaskType.VIDEO_ERASE
    config_dir: str = "/etc/sglang/erase"
    model_python: str = "/opt/conda/bin/python"
    model_version: str = "wan2.2"
    world_size: int = 2
    master_port: int = 22500
    steps: int = 50
    service_seed: int = 42
    archive_root: str = ""

    skip_input_image_preprocess: bool = True
    enable_autocast: bool = False
    should_use_guidance: bool = False
    supports_auto_residency: bool = False

    def supports_disaggregation(self) -> bool:
        return False

    def validate_server_args(self, server_args) -> None:
        if server_args.num_gpus != 1 or server_args.batching_max_size != 1:
            raise ValueError("Erase uses one scheduler per model group, batch size 1")
        if self.model_version not in ("wan2.2", "ltx0.9.5"):
            raise ValueError("Expected wan2.2 or ltx0.9.5")
        if self.world_size < 1 or self.steps < 1:
            raise ValueError("Erase world_size and steps must be positive")
        if server_args.warmup_mode != "off" or not server_args.output_path:
            raise ValueError(
                "Erase requires real inputs, warmup off and an output path"
            )
