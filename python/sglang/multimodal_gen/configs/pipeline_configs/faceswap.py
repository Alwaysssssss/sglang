# SPDX-License-Identifier: Apache-2.0
"""Deployment settings for a single MiniMax-H3 guide_inv worker."""

from dataclasses import dataclass, field

from sglang.multimodal_gen.configs.pipeline_configs.base import PipelineConfig
from sglang.multimodal_gen.configs.task_type import ModelTaskType


@dataclass
class FaceSwapPipelineConfig(PipelineConfig):
    task_type: ModelTaskType = ModelTaskType.FACE_SWAP
    faceswap_root: str = "/app"
    data_root: str = ""
    qwen_path: str = ""
    faceswap_lora: str = ""
    reference: bool = False
    preload: bool = True
    adaln: bool = True
    precompute_head: list | None = None
    execution: dict = field(default_factory=dict)

    # The H3 runner owns the canvas, mixed BF16/FP32 layers and block offload.
    skip_input_image_preprocess: bool = True
    enable_autocast: bool = False
    should_use_guidance: bool = False
    supports_auto_residency: bool = False

    def supports_disaggregation(self) -> bool:
        return False

    def validate_server_args(self, server_args) -> None:
        if server_args.num_gpus != 1:
            raise ValueError("FaceSwap requires one GPU per worker")
        if not server_args.output_path:
            raise ValueError("FaceSwap needs an output_path for local video jobs")
        if server_args.warmup_mode != "off":
            raise ValueError("FaceSwap needs real inputs, use --warmup-mode off")
        for name in ("faceswap_root", "data_root", "qwen_path", "faceswap_lora"):
            if not getattr(self, name):
                raise ValueError(f"Missing FaceSwap deployment setting {name}")
