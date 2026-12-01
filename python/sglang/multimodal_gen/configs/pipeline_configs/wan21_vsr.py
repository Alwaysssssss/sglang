# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass

from sglang.multimodal_gen.configs.pipeline_configs.base import ModelTaskType
from sglang.multimodal_gen.configs.pipeline_configs.wan import WanI2V720PConfig


@dataclass
class Wan21VSRPipelineConfig(WanI2V720PConfig):
    """Fixed Wan2.1 student recipe and continuous VAE configuration."""

    task_type: ModelTaskType = ModelTaskType.VSR
    precision: str = "bf16"
    vae_precision: str = "bf16"
    text_encoder_precisions: tuple[str, ...] = ("bf16",)
    flow_shift: float | None = None
    vae_tiling: bool = False
    vae_sp: bool = False
    lora_dir: str | None = None
    base_transformer: str | None = None
    train_args: str | None = None
    vae_cache_offload: str = "auto"
    vae_stream_tiling: str = "none"
    vae_tile: int = 960
    vae_tile_overlap: int = 128
    infer_chunk_tokens: int = 28800

    def adjust_num_frames(self, num_frames):
        # Preserve real frame counts, including non-4n+1 diagnostic inputs.
        return num_frames
