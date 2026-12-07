# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

from sglang.multimodal_gen.configs.sample.diffusers_generic import (
    DiffusersGenericSamplingParams,
)
from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.configs.sample.videoedit_wan import (
    WanVideoEditSamplingParams,
)
from sglang.multimodal_gen.configs.sample.vsr import (
    WanVRSamplingParams,
)

__all__ = [
    "SamplingParams",
    "DiffusersGenericSamplingParams",
    "WanVideoEditSamplingParams",
    "WanVRSamplingParams",
    "Wan21VSRSamplingParams",
]

from sglang.multimodal_gen.configs.sample.wan21_vsr import Wan21VSRSamplingParams
