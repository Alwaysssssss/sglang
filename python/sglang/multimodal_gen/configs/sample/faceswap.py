# SPDX-License-Identifier: Apache-2.0
"""Paired local media inputs for the MiniMax-H3 FaceSwap pipeline."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.runtime.faceswap.denoising import DenoiseProfile, Denoising
from sglang.multimodal_gen.runtime.faceswap.frames import (
    DEFAULT_FRAME_STRATEGY,
    FrameStrategy,
    validate_frames,
)


@dataclass
class FaceSwapSamplingParams(SamplingParams):
    # The worker derives the prompt from the padded head and probes the source
    # before choosing H3 buckets. Keep the generic frame alignment disabled.
    prompt_optional = True
    prompt: str = ""
    negative_prompt: str = ""
    num_inference_steps: int = 29
    adjust_frames: bool = False
    video_input_path: str = ""
    head_image_path: str = ""
    staged_dir: str | None = None
    preserve_audio: bool | None = None
    source_format: bool = False
    swap_num_frames: int | str = "auto"
    frame_strategy: FrameStrategy = DEFAULT_FRAME_STRATEGY
    denoise_profile: DenoiseProfile | None = None
    faster_steps: int | None = None
    runtime_job: Any = field(
        default=None, init=False, repr=False, metadata={"batch_sig_exclude": True}
    )

    def _validate_with_pipeline_config(self, pipeline_config) -> None:
        super()._validate_with_pipeline_config(pipeline_config)
        for name in ("video_input_path", "head_image_path"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value or Path(value).is_absolute():
                raise ValueError(f"{name} must be relative to data_root")
        if self.video_path or self.prompt or self.prompt_path:
            raise ValueError("FaceSwap uses video_input_path and a generated prompt")
        if self.num_inference_steps != 29 or self.num_outputs_per_prompt != 1:
            raise ValueError("FaceSwap produces one video with 29 denoising steps")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("FaceSwap requires one unsigned 32-bit seed")
        validate_frames(self.swap_num_frames, self.frame_strategy)
        self.denoise_profile, self.faster_steps = Denoising.resolve(
            pipeline_config.execution,
            self.denoise_profile,
            self.faster_steps,
            reference=pipeline_config.reference,
        )

    def validate_video_final_outputs(
        self, output_paths: list[str], req: Any
    ) -> dict[str, str]:
        # The post stage verifies the frame count and restores the source rate.
        # The generic video defaults still describe the internal 24 fps guide.
        (output,) = output_paths
        path = Path(output)
        if not path.is_file() or not path.stat().st_size:
            raise ValueError("Missing FaceSwap result")
        from sglang.multimodal_gen.runtime.faceswap.media import result_fields

        return result_fields(path)
