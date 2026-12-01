# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass
import math
import re
from pathlib import Path

from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.runtime.wan21_vsr.output_format import output_suffix


@dataclass
class Wan21VSRSamplingParams(SamplingParams):
    # Actual text comes exclusively from the startup recipe.
    prompt: str = ""
    negative_prompt: str = ""
    num_inference_steps: int = 3
    adjust_frames: bool = False
    enable_sequence_shard: bool = False
    video_input_path: str | None = None
    target_size: str | None = None
    scale: float | None = None
    max_frames: int | None = None
    color_fix: str = "mean_std"
    color_fix_max_gain: float = 1.5
    crf: float = 12
    x264_preset: str = "slow"
    video_bitrate: str | None = None
    output_format: str = "source"
    preserve_audio: bool = True
    overwrite: bool = False
    progress_path: str | None = None

    def _set_output_file_name(self):
        if self.output_file_name and Path(self.output_file_name).name == self.output_file_name:
            # Directory restores retain explicit basenames, including Unicode.
            self._set_output_file_ext()
        else:
            super()._set_output_file_name()

    def _set_output_file_ext(self):
        suffix = output_suffix(self.video_input_path, self.output_format)
        self.output_file_name = str(Path(self.output_file_name).with_suffix(suffix))

    def validate_vsr(self):
        if self.output_format not in ("source", "mp4"):
            raise ValueError("output_format must be source or mp4")
        if not self.video_input_path:
            raise ValueError("video_input_path is required")
        if self.prompt or self.negative_prompt or self.image_path:
            raise ValueError("Wan21 VSR uses fixed recipe text and no reference image")
        if self.prompt_path or self.boundary_ratio is not None or self.teacache_params:
            raise ValueError(
                "Prompt files, boundary_ratio and TeaCache parameters are unsupported"
            )
        if self.generator_device not in (None, "cuda", "cuda:0"):
            raise ValueError("Wan21 VSR samples noise on its CUDA device")
        if self.adjust_frames or self.num_frames_round_down:
            raise ValueError("Wan21 VSR preserves actual source frame counts")
        if self.output_quality not in (None, "default"):
            raise ValueError(
                "Use crf/video_bitrate; generic output_quality is unsupported"
            )
        if self.num_inference_steps != 3 or self.guidance_scale != 1:
            raise ValueError(
                "Wan21 VSR requires the three-step Euler student with CFG=1"
            )
        for name in (
            "enable_teacache",
            "enable_upscaling",
            "enable_frame_interpolation",
            "return_frames",
            "return_trajectory_latents",
            "return_trajectory_decoded",
            "enable_sequence_shard",
        ):
            if getattr(self, name):
                raise ValueError(f"{name} is unsupported by Wan21 VSR")
        if self.num_outputs_per_prompt != 1:
            raise ValueError("Wan21 VSR accepts one video per request")
        if self.height is not None or self.width is not None or self.num_frames != 1:
            raise ValueError(
                "Use target_size/scale and max_frames; generic dimensions/frame counts are unsupported"
            )
        if self.fps != 24:
            raise ValueError(
                "FPS overrides are unsupported; the source FPS is preserved"
            )
        if (
            self.true_cfg_scale is not None
            or self.guidance_rescale
            or self.cfg_normalization
        ):
            raise ValueError("CFG overrides are unsupported")
        if self.guidance_scale_2 not in (None, 1.0):
            raise ValueError("guidance_scale_2 is unsupported")
        if not self.save_output or not self.return_file_paths_only:
            raise ValueError("Wan21 VSR returns completed files only")
        if self.target_size:
            match = re.fullmatch(r"([0-9]+)[xX]([0-9]+)", self.target_size)
            if not match or any(int(x) <= 0 or int(x) % 2 for x in match.groups()):
                raise ValueError("target_size must be positive even HxW")
        if self.scale is not None and (
            not math.isfinite(self.scale) or self.scale <= 0
        ):
            raise ValueError("scale must be finite and positive")
        if self.scale is not None and self.target_size is not None:
            raise ValueError("Provide target_size or scale, not both")
        if self.max_frames is not None and self.max_frames < 1:
            raise ValueError("max_frames must be positive")
        if self.color_fix not in ("mean_std", "mean", "none"):
            raise ValueError("Invalid color_fix")
        if not math.isfinite(self.color_fix_max_gain) or self.color_fix_max_gain < 1:
            raise ValueError("color_fix_max_gain must be finite and >= 1")
        if not 0 <= self.crf <= 51:
            raise ValueError("crf must be in [0, 51]")
        if self.x264_preset not in (
            "ultrafast",
            "superfast",
            "veryfast",
            "faster",
            "fast",
            "medium",
            "slow",
            "slower",
            "veryslow",
            "placebo",
        ):
            raise ValueError("Invalid x264_preset")

    @classmethod
    def from_user_kwargs(cls, server_args, *args, **kwargs):
        if kwargs.pop("diffusers_kwargs", None):
            raise ValueError("diffusers_kwargs is unsupported by Wan21 VSR")
        params = cls(*args, **kwargs)
        params.validate_vsr()
        params._adjust(server_args)
        params._validate_with_pipeline_config(server_args.pipeline_config)
        params.validate_vsr()
        return params
