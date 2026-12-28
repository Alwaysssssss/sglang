# SPDX-License-Identifier: Apache-2.0
"""Keep V3 controls separate from generic generation defaults."""

from dataclasses import dataclass, field

from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams


@dataclass
class EraseSamplingParams(SamplingParams):
    prompt_optional = True
    prompt: str = ""
    negative_prompt: str = ""
    adjust_frames: bool = False
    num_inference_steps: int = 50
    erase_inputs: dict = field(default_factory=dict, repr=False)
    erase_control: str = ""

    def _validate_with_pipeline_config(self, pipeline_config) -> None:
        super()._validate_with_pipeline_config(pipeline_config)
        if self.erase_control:
            if (
                self.erase_control not in ("start", "kill", "restart")
                or self.erase_inputs
            ):
                raise ValueError("Invalid erase control request")
        elif not self.erase_inputs or self.num_outputs_per_prompt != 1:
            raise ValueError("Use POST /generate with a single V3 video request")
