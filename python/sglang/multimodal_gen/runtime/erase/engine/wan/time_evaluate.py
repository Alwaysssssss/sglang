# SPDX-License-Identifier: Apache-2.0
from functools import cached_property

from ..manager.time_evaluate import EraseTimeEvaluateBase


class EraseWan2_2TimeEvaluate(EraseTimeEvaluateBase):
    def __init__(self):
        super().__init__()

    # set_num_inference updates this particular recorder's step count in place.
    @cached_property
    def refer_time(self):
        return {
            "start": 0,
            "video_decode": 2,
            "preprocess": 5,
            "t5": 2,
            "vae_encode": 5,
            "transformer_blocks": [4, 60],
            "vae_decode": 10,
            "postprocess": 5,
            "video_encode": 2,
            "end": 0,
        }
