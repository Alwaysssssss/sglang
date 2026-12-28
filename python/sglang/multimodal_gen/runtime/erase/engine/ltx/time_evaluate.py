# SPDX-License-Identifier: Apache-2.0
from ..manager.time_evaluate import EraseTimeEvaluateBase


class EraseLtx095TimeEvaluate(EraseTimeEvaluateBase):
    def __init__(self):
        super().__init__()

    @property
    def refer_time(self):
        return {
            "start": 0,
            "video_decode": 2,
            "preprocess": 5,
            "t5": 2,
            "vae_encode": 5,
            "transformer_blocks": [4, 60],
            "vae_decode": 20,
            "postprocess": 5,
            "video_encode": 2,
            "end": 0,
        }
