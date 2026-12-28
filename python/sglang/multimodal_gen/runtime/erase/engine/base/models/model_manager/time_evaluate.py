# SPDX-License-Identifier: Apache-2.0
from abc import ABC


class TimeEvaluateBase(ABC):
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

    def set_num_inference(self, num_inference: int):
        self.refer_time["transformer_blocks"][1] = num_inference

    def sum(self, pos: str | tuple = "end") -> int:
        if pos is None:
            pos = "end"

        if isinstance(pos, str):
            pos = (pos, 0)

        assert pos[0] in self.refer_time, "pos is unknown"
        total = 0
        for key, value in self.refer_time.items():
            if pos[0] == key:
                if isinstance(value, (tuple, list)):
                    if pos[1] < 0:
                        total += value[0] * value[1]
                    else:
                        total += value[0] * (pos[1] + 1)
                else:
                    total += value
                break
            else:
                if isinstance(value, (tuple, list)):
                    total += value[0] * value[1]
                else:
                    total += value
        return total

    def cost(self, name: str):
        if name in self.refer_time:
            value = self.refer_time[name]
            if isinstance(value, (tuple, list)):
                return value[0]
            else:
                return value
        else:
            return 0.0
