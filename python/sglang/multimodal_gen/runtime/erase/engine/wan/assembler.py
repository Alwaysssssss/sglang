# SPDX-License-Identifier: Apache-2.0
from typing import Any

from ..manager.assembler import EraseModelAssemblerBase
from .manager import EraseWan2_2Manager
from .time_evaluate import EraseWan2_2TimeEvaluate


class EraseWan2_2Assembler(EraseModelAssemblerBase):
    def __init__(self):
        super().__init__()

    def PreConfig(self) -> dict[str, Any]:
        return {
            "align_w": 32,
            "align_h": 32,
            "EXPECT_INFER_LEN": 81,
            "MIN_INFER_LEN": 33,
            "TIME_SAMPLE": 4,
            "TIME_SHIFT": 1,
            "mask_one_channel": False,
            "time_overlap": 9,
        }

    def InferenceConfig(self) -> dict[str, Any]:
        return {"vae": {"memory": {1: 40, 2: 27, 4: 20}}}

    def PostConfig(self) -> dict[str, Any]:
        return {}

    def GlobalConfig(self) -> dict[str, Any]:
        return {}

    def ModelName(self) -> str:
        return "earse_wan2.2_v1.0"

    def InitModelManager(self, *args, **kwargs) -> EraseWan2_2Manager:
        return EraseWan2_2Manager(*args, **kwargs)

    def NewTimeEvaluate(self, *args, **kwargs) -> EraseWan2_2TimeEvaluate:
        return EraseWan2_2TimeEvaluate(*args, **kwargs)
