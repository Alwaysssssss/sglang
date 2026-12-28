# SPDX-License-Identifier: Apache-2.0
from typing import Any

import torch

from ..manager.assembler import EraseModelAssemblerBase
from .manager import EraseLtx095Manager
from .time_evaluate import EraseLtx095TimeEvaluate


class EraseLtx095Assembler(EraseModelAssemblerBase):
    def __init__(self):
        super().__init__()

    def PreConfig(self) -> dict[str, Any]:
        return {
            "align_w": 32,
            "align_h": 32,
            "EXPECT_INFER_LEN": 121,
            "MIN_INFER_LEN": 41,
            "TIME_SAMPLE": 8,
            "TIME_SHIFT": 1,
            "mask_one_channel": 8,
            "time_overlap": 9,
        }

    def InferenceConfig(self) -> dict[str, Any]:
        return {
            "vae": {
                "decode": {"temb": torch.tensor([0.0])},
                "memory": {1: 50, 2: 30, 4: 20},
            }
        }

    def PostConfig(self) -> dict[str, Any]:
        return {}

    def GlobalConfig(self) -> dict[str, Any]:
        return {}

    def ModelName(self) -> str:
        return "earse_ltxvideo0.9.5_v1.0"

    def InitModelManager(self, *args, **kwargs) -> EraseLtx095Manager:
        return EraseLtx095Manager(*args, **kwargs)

    def NewTimeEvaluate(self, *args, **kwargs) -> EraseLtx095TimeEvaluate:
        return EraseLtx095TimeEvaluate(*args, **kwargs)
