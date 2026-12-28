# SPDX-License-Identifier: Apache-2.0
from abc import ABC, abstractmethod
from typing import Any

from .manager import ModelManagerBase
from .time_evaluate import TimeEvaluateBase


class ModelAssemblerBase(ABC):
    def __init__(self):
        super().__init__()

    @abstractmethod
    def PreConfig(self) -> dict[str, Any]:
        return {}

    @abstractmethod
    def InferenceConfig(self) -> dict[str, Any]:
        return {}

    @abstractmethod
    def PostConfig(self) -> dict[str, Any]:
        return {}

    @abstractmethod
    def GlobalConfig(self) -> dict[str, Any]:
        return {}

    @abstractmethod
    def ModelName(self) -> str:
        return "@function_@basemodel_@version"

    @abstractmethod
    def InitModelManager(self, *args, **kwargs) -> ModelManagerBase:
        return None

    @abstractmethod
    def NewTimeEvaluate(self, *args, **kwargs) -> TimeEvaluateBase:
        return TimeEvaluateBase(*args, **kwargs)
