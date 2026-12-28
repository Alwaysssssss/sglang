# SPDX-License-Identifier: Apache-2.0
import time
from abc import ABC, abstractmethod
from enum import IntEnum
from typing import Any

import torch
from torch import nn


class FlexibleSupportStagesEnum(IntEnum):
    # not support
    NoneSupport = 0

    # can optimize memory usage, but there is no performance optimization
    OnlyFunctionWithoutMemOpt = 1

    # reduce memory usage with lower costs
    FullSupport = 2


class FlexibleMemoryTypeEnum(IntEnum):
    PageableMemory = 0
    PinMemory = 1
    FederatedPinMemory = 2


class FlexibleModuleExtentBase(ABC):
    """
    Base model for flexible module extent.

    load the weights before running, and offload them after running, only use the current stream.
    """

    def __init__(
        self,
    ):
        super().__init__()
        self.__is_flexible__ = True

    def is_flexible(self) -> bool:
        return self.__is_flexible__

    @abstractmethod
    def weight_onload(self, label=""):
        pass

    @abstractmethod
    def inference(self, label="", *argc, **kwargs) -> Any:
        pass

    @abstractmethod
    def weight_offload(self, label=""):
        pass

    def forward(self, *argc, **kwargs) -> Any:
        label = self.generate_label()
        self.weight_onload(label=label)
        out = self.inference(label, *argc, **kwargs)
        self.weight_offload(label=label)
        return out

    def generate_label(self) -> str:
        return str(int(time.time() * (10**4)))

    @abstractmethod
    def support_train(self) -> FlexibleSupportStagesEnum:
        """
        Only when the backward propagation calculation has been implemented is it allowed to return True.
        """
        return FlexibleSupportStagesEnum.NoneSupport

    @abstractmethod
    def support_inference(self) -> FlexibleSupportStagesEnum:
        """
        Only when the backward propagation calculation has been implemented is it allowed to return True.
        """
        return FlexibleSupportStagesEnum.NoneSupport

    @staticmethod
    def check_flexible(module: nn.Module, contiain_sub=True):
        if contiain_sub:
            for _, sub_module in module.named_modules():
                return bool(
                    hasattr(sub_module, "is_flexible") and sub_module.is_flexible()
                )
        else:
            return hasattr(module, "is_flexible") and module.is_flexible()

    @staticmethod
    def get_tensor_memory_require(tensor: torch.Tensor, contain_grad=True) -> int:
        size = tensor.untyped_storage().size()
        if contain_grad and tensor.grad is not None:
            size += FlexibleModuleExtentBase.get_tensor_memory_require(
                tensor.grad, False
            )
        return size

    @staticmethod
    def get_module_memory_require(
        module: torch.nn.Module, contain_grad=True, contain_sub=True
    ) -> int:
        size = 0
        for name, param in module.named_parameters(recurse=False):
            if name != "" and not contain_sub:
                continue
            size += FlexibleModuleExtentBase.get_tensor_memory_require(
                param, contain_grad=contain_grad
            )

        for name, buffer in module.named_buffers(recurse=False):
            if name != "" and not contain_sub:
                continue
            size += FlexibleModuleExtentBase.get_tensor_memory_require(
                buffer, contain_grad=contain_grad
            )

        if contain_sub:
            for name, sub_module in module.named_children():
                if name == "flexible_extent":
                    continue
                size += FlexibleModuleExtentBase.get_module_memory_require(
                    sub_module, contain_grad, contain_sub
                )

        return size
