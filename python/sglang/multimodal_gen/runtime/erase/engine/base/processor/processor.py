# SPDX-License-Identifier: Apache-2.0
from abc import ABC, abstractmethod

import torch

from ..context.task import TaskBase
from .share_runtime import ProcessorShareRuntimeBase


class Processor(ABC):
    def __init__(
        self,
        share_runtime: ProcessorShareRuntimeBase,
    ):
        super().__init__()
        self.__share_runtime__ = share_runtime

        assert self.__share_runtime__ is not None, "runtime should not be None"

    def __param_device__(
        self, value: list | tuple | torch.Tensor
    ) -> list | tuple | torch.Tensor:
        if isinstance(value, torch.Tensor):
            return value.to(self.__device__)
        elif isinstance(value, list):
            return [self.__param_device__(v) for v in value]
        elif isinstance(value, tuple):
            return tuple([self.__param_device__(v) for v in value])
        else:
            return value

    @property
    def align_width(self):
        return self.__share_runtime__.align_width

    @property
    def align_height(self):
        return self.__share_runtime__.align_height

    @property
    def time_shift(self):
        return self.__share_runtime__.time_shift

    @property
    def time_sample(self):
        return self.__share_runtime__.time_sample

    @property
    def expect_infer_len(self):
        return self.__share_runtime__.expect_infer_len

    @property
    def min_infer_len(self):
        return self.__share_runtime__.min_infer_len

    @property
    def batch_overlap(self):
        return self.__share_runtime__.batch_overlap

    @property
    def __cmd_args__(self):
        return self.__share_runtime__.cmd_args

    @property
    def __device__(self):
        return self.__share_runtime__.device

    @property
    def __dtype__(self):
        return self.__share_runtime__.dtype

    @property
    def __model_assember__(self):
        return self.__share_runtime__.model_assembler

    @property
    def __pipeline__(self):
        return self.__share_runtime__.pipeline

    @property
    def __model_manager__(self):
        return self.__share_runtime__.model_manager

    @property
    def __time_evaluate__(self):
        return self.__share_runtime__.time_evaluate

    def task_desc(self, task: TaskBase) -> str:
        current_task = task.current_task()
        return f"task_{current_task.task_index}_{current_task.__to_start_index__}_to_{current_task.__to_start_index__ + current_task.__to_deal_length__}"

    def task_fold(self, task: TaskBase) -> str:
        import os

        current_task = task.current_task()
        return os.path.join(
            f"{task.task_desc()}",
            f"task_{current_task.task_index}",
            f"{current_task.__to_start_index__}_to_{current_task.__to_start_index__ + current_task.__to_deal_length__}",
        )

    @abstractmethod
    def __call__(self, task: TaskBase, *args, **kwds) -> TaskBase:
        pass
