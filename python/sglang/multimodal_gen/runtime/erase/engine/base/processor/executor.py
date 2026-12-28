# SPDX-License-Identifier: Apache-2.0
from abc import abstractmethod

from ..context.task import TaskBase
from .inference import InferenceProcessorBase
from .post_process import PostProcessorBase
from .pre_process import PreProcessorBase
from .processor import Processor
from .share_runtime import ProcessorShareRuntimeBase


class ExecutorProcessorBase(Processor):
    def __init__(
        self,
        pre_processor: PreProcessorBase,
        inference_processor: InferenceProcessorBase,
        post_processor: PostProcessorBase,
        share_runtime: ProcessorShareRuntimeBase,
    ):
        super().__init__(share_runtime=share_runtime)
        self.pre_processor = pre_processor
        self.inference_processor = inference_processor
        self.post_processor = post_processor

    @abstractmethod
    def step(self, task: TaskBase, **kwargs) -> TaskBase: ...

    @abstractmethod
    def __call__(self, task: TaskBase, **kwargs) -> TaskBase: ...
