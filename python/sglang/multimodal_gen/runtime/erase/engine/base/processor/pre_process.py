# SPDX-License-Identifier: Apache-2.0
from .processor import Processor
from .share_runtime import ProcessorShareRuntimeBase


class PreProcessorBase(Processor):
    def __init__(
        self,
        share_runtime: ProcessorShareRuntimeBase,
    ):
        super().__init__(share_runtime=share_runtime)

    def infer_num(self, current_num: int, use_dynamic=False):
        import math

        if not use_dynamic:
            return self.expect_infer_len
        else:
            return min(
                self.expect_infer_len,
                self.time_shift
                + math.ceil((current_num - self.time_shift) / self.time_sample)
                * self.time_sample,
            )
