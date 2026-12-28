# SPDX-License-Identifier: Apache-2.0
from ..base.context.progress_recorder import ProgressRecorderBase
from ..manager.time_evaluate import EraseTimeEvaluateBase


class EraseProgressRecorder(ProgressRecorderBase):
    def __init__(self, time_evaluator: EraseTimeEvaluateBase = None):
        super().__init__(time_evaluator=time_evaluator)
