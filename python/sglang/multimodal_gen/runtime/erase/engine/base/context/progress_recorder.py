# SPDX-License-Identifier: Apache-2.0
from ..models import TimeEvaluateBase


class ProgressRecorderBase:
    def __init__(self, time_evaluator: TimeEvaluateBase = None):
        self.__batch_pos__ = "start"
        self.__finish_batch_count__ = 0
        self.__batch_count__ = 0

        self.time_evaluator = (
            TimeEvaluateBase() if time_evaluator is None else time_evaluator
        )

    def all_finish(self):
        return self.__finish_batch_count__ >= self.__batch_count__

    def batch_finish(self) -> bool:
        return self.__batch_pos__ == "end"

    def finish_batch_count(self) -> int:
        return self.__finish_batch_count__

    def set_finish_batch_count(self, value: int):
        assert value >= 0
        self.__finish_batch_count__ = min(value, self.batch_count())

    def set_batch_count(self, batch_count: int):
        assert batch_count >= 0
        self.__batch_count__ = batch_count

    def batch_count(self) -> int:
        return self.__batch_count__

    def add_batch_step(self, step: int = 1):
        self.set_finish_batch_count(self.finish_batch_count() + step)
        self.set_pos_start()

    def set_num_inference(self, num_inference: int):
        self.time_evaluator.set_num_inference(num_inference)

    def done(self):
        self.set_finish_batch_count(self.batch_count())
        self.set_pos_end()

    def batch_progress(self) -> float:
        total_sum = self.time_evaluator.sum("end")
        if total_sum <= 1e-5:
            # empty task
            return 1.0 if self.__batch_pos__ == "end" else 0.0

        current_sum = self.time_evaluator.sum(self.__batch_pos__)
        return current_sum * 1.0 / total_sum

    def total_progress(self) -> float:
        if self.all_finish():
            return 1.0

        return min(
            1.0,
            (self.batch_progress_float()) / self.batch_count(),
        )

    def batch_progress_float(self) -> float:
        return self.finish_batch_count() + self.batch_progress()

    def set_pos(self, pos: str | tuple):
        self.__batch_pos__ = pos

    def set_pos_start(self):
        self.__batch_pos__ = "start"

    def set_pos_video_decode(self):
        self.__batch_pos__ = "video_decode"

    def set_pos_preprocess(self):
        self.__batch_pos__ = "preprocess"

    def set_pos_t5(self):
        self.__batch_pos__ = "t5"

    def set_pos_vae_encode(self):
        self.__batch_pos__ = "vae_encode"

    def set_pos_transformer_block(self, step_index=-1):
        self.__batch_pos__ = ("transformer_blocks", step_index)

    def set_pos_vae_decode(self):
        self.__batch_pos__ = "vae_decode"

    def set_pos_postprocess(self):
        self.__batch_pos__ = "postprocess"

    def set_pos_video_encode(self):
        self.__batch_pos__ = "video_encode"

    def set_pos_end(self):
        self.__batch_pos__ = "end"

    def print_progress(self):
        print(
            f"progress {self.finish_batch_count()}/{self.batch_count()}, total_progress={self.total_progress() * 100:.1f}%"
        )
