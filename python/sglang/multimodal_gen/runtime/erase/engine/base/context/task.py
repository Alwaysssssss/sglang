# SPDX-License-Identifier: Apache-2.0
from abc import ABC, abstractmethod
from datetime import datetime

from ...video.video_stream_writer_ffmpeg import VideoStreamWriterFfmpeg
from ..scheduler.scheduler import SchedulerBase
from .progress_recorder import ProgressRecorderBase
from .share_runtime import ShareRuntimeBase
from .sub_task import SubTaskBase


class TaskBase(ABC):
    def __init__(
        self,
        video_file_path: str | None = None,
        storge_file_path=None,
        storge_file_writer: VideoStreamWriterFfmpeg = None,
        task_scheduler: SchedulerBase = None,
        progress_recorder: ProgressRecorderBase = None,
        allow_load_future_frame: bool = True,
        share_runtime: ShareRuntimeBase = None,
    ):
        self.scheduler = SchedulerBase() if task_scheduler is None else task_scheduler
        self.__share_runtime__ = (
            share_runtime
            if share_runtime is not None
            else ShareRuntimeBase(
                video_file_path=video_file_path,
                storge_file_path=storge_file_path,
                storge_file_writer=storge_file_writer,
                progress_recorder=progress_recorder,
                allow_load_future_frame=allow_load_future_frame,
            )
        )

        self.__current_task__ = None
        self.__finish__ = False
        self.__interrupt__ = False

        self.__gen_time__ = datetime.now()

    @property
    def share_runtime(self):
        return self.__share_runtime__

    def estimate_batchs_count(self, infer_len: int, overlap: int = 0) -> int:
        count = 0
        for task in self.sub_tasks:
            count += task.estimate_batchs_count(infer_len=infer_len, overlap=overlap)
        return count

    @property
    @abstractmethod
    def sub_tasks(self) -> list[SubTaskBase]:
        return []

    @property
    @abstractmethod
    def tail_task(self) -> SubTaskBase:
        return None

    @property
    @abstractmethod
    def head_task(self) -> SubTaskBase:
        return None

    @abstractmethod
    def __len__(self):
        return 0

    def __ensure_count__(self, value, count: int | None = None):
        if not isinstance(value, list):
            value = [value]

        if count is None:
            return value

        if len(value) == 0:
            value = [None] * count
        elif len(value) == 1:
            value = value * count

        assert len(value) == count, f"len(value)={len(value)},,{value}, !={count}"
        return value

    def task_desc(self) -> str:
        return f"{self.__gen_time__.strftime('%Y-%m-%d-%H:%M:%S')}_{id(self)}"

    def init_subtask_pos(self, infer_len: int, overlap: int = 0):
        """
        init sub-task first post and progress recorder

        :param infer_len: max infer len
        :type infer_len: int
        :param overlap: overlap frame during two batch
        :type overlap: int
        """
        for task in self.sub_tasks:
            task.next_pos(infer_len=infer_len)

        self.progress_recorder().set_batch_count(
            self.estimate_batchs_count(infer_len=infer_len, overlap=overlap)
        )

    def progress_recorder(self) -> ProgressRecorderBase:
        return self.share_runtime.progress_recorder

    def next_task(self) -> SubTaskBase | None:
        self.flush_subtasks_frames_cache()
        self.__current_task__ = self.scheduler.next_task(self.tail_task)

    def is_finish(self) -> bool:
        """
        unsafe for multi-thread, use check_finish_flag in multi-thread check

        :return: finish or not
        :rtype: bool
        """
        if self.__finish__:
            return True

        self.flush_subtasks_frames_cache()
        if self.tail_task is None or self.tail_task.is_finish():
            self.done()

        return self.__finish__

    def is_interrupt(self) -> bool:
        return self.__interrupt__

    def check_finish_flag(self) -> bool:
        return self.__finish__

    def current_task(self) -> SubTaskBase | None:
        return self.__current_task__

    def flush_subtasks_frames_cache(self):
        if self.head_task is not None:
            self.head_task.flush_frames_cache(contain_next=True)

    def done(self):
        self.progress_recorder().done()
        self.flush_subtasks_frames_cache()
        self.share_runtime.wait_finish()
        self.__finish__ = True

    def interrupt(self):
        self.done()
        self.__interrupt__ = True

    def total_progress(self) -> float:
        return self.progress_recorder().total_progress()

    def batch_progress_float(self):
        return self.share_runtime.progress_recorder.batch_progress_float()

    def batch_progress_all(self):
        return self.share_runtime.progress_recorder.batch_count()
