# SPDX-License-Identifier: Apache-2.0
import ast
from collections.abc import Callable
from typing import Any

import numpy as np
import torch

from ..base.context.task import TaskBase
from ..scheduler.scheduler import EraseScheduler
from ..video.video_stream_writer_ffmpeg import VideoStreamWriterFfmpeg
from .erase_sub_task import EraseSubTask
from .progress_recorder import EraseProgressRecorder
from .share_runtime import EraseShareRuntime


class EraseTask(TaskBase):
    def __init__(
        self,
        video_file_path: str,
        scenes: list[tuple[tuple[int]] | str],
        mask_video_path: str,
        bboxses: list[str | np.ndarray | torch.Tensor | tuple] | None = None,
        storge_file_path=None,
        storge_file_writer: VideoStreamWriterFfmpeg = None,
        prompts: list[str | tuple[str]] | str = "good",
        negative_prompts: (
            list[str | tuple[str]] | str
        ) = "Colorful color tone, overexposure, static, blurry details, subtitles, style, artwork, picture, static, overall graying, worst quality, low-quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly painted hands, poorly painted faces, deformed, disfigured, deformed limbs, finger fusion, still image, cluttered background, three legs, many people in the background, walking backwards, no noise",
        task_scheduler: EraseScheduler = None,
        allow_load_future_frame: bool = True,
        progress_recorder: EraseProgressRecorder = None,
    ):
        super().__init__(
            task_scheduler=task_scheduler,
            share_runtime=EraseShareRuntime(
                video_file_path=video_file_path,
                mask_file_path=mask_video_path,
                storge_file_path=storge_file_path,
                storge_file_writer=storge_file_writer,
                progress_recorder=progress_recorder,
                allow_load_future_frame=allow_load_future_frame,
            ),
        )

        bboxses = self.__transfer_bbox_csv__(bboxs=bboxses)
        bboxses = self.__ensure_count__(bboxses)
        scenes = self.__ensure_count__(scenes, count=len(bboxses))
        scenes = [
            v if v is not None else ((0, self.share_runtime.ori_video_info.num_frame),)
            for v in scenes
        ]

        prompts = self.__ensure_count__(prompts, count=len(bboxses))
        negative_prompts = self.__ensure_count__(negative_prompts, count=len(bboxses))

        self.__sub_tasks__, self.__head_task__, self.__tail_task__ = (
            self.__init_erase_sub_tasks__(
                scenes=scenes,
                bboxses=bboxses,
                prompts=prompts,
                negative_prompts=negative_prompts,
            )
        )

    def __transfer_bbox_csv__(self, bboxs) -> list[torch.Tensor]:
        if isinstance(bboxs, str) and bboxs.endswith(".csv"):
            import pandas as pd

            csv_data = pd.read_csv(bboxs)
            try:
                frames_bboxs = []
                for id in range(self.share_runtime.ori_video_info.num_frame):
                    _bboxs_ = ast.literal_eval(csv_data.loc[id, "bboxes"])
                    if len(frames_bboxs) > 0:
                        assert len(_bboxs_) == len(frames_bboxs[0])
                    frames_bboxs.append(_bboxs_)
            except (
                ValueError,
                TypeError,
                SyntaxError,
                KeyError,
                IndexError,
                AssertionError,
            ) as ex:
                raise ValueError(
                    f'read {bboxs}[index,"bboxes"] meet error, make sure you have index from 0~{self.share_runtime.ori_video_info.num_frame - 1}, info:{ex!s}'
                )
            bboxs = torch.tensor(frames_bboxs, dtype=torch.int32, requires_grad=False)
            bboxs = bboxs.movedim(0, 1)  # (C,F,4)
            assert bboxs.size(-1) == 4, "bbox need dim==4"
            return list(bboxs.unbind(dim=0))
        else:
            return bboxs

    @property
    def sub_tasks(self) -> list[EraseSubTask]:
        return self.__sub_tasks__

    @property
    def tail_task(self) -> EraseSubTask:
        return self.__tail_task__

    @property
    def head_task(self) -> EraseSubTask:
        return self.__head_task__

    def __len__(self):
        return len(self.sub_tasks)

    def __init_erase_sub_tasks__(
        self,
        scenes: tuple[list[tuple[int]] | str],
        bboxses: tuple[str | np.ndarray | torch.Tensor | list | tuple] | None,
        prompts: tuple[str],
        negative_prompts: tuple[str],
    ) -> tuple[list[EraseSubTask], EraseSubTask, EraseSubTask]:
        """
        elements form a bidirectional linked list structure
        """
        sub_tasks = []

        pre_task = None
        for (
            idx,
            scene,
            bboxs,
            prompt,
            negative_prompt,
        ) in zip(
            range(len(scenes)),
            scenes,
            bboxses,
            prompts,
            negative_prompts,
        ):
            task = EraseSubTask(
                share_runtime=self.share_runtime,
                scenes=scene,
                task_index=idx,
                bboxs=bboxs,
                prompt=prompt,
                negative_prompt=negative_prompt,
                pre_task=pre_task,
                next_task=None,
            )
            if pre_task is not None:
                pre_task.__next_task__ = task
            sub_tasks.append(task)
            pre_task = task

        if len(sub_tasks) > 0:
            head_task, tail_task = sub_tasks[0], sub_tasks[-1]

            # register release mask video hook
            def release_mask_video_hook(start_index: int, length: int):
                self.share_runtime.pop_mask_frames(length=length)

            tail_task.register_pop_modify_hook(
                "pop_mask_frame", release_mask_video_hook
            )
            tail_task.register_pop_raw_input_hook(
                "pop_mask_frame", release_mask_video_hook
            )

            return sub_tasks, head_task, tail_task
        else:
            return sub_tasks, None, None

    def erase_tasks_embedding_txt(
        self, encode_function: Callable[[str], Any], *args, **kwargs
    ):
        for sub_task in self.sub_tasks:
            if isinstance(sub_task, EraseSubTask):
                sub_task.do_txt_embedding(encode_function, *args, **kwargs)

    @property
    def share_runtime(self) -> EraseShareRuntime:
        return super().share_runtime
