# SPDX-License-Identifier: Apache-2.0
from collections.abc import Callable
from typing import Any

import numpy as np
import torch

from ..ops.bbox import get_max_bbox
from ..ops.tensor_generate import zero_frames
from ..ops.type_transfer import load_extern_value
from ..video.video_data import VideoData
from .share_runtime import EraseShareRuntime
from .sub_task import SubTask


class SubTaskRuntimeTMP:
    def __init__(self):
        self._tmp_mask_ori = None  # type:VideoData # (N,1,H,W)
        self._tmp_bboxs = None
        self._tmp_prompt_embedding = None
        self._tmp_negative_prompt_embedding = None

        # runtime init
        self._tmp_mask_video_crop = None
        self._tmp_mask_video_input = None

    def clean_audio_subtask_runtime(self):
        self._tmp_mask_ori = None
        self._tmp_mask_video_crop = None
        self._tmp_mask_video_input = None
        self._tmp_bboxs = None
        self._tmp_prompt_embedding = None
        self._tmp_negative_prompt_embedding = None


class EraseSubTask(SubTask, SubTaskRuntimeTMP):
    def __init__(
        self,
        share_runtime: EraseShareRuntime,
        scenes: list[tuple[int]] | str,
        task_index: int,
        bboxs: str | np.ndarray | torch.Tensor | list | tuple = None,
        prompt: str | tuple[str] = "good quality",
        negative_prompt: (
            str | tuple[str]
        ) = "Colorful color tone, overexposure, static, blurry details, subtitles, style, artwork, picture, static, overall graying, worst quality, low-quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly painted hands, poorly painted faces, deformed, disfigured, deformed limbs, finger fusion, still image, cluttered background, three legs, many people in the background, walking backwards, no noise",
        pre_task: SubTask = None,
        next_task: SubTask = None,
    ):
        SubTask.__init__(
            self,
            share_runtime=share_runtime,
            scenes=scenes,
            task_index=task_index,
            pre_task=pre_task,
            next_task=next_task,
        )
        SubTaskRuntimeTMP.__init__(self)
        self.share_runtime: EraseShareRuntime

        self.__prompts__ = prompt if isinstance(prompt, (tuple, list)) else [prompt]
        self.__negative_prompts__ = (
            negative_prompt
            if isinstance(negative_prompt, (tuple, list))
            else [negative_prompt]
        )

        # text
        self.__prompt_embeddings__ = []
        self.__negative_prompt_embeddings__ = []

        # bbox
        self.bboxs = self.__load_frame_bbox__(bboxs=bboxs)

    @property
    def prompt(self) -> str:
        if self.__prompts__ is None or len(self.__prompts__) < 1:
            return None

        if self.__scene_index__ < len(self.__prompts__):
            return self.__prompts__[self.__scene_index__]
        else:
            return self.__prompts__[-1]

    @property
    def negative_prompt(self) -> str:
        if self.__negative_prompts__ is None or len(self.__negative_prompts__) < 1:
            return None

        if self.__scene_index__ < len(self.__negative_prompts__):
            return self.__negative_prompts__[self.__scene_index__]
        else:
            return self.__negative_prompts__[-1]

    @property
    def prompt_embedding(self):
        if len(self.__prompt_embeddings__) < 1:
            return None

        if self.__scene_index__ < len(self.__prompt_embeddings__):
            return self.__prompt_embeddings__[self.__scene_index__]
        else:
            return self.__prompt_embeddings__[-1]

    @property
    def negative_prompt_embedding(self):
        if len(self.__negative_prompt_embeddings__) < 1:
            return None

        if self.__scene_index__ < len(self.__negative_prompt_embeddings__):
            return self.__negative_prompt_embeddings__[self.__scene_index__]
        else:
            return self.__negative_prompt_embeddings__[-1]

    def clean_runtime(self):
        self.clean_audio_subtask_runtime()
        SubTask.clean_runtime(self)

    def stage_end(self):
        SubTask.stage_end(self)
        self.clean_runtime()

    def __load_frame_bbox__(
        self, bboxs: str | np.ndarray | torch.Tensor | list | tuple
    ) -> torch.Tensor | None:
        if bboxs is None:
            return None
        else:
            return load_extern_value(bboxs)

    def do_txt_embedding(self, encode_function: Callable[[str], Any], *args, **kwargs):
        for prompt in self.__prompts__:
            if prompt is not None:
                self.__prompt_embeddings__.append(
                    encode_function(prompt, *args, device=torch.device("cpu"), **kwargs)
                )
            else:
                self.__prompt_embeddings__.append(None)

        for neg_prompt in self.__negative_prompts__:
            if neg_prompt is not None:
                self.__negative_prompt_embeddings__.append(
                    encode_function(
                        neg_prompt, *args, device=torch.device("cpu"), **kwargs
                    )
                )
            else:
                self.__negative_prompt_embeddings__.append(None)

    def __calc_bbox__(self) -> tuple[int]:
        if self._tmp_bboxs is not None:
            bbox = get_max_bbox(bboxes=self._tmp_bboxs)
        else:
            bbox = [
                0,
                0,
                self.share_runtime.ori_video_info.width,
                self.share_runtime.ori_video_info.height,
            ]
        return bbox

    def load_subtask_runtime(self):
        # prompt
        print(
            f'load sub_task, @prompt="{self.prompt}", @neg-prompt="{self.negative_prompt}"'
        )
        self._tmp_prompt_embedding = self.prompt_embedding
        self._tmp_negative_prompt_embedding = self.negative_prompt_embedding

        future_len = self.__to_load_length__ - self.__to_deal_length__

        # norm mask
        mask_video = self.share_runtime.__cache_mask_video_frames__.narraw(
            dim=0,
            start=self.__to_start_index__
            - self.share_runtime.__cache_mask_video_frames__.__start_index__,
            length=self.__to_deal_length__,
        )

        self._tmp_mask_ori = VideoData(
            tensor=torch.cat(
                [
                    zero_frames(self._tmp_overlap_len, ref_video=mask_video).data,
                    mask_video.data,
                    zero_frames(future_len, ref_video=mask_video).data,
                ],
                dim=0,
            ),
            format=mask_video.format,
            scale=mask_video.scale,
        )

        # bbox
        if self.bboxs is not None:
            self._tmp_bboxs = self.bboxs[
                self.__to_start_index__
                - self._tmp_overlap_len : self.__to_start_index__
                + self.__to_load_length__
            ]

            # set overlap bbox to 0
            self._tmp_bboxs[: self._tmp_overlap_len, ...] = 0

            # set future bbox to 0
            self._tmp_bboxs[self._tmp_overlap_len + self.__to_deal_length__ :] = 0
        else:
            self._tmp_bboxs = None

        self._tmp_bbox = self.__calc_bbox__()  # get None while bboxs show [0,0,0,0]

        self._tmp_mask_video_crop = None
        self._tmp_mask_video_input = None
