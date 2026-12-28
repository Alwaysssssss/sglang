# SPDX-License-Identifier: Apache-2.0
from abc import ABC

import torch

from ...ops.frame_cache import FrameCache
from ...ops.type_transfer import load_extern_value
from ...video.video_data import VideoData
from .share_runtime import ShareRuntimeBase


class TaskRuntimeTMP:
    def __init__(self):
        self._tmp_video_ori = None  # type:VideoData    # concat with overlap and future loadding, without padding
        self._tmp_overlap_len = 0

        # tmp
        self._tmp_bbox = None
        self._tmp_crop_video = None  # type:VideoData # crop without padding, but overlap in which
        self._tmp_video_input = None  # type:VideoData # crop, padding
        self._tmp_video_gen = None  # type:VideoData # crop, padding, no paste
        self._tmp_video_input_modified = None  # type:VideoData # crop, padding
        self._tmp_crop_video_modified = None  # type: VideoData # crop without padding

        self._tmp_video_ori_modified = None  # type:VideoData   # concat with overlap
        self._tmp_next_expected_overlap_len = 0
        self._tmp_finish_ = True

    def clean_task_runtime(self):
        self._tmp_video_ori = None  # type:VideoData    # concat with overlap
        self._tmp_overlap_len = 0

        # tmp
        self._tmp_bbox = None
        self._tmp_crop_video = None  # type:VideoData # crop without padding
        self._tmp_video_input = None  # type:VideoData # crop, padding
        self._tmp_video_input_modified = None  # type:VideoData # crop, padding
        self._tmp_crop_video_modified = None  # type: VideoData # crop without padding

        self._tmp_video_ori_modified = None  # type:VideoData   # concat with overlap
        self._tmp_next_expected_overlap_len = 0
        self._tmp_finish_ = True

    def set_tmp_task_finish(self):
        self._tmp_finish_ = True

    def is_tmp_task_finish(self):
        return self._tmp_finish_


class TaskRuntime(ABC, TaskRuntimeTMP):
    def __init__(
        self,
        share_runtime: ShareRuntimeBase,
        scenes: list[tuple[int]] | str | None = None,
        task_index: int = -1,
    ):
        ABC.__init__(self)
        TaskRuntimeTMP.__init__(self)
        self.__task_index__ = task_index
        self.__share_runtime__ = share_runtime

        # cache input
        self.__cache_input_frames__ = FrameCache(start_index=0)

        # cache output
        self.__cache_output_frames__ = FrameCache(start_index=0)

        # cache overlap
        self.__cache_overlap_output_frames__ = None

        self.__scenes__ = self.__load_scenes__(scenes)
        self.__current_scene_index__ = 0

        self.__to_start_index__ = 0  # start index refer to complete video
        self.__to_deal_length__ = 0  # frame length to modify
        self.__to_load_length__ = 0  # frame length that need send info model, may long than __to_deal_length__

        self.__finish__ = False

        # frames count that get final result, but may not be written to output-queue, -1 means no init
        self.__history_finish_frames__ = -1

    def __load_scenes__(self, scenes: list[tuple[int]] | str) -> list[list[int]]:
        if scenes is None or (
            isinstance(scenes, str) and scenes.lower() in ["none", "all"]
        ):
            return [(0, self.__share_runtime__.ori_video_info.num_frame)]

        return load_extern_value(scenes).to(torch.uint32).tolist()

    def load_input_video_frame(self):
        offset = self.__to_start_index__ - self.__cache_input_frames__.start_index
        ori_video = self.__cache_input_frames__.narraw(
            dim=0, start=offset, length=self.__to_load_length__
        ).data

        assert ori_video.size(0) == self.__to_load_length__

        if (
            self.__cache_overlap_output_frames__ is not None
            and self.__cache_overlap_output_frames__.num_frame > 0
        ):
            ori_video = torch.cat(
                [self.__cache_overlap_output_frames__.data, ori_video], dim=0
            )
            self._tmp_overlap_len = self.__cache_overlap_output_frames__.num_frame
        else:
            self._tmp_overlap_len = 0

        self._tmp_video_ori = VideoData(
            tensor=ori_video,
            format=self.__cache_input_frames__.format,
            scale=self.__cache_input_frames__.scale,
        )

    def total_input_num_frame(self) -> int:
        return (
            self.__cache_input_frames__.start_index
            + self.__cache_input_frames__.num_frame
        )

    def total_output_num_frame(self) -> int:
        return (
            self.__cache_output_frames__.start_index
            + self.__cache_output_frames__.num_frame
        )

    def is_finish(self):
        return self.__finish__

    @property
    def share_runtime(self):
        return self.__share_runtime__

    @property
    def task_id(self) -> int:
        return (
            self.__share_runtime__.task_id if self.__share_runtime__ is not None else -1
        )

    @property
    def task_index(self) -> int:
        return self.__task_index__

    def total_progress(self, *args, **kwargs) -> float:
        return self.share_runtime.progress_recorder.total_progress(*args, **kwargs)

    def set_progress_pos(self, *args, **kwargs):
        return self.share_runtime.progress_recorder.set_pos(*args, **kwargs)

    def set_progress_pos_start(self, *args, **kwargs):
        return self.share_runtime.progress_recorder.set_pos_start(*args, **kwargs)

    def set_progress_pos_video_decode(self, *args, **kwargs):
        return self.share_runtime.progress_recorder.set_pos_video_decode(
            *args, **kwargs
        )

    def set_progress_pos_preprocess(self, *args, **kwargs):
        return self.share_runtime.progress_recorder.set_pos_preprocess(*args, **kwargs)

    def set_progress_pos_t5(self, *args, **kwargs):
        return self.share_runtime.progress_recorder.set_pos_t5(*args, **kwargs)

    def set_progress_pos_vae_encode(self, *args, **kwargs):
        return self.share_runtime.progress_recorder.set_pos_vae_encode(*args, **kwargs)

    def set_progress_pos_transformer_block(self, *args, **kwargs):
        return self.share_runtime.progress_recorder.set_pos_transformer_block(
            *args, **kwargs
        )

    def set_progress_pos_vae_decode(self, *args, **kwargs):
        return self.share_runtime.progress_recorder.set_pos_vae_decode(*args, **kwargs)

    def set_progress_pos_postprocess(self, *args, **kwargs):
        return self.share_runtime.progress_recorder.set_pos_postprocess(*args, **kwargs)

    def set_progress_pos_video_encode(self, *args, **kwargs):
        return self.share_runtime.progress_recorder.set_pos_video_encode(
            *args, **kwargs
        )

    def set_progress_pos_end(self, *args, **kwargs):
        return self.share_runtime.progress_recorder.set_pos_end(*args, **kwargs)

    def print_progress(self, *args, **kwargs):
        return self.share_runtime.progress_recorder.print_progress(*args, **kwargs)

    def set_progress_batch_count(self, batch_count: int):
        return self.share_runtime.progress_recorder.set_batch_count(
            batch_count=batch_count
        )

    def progress_batch_count(self) -> int:
        return self.share_runtime.progress_recorder.batch_count()

    def add_progress_batch_step(self, step: int = 1):
        return self.share_runtime.progress_recorder.add_batch_step(step=step)

    def set_progress_num_inference(self, num_inference: int):
        return self.share_runtime.progress_recorder.set_num_inference(
            num_inference=num_inference
        )

    def batch_progress_float(self):
        return self.share_runtime.progress_recorder.batch_progress_float()

    def current_scene(self) -> tuple | None:
        if (
            self.__current_scene_index__ < len(self.__scenes__)
            and self.__current_scene_index__ >= 0
        ):
            return self.__scenes__[self.__current_scene_index__]
        else:
            return None

    def next_scene(self):
        self.__current_scene_index__ += 1

    def left_scenes_count(self) -> int:
        return max(0, len(self.__scenes__) - self.__current_scene_index__)
