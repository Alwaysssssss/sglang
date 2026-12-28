# SPDX-License-Identifier: Apache-2.0
import math
from abc import abstractmethod
from collections.abc import Callable

from ...common import GlobalValues
from ...video.video_data import VideoData
from .share_runtime import ShareRuntimeBase
from .task_runtime import TaskRuntime


class SubTaskBase(TaskRuntime):
    def __init__(
        self,
        share_runtime: ShareRuntimeBase,
        scenes: list[tuple[int]] | str | None = None,
        task_index: int = -1,
        pre_task: "SubTaskBase" = None,
        next_task: "SubTaskBase" = None,
    ):
        super().__init__(
            share_runtime=share_runtime, scenes=scenes, task_index=task_index
        )
        self.__pop_frames_count__ = 0

        self.__pre_task__ = pre_task
        self.__next_task__ = next_task
        self.__scene_index__ = 0

        self.__pop_raw_input_hooks__ = {}
        self.__pop_modify_hooks__ = {}
        self.__pop_scene_hooks__ = {}

    def register_pop_raw_input_hook(
        self, key: str, hook_func: Callable[[int, int], None]
    ):
        """
        call hooks during pop raw_input frames into modified queue, may not into input-queue of next task

        :param key: unique function key
        :type key: str
        :param hook_func: param is (start_index, length), start_index is refer to total video, length is new pop frame
        :type hook_func: Callable[[int, int], None]
        """
        self.__pop_raw_input_hooks__[key] = hook_func

    def remove_pop_raw_input_hook(self, key: str) -> Callable[[int, int], None]:
        return self.__pop_raw_input_hooks__.pop(key, None)

    def register_pop_scene_hook(
        self, key: str, hook_func: Callable[[int, int, tuple], None]
    ):
        """
        call hooks during pop raw_input frames into modified queue, may not into input-queue of next task

        :param key: unique function key
        :type key: str
        :param hook_func: param is (new_scene_index, scene_count, new_scene_tuple), new_scene_tuple is (start, length)
        :type hook_func: Callable[[int, int], None]
        """
        self.__pop_scene_hooks__[key] = hook_func

    def remove_pop_scene_hook(self, key: str) -> Callable[[int, int, tuple], None]:
        return self.__pop_scene_hooks__.pop(key, None)

    def register_pop_modify_hook(self, key: str, hook_func: Callable[[int, int], None]):
        """
        call hooks during pop modified_input frames into modified queue, may not into input-queue of next task

        :param key: unique function key
        :type key: str
        :param hook_func: param is (start_index, length), start_index is refer to total video, length is new pop frame
        :type hook_func: Callable[[int, int], None]
        """
        self.__pop_modify_hooks__[key] = hook_func

    def remove_pop_modify_hook(self, key: str) -> Callable[[int, int], None]:
        return self.__pop_modify_hooks__.pop(key, None)

    def estimate_batchs_count(self, infer_len: int, overlap: int = 0) -> int:
        assert infer_len > overlap, "value error"
        count = 0
        for scene in self.__scenes__:
            if scene[1] <= 0:
                continue
            elif scene[1] <= infer_len:
                count += 1
            else:
                count += math.ceil((scene[1] - overlap) / (infer_len - overlap))
        return int(count)

    def is_head_task(self):
        return self.__pre_task__ is None

    def is_tail_task(self):
        return self.__next_task__ is None

    def __apply_modify__(self):
        if not self.pos_is_initinized():
            return
        self.flush_frames_cache(contain_next=False)

        if self._tmp_video_ori_modified is not None and self.is_tmp_task_finish():
            assert (
                self._tmp_video_ori_modified.num_frame > self._tmp_overlap_len
                and self._tmp_overlap_len >= 0
            ), "bad genetate condition, internal error"

            # remove future frames
            self._tmp_video_ori_modified = self._tmp_video_ori_modified.narraw(
                dim=0, start=0, length=self.__to_deal_length__ + self._tmp_overlap_len
            )  # remove overlap and future padding

            # set __cache_overlap_output_frames__
            if self._tmp_next_expected_overlap_len <= 0 or (
                self._tmp_next_expected_overlap_len
                >= self._tmp_video_ori_modified.num_frame
            ):
                self.__cache_overlap_output_frames__ = None
            else:
                self.__cache_overlap_output_frames__ = VideoData(
                    tensor=self._tmp_video_ori_modified.data[
                        -self._tmp_next_expected_overlap_len :, ...
                    ],
                    format=self._tmp_video_ori_modified.format,
                    scale=self._tmp_video_ori_modified.scale,
                )

                # remove next overlap
                self._tmp_video_ori_modified = self._tmp_video_ori_modified.narraw(
                    dim=0,
                    start=0,
                    length=self._tmp_video_ori_modified.num_frame
                    - self._tmp_next_expected_overlap_len,
                )  # remove overlap and future padding

            self.append_modified_frames(self._tmp_video_ori_modified, is_modified=True)
            self.clean_task_runtime()

    def stage_end(self):
        self.__apply_modify__()
        self.__to_start_index__ += self.__to_deal_length__
        self.__to_deal_length__ = 0
        self.__to_load_length__ = 0

        scene = self.current_scene()
        if scene is None or (self.__to_start_index__ >= sum(scene)):
            # is last batch
            self.append_modified_frames(
                self.__cache_overlap_output_frames__, is_modified=True
            )
            self.__cache_overlap_output_frames__ = None
            self.__history_finish_frames__ = self.__to_start_index__
            return

    def need_new_frame(self, infer_len: int) -> int:
        if self.__cache_overlap_output_frames__ is None:
            return infer_len
        else:
            return infer_len - self.__cache_overlap_output_frames__.num_frame

    def set_stage(self, start_index: int, length: int, infer_len: int):
        self.__to_start_index__ = start_index
        self.__to_deal_length__ = length

        if self.__cache_overlap_output_frames__ is None:
            self.__history_finish_frames__ = self.__to_start_index__
        else:
            self.__history_finish_frames__ = (
                self.__to_start_index__ - self.__cache_overlap_output_frames__.num_frame
            )

        if self.share_runtime.__allow_load_future_frame__:
            self.__to_load_length__ = min(
                self.share_runtime.ori_video_info.num_frame - start_index,
                self.need_new_frame(infer_len=infer_len),
            )
        else:
            self.__to_load_length__ = self.__to_deal_length__

    def append_input_frames(self, video_data: VideoData) -> bool:
        if video_data is None or video_data.num_frame < 1:
            return False

        self.__cache_input_frames__.append(video_data)
        return True

    def pop_input_frames(self):
        """
        pop input frames that is not useful. Set the necessary frames as already modified
        """
        unused_frame_nums = min(
            self.__history_finish_frames__ - self.__cache_input_frames__.start_index,
            self.__cache_input_frames__.num_frame,
        )

        if unused_frame_nums < 1:
            return

        unused_frame = self.__cache_input_frames__.pop(
            length=unused_frame_nums, check_num=True
        )

        # add necessary frames into modified erea
        current_finish = self.total_output_num_frame()
        if current_finish < self.__cache_input_frames__.start_index:
            self.append_modified_frames(
                unused_frame[
                    -(self.__cache_input_frames__.start_index - current_finish) :,
                    ...,
                ],
                is_modified=False,
            )

            # current_finish to __cache_frames_start__

    def append_modified_frames(self, video_data: VideoData, is_modified: bool) -> bool:
        if video_data is None or video_data.num_frame < 1:
            return False

        self.__cache_output_frames__.append(video_data)

        # call hooks
        if is_modified:
            hooks = self.__pop_modify_hooks__
        else:
            hooks = self.__pop_raw_input_hooks__

        for hook in hooks.values():
            hook(self.__pop_frames_count__, video_data.num_frame)

        self.__pop_frames_count__ += video_data.num_frame
        return True

    def pop_modified_frames(self):
        """
        push modified frames into next-node queue, if tail will encode-write to files
        """
        if self.__cache_output_frames__.num_frame < 1:
            return

        pop_frames = self.__cache_output_frames__.pop_all()

        if (
            self.__cache_output_frames__.start_index
            >= self.share_runtime.ori_video_info.num_frame
        ):
            assert (
                self.__cache_output_frames__.start_index
                == self.share_runtime.ori_video_info.num_frame
            ), (
                "it seems extern frames are add into result, expect num_frame=={self.share_runtime.ori_video_info.num_frame}, get=={self.__cache_output_frames__.start_index}"
            )
            self.__finish__ = True

        if self.__next_task__ is None:
            self.share_runtime.write_video_data(pop_frames)
        else:
            self.__next_task__.append_input_frames(pop_frames)

    def flush_frames_cache(self, contain_next=True):
        assert self.pos_is_initinized()
        self.pop_input_frames()
        self.pop_modified_frames()

        if self.__next_task__ is not None and contain_next:
            self.__next_task__.flush_frames_cache(contain_next=contain_next)

    def check_input_need_frames(self) -> int:
        """
        check if cache is enough to start infer

        :return: =0 means ready for enough, >0 means lack how many frames
        :rtype: int
        """
        return (
            self.__to_start_index__
            + self.__to_load_length__
            - self.total_input_num_frame()
        )

    def check_input_ready(self) -> bool:
        return self.check_input_need_frames() <= 0

    def next_load_indexs(self) -> tuple[list[int], int]:
        need_frame = self.check_input_need_frames()
        if need_frame <= 0:
            return [], 0
        else:
            if GlobalValues.MIN_PROCESS_BLOCK > 0:
                need_frame = max(need_frame, GlobalValues.MIN_PROCESS_BLOCK)
            return (
                list(
                    range(
                        self.total_input_num_frame(),
                        min(
                            self.share_runtime.ori_video_info.num_frame,
                            self.total_input_num_frame() + need_frame,
                        ),
                    )
                )[: GlobalValues.MAX_PROCESS_BLOCK],
                need_frame,
            )

    def pos_is_initinized(self) -> bool:
        return self.__history_finish_frames__ >= 0

    def next_pos(self, infer_len: int) -> bool:
        """
        set pos to next task

        :param infer_len: inference length per batch,contain overlap
        :type infer_len: int
        :return: True means not to end
        :rtype: bool
        """
        assert self.is_tmp_task_finish(), (
            "can not skip sub-task process, and call for next_pos(...)"
        )
        self.stage_end()

        next_start_index = self.__to_start_index__

        valid = False
        while True:
            scene = self.current_scene()
            if scene is None:
                self.__to_start_index__ = (
                    self.__share_runtime__.ori_video_info.num_frame
                )
                self.__to_deal_length__ = 0
                self.__to_load_length__ = 0
                self.__cache_overlap_output_frames__ = None
                self.__history_finish_frames__ = self.__to_start_index__
                self.clean_task_runtime()
                # sub-task deal to end
                break
            start, length = scene

            if next_start_index >= (start + length):
                # scene deal to end
                self.next_scene()
                for hook in self.__pop_scene_hooks__.values():
                    hook(
                        self.__scene_index__, len(self.__scenes__), self.current_scene()
                    )
                continue

            if next_start_index <= start:
                # set scene start
                self.append_modified_frames(
                    self.__cache_overlap_output_frames__, is_modified=True
                )
                next_start_index = start
                self.__cache_overlap_output_frames__ = None
                # auto set before fininsh

            # valid
            deal_len = min(
                self.need_new_frame(infer_len=infer_len),
                (start + length) - next_start_index,
            )
            self.set_stage(
                start_index=next_start_index, length=deal_len, infer_len=infer_len
            )
            self._tmp_finish_ = False
            valid = True
            break

        return valid

    @abstractmethod
    def load_subtask_runtime(self):
        pass

    def clean_runtime(self):
        self.clean_task_runtime()
