# SPDX-License-Identifier: Apache-2.0
import math
import os

import torch
import torch.distributed as dist

from ..base.processor import PreProcessorBase
from ..bench.time_bench import test_time
from ..common import GlobalValues
from ..context.erase_sub_task import EraseSubTask
from ..context.task import EraseTask
from ..ops.bbox import scale_and_align_bbox
from ..ops.mask_stabilize import stabilize_mask_
from ..parallel import parallel
from .processor_runtime import EraseProcessorShareRuntime


class ErasePreProcessor(PreProcessorBase):
    def __init__(
        self,
        share_runtime: EraseProcessorShareRuntime,
    ):
        super().__init__(share_runtime=share_runtime)

    @test_time(enable=GlobalValues.ENABLE_PER)
    def __crop_videos__(
        self,
        current_task: EraseSubTask,
        scale_area_ratio: float = 1.0,
        min_pixels: int = 640 * 640,
        max_pixels: int = 1920 * 1088,
        force_crop_align: bool = False,
    ):
        """
        crop area from origin video, do only on CPU, it can be fast with only view change

        :param scale_area_ratio: scale attention area, 1.0 means no change
        :type scale_area_ratio: float
        """
        assert current_task._tmp_bbox is not None
        old_size = current_task._tmp_bbox
        current_task._tmp_bbox = scale_and_align_bbox(
            bbox=current_task._tmp_bbox,
            video_width=current_task._tmp_video_ori.width,
            video_height=current_task._tmp_video_ori.height,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            scale_ratio=scale_area_ratio,
            align_width=self.align_width,
            align_height=self.align_height,
            force_align=force_crop_align,
        )
        print(
            f"video {current_task.share_runtime.ori_video_info.width}x{current_task.share_runtime.ori_video_info.height}, up-scale attention area size from {old_size[2]}x{old_size[3]} to {current_task._tmp_bbox[2]}x{current_task._tmp_bbox[3]}"
        )

        current_task._tmp_crop_video = current_task._tmp_video_ori.crop(
            bbox=current_task._tmp_bbox
        )
        current_task._tmp_mask_video_crop = current_task._tmp_mask_ori.crop(
            bbox=current_task._tmp_bbox
        )

    @test_time(enable=GlobalValues.ENABLE_PER)
    def __padding_all__(
        self,
        current_task: EraseSubTask,
        use_dynamic_num_frames=False,
        dialate_mask_iter: int = 0,
        dialate_mask_ksize: tuple[int, int] = (7, 7),
        stabilize_mask_union: bool = False,
        stabilize_mask_shape: bool = False,
    ):
        """
        gen device tensor
        """
        assert (
            current_task._tmp_crop_video.num_frame
            == current_task._tmp_mask_video_crop.num_frame
        ), "video num_frame should be same as mask-video"
        num_frame = self.infer_num(
            current_num=current_task._tmp_crop_video.num_frame,
            use_dynamic=use_dynamic_num_frames,
        )

        # mask
        current_task._tmp_mask_video_input = (
            current_task._tmp_mask_video_crop.shallow_copy().to(
                device=self.__device__, dtype=self.__dtype__, format="NCHW"
            )
        )
        current_task._tmp_mask_video_input.dialate(
            dialate_iter=dialate_mask_iter, ksize=dialate_mask_ksize
        )

        current_task._tmp_mask_video_input = (
            current_task._tmp_mask_video_input.align_to(
                align_w=self.align_width, align_h=self.align_height
            )
        )
        current_task._tmp_mask_video_input = (
            current_task._tmp_mask_video_input.repeat_num_to(
                num_frame=num_frame,
                recycle=False,
                check_num=True,
            )
        )

        if stabilize_mask_union or stabilize_mask_shape:
            stabilize_mask_(
                current_task._tmp_mask_video_input.data,
                overlap=current_task._tmp_overlap_len,
                length=current_task.__to_deal_length__,
                union=stabilize_mask_union,
                shape=stabilize_mask_shape,
            )

        # video
        current_task._tmp_video_input = current_task._tmp_crop_video.shallow_copy().to(
            device=self.__device__, dtype=self.__dtype__, format="NCHW"
        )
        current_task._tmp_video_input = current_task._tmp_video_input.align_to(
            align_w=self.align_width, align_h=self.align_height
        )
        current_task._tmp_video_input = current_task._tmp_video_input.repeat_num_to(
            num_frame=num_frame,
            recycle=False,
            check_num=True,
        )

    @test_time(enable=GlobalValues.ENABLE_PER)
    def __remove_video_mask_area__(self, current_task: EraseSubTask):
        # remove mask area of origin-video
        dtype = current_task._tmp_video_input.dtype
        current_task._tmp_video_input.data = (
            current_task._tmp_video_input.data
            * (1 - current_task._tmp_mask_video_input.data)
        ).to(dtype=dtype)

    @torch.no_grad()
    @test_time(enable=GlobalValues.ENABLE_PER)
    def __call__(
        self,
        task: EraseTask,
        ksize=(7, 7),
        dialate_iter=7,
        scale_area_ratio: float = 1.0,
        min_pixels: int = 640 * 640,
        max_pixels: int = 1920 * 1088,
        force_crop_align: bool = False,
        use_dynamic_num_frames=False,
        batch_overlap: int | None = None,
        stabilize_mask_union: bool = False,
        stabilize_mask_shape: bool = False,
        *args,
        **kwargs,
    ) -> EraseTask:
        current_task = task.current_task()
        assert isinstance(current_task, EraseSubTask), (
            "only support EraseSubTask at this time"
        )

        # crop attention area
        self.__crop_videos__(
            current_task=current_task,
            scale_area_ratio=scale_area_ratio,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            force_crop_align=force_crop_align,
        )

        # padding video F,H,W and audio-frame
        self.__padding_all__(
            current_task=current_task,
            use_dynamic_num_frames=use_dynamic_num_frames,
            dialate_mask_iter=dialate_iter,
            dialate_mask_ksize=ksize,
            stabilize_mask_union=stabilize_mask_union,
            stabilize_mask_shape=stabilize_mask_shape,
        )

        # remove ori-content refer by mask
        self.__remove_video_mask_area__(current_task=current_task)

        current_task._tmp_next_expected_overlap_len = (
            self.batch_overlap if batch_overlap is None else batch_overlap
        )

        if GlobalValues.save_model_io and dist.get_rank() == 0:
            from ..video.video_writer import TensorSaveVideo

            TensorSaveVideo.videodata_to_video(
                data=current_task._tmp_video_ori,
                path=os.path.join(
                    f"{self.__cmd_args__.debug_save_path}",
                    f"{self.task_fold(task=task)}",
                    "video_ori.mp4",
                ),
                fps=25,
            )
            TensorSaveVideo.videodata_to_video(
                data=current_task._tmp_mask_ori,
                path=os.path.join(
                    f"{self.__cmd_args__.debug_save_path}",
                    f"{self.task_fold(task=task)}",
                    "mask_ori.mp4",
                ),
                fps=25,
            )

        return task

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

    @property
    def align_width(self) -> int:
        c = math.log2(parallel.sp_size)

        return int(super().align_width * math.pow(2, math.ceil(c / 2)))

    @property
    def align_height(self) -> int:
        c = math.log2(parallel.sp_size)
        return int(super().align_height * math.pow(2, c // 2))
