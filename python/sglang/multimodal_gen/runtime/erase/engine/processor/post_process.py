# SPDX-License-Identifier: Apache-2.0
import os

import torch.distributed as dist

from ..base.processor.post_process import PostProcessorBase
from ..bench.time_bench import test_time
from ..common import GlobalValues
from ..context.erase_sub_task import EraseSubTask
from ..context.task import EraseTask
from ..ops.colorfix import adaptive_instance_normalization_mask
from .processor_runtime import EraseProcessorShareRuntime


class ErasePostProcessor(PostProcessorBase):
    def __init__(
        self,
        share_runtime: EraseProcessorShareRuntime,
    ):
        super().__init__(share_runtime=share_runtime)

    def paste_modify_back(
        self,
        task: EraseTask,
        dialate_iter: int = 20,
        ksize: tuple[int] | int = (5, 5),
        guss_dialate_sigma: int = 0.8,
        remain_distance: int = 2,
        enable_colorfix=True,
        direct_out=True,
        color_space="RGB",
        only_guss=False,
        per_channel=False,
    ):
        """
        paste modify area from `_tmp_video_gen` to `_tmp_video_input`, get `_tmp_video_input_modified`

        :param task: context
        :type task: EraseTask
        :param dialate_iter: dialate times, can get large guss area
        :type dialate_iter: int
        :param ksize: guss dialate kernel size, must value[i]%2==1
        :type ksize: tuple[int]
        :param guss_dialate_sigma: guss kernel sigma
        :type guss_dialate_sigma: int
        """
        current_task = task.current_task()
        assert isinstance(current_task, EraseSubTask), (
            "only support EraseSubTask at this time"
        )

        if not isinstance(ksize, tuple):
            ksize = (ksize, ksize)

        if not direct_out:
            past_mask = current_task._tmp_mask_video_input.gussian_dialate(
                dialate_iter=dialate_iter,
                ksize=ksize,
                guss_dialate_sigma=guss_dialate_sigma,
                remain_distance=remain_distance,
            )  # is dialate during preprocess
            if enable_colorfix:
                current_task._tmp_video_gen.data = adaptive_instance_normalization_mask(
                    content_feat=current_task._tmp_video_gen.data,
                    style_feat=current_task._tmp_video_input.data,
                    refer_mask=(
                        (1 - current_task._tmp_mask_video_input.data)
                        if not only_guss
                        else (past_mask * (1 - current_task._tmp_mask_video_input.data))
                    ),
                    valid_mask=current_task._tmp_mask_video_input.data,
                    type=color_space,
                    per_channel=per_channel,
                )

            current_task._tmp_video_input_modified = (
                current_task._tmp_video_input.shallow_copy()
            )
            current_task._tmp_video_input_modified.data = (
                current_task._tmp_video_input.data * (1 - past_mask.data)
                + current_task._tmp_video_gen.data * past_mask.data
            ).to(current_task._tmp_video_input.dtype)
        else:
            current_task._tmp_video_input_modified = (
                current_task._tmp_video_input.shallow_copy()
            )
            current_task._tmp_video_input_modified.data = (
                current_task._tmp_video_gen.data
            )

        # reset erase area mask to 0
        current_task.share_runtime.__cache_mask_video_frames__.narraw_frame(
            start=current_task.__to_start_index__,
            length=current_task.__to_deal_length__,
        ).set_value(bbox=current_task._tmp_bbox, value=0)

        current_task._tmp_video_gen = None
        current_task._tmp_video_input = None
        return task

    @test_time(enable=GlobalValues.ENABLE_PER)
    def __call__(
        self,
        task: EraseTask,
        batch_stride=31,
        enable_colorfix=True,
        direct_out=True,
        dialate_kernel_size: int = 5,
        guss_dialate_iter: int = 20,
        guss_dialate_sigma: float = 0.8,
        overlap_fuse_mode: str = "before",
        enable_dp: bool = True,
        *args,
        **kwargs,
    ) -> EraseTask:
        current_task = task.current_task()
        assert isinstance(current_task, EraseSubTask), (
            "only support EraseSubTask at this time"
        )

        self.paste_modify_back(
            task=task,
            dialate_iter=guss_dialate_iter,
            ksize=dialate_kernel_size,
            guss_dialate_sigma=guss_dialate_sigma,
            enable_colorfix=enable_colorfix,
            direct_out=direct_out,
        )

        current_task._tmp_crop_video_modified = (
            current_task._tmp_video_input_modified[
                : current_task._tmp_crop_video.num_frame
            ]
            .crop(bbox=[0, 0, *(current_task._tmp_bbox[2:])])
            .to(
                device=current_task._tmp_crop_video.device,
                format=current_task._tmp_crop_video.format,
            )
        )  # remove padding num_frame and weight and height in tail

        # paste crop into ori
        current_task._tmp_video_ori_modified = (
            current_task._tmp_video_ori.shallow_copy()
        )
        current_task._tmp_video_ori_modified.splice(
            left_top=current_task._tmp_bbox[:2],
            video_data=current_task._tmp_crop_video_modified,
        )
        self.fuse_overlap(current_task, mode=overlap_fuse_mode)

        if GlobalValues.save_model_io and dist.get_rank() == 0:
            from ..video.video_writer import TensorSaveVideo

            TensorSaveVideo.videodata_to_video(
                data=current_task._tmp_crop_video_modified,
                path=os.path.join(
                    f"{self.__cmd_args__.debug_save_path}",
                    f"{self.task_fold(task=task)}",
                    "video_crop_modified.mp4",
                ),
                fps=25,
            )

            TensorSaveVideo.videodata_to_video(
                data=current_task._tmp_video_ori_modified,
                path=os.path.join(
                    f"{self.__cmd_args__.debug_save_path}",
                    f"{self.task_fold(task=task)}",
                    "video_ori_modified.mp4",
                ),
                fps=25,
            )

        return task
