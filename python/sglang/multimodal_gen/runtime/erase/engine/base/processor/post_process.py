# SPDX-License-Identifier: Apache-2.0

from ...ops.blend import tensors_blend
from ..context.sub_task import SubTaskBase
from .processor import Processor
from .share_runtime import ProcessorShareRuntimeBase


class PostProcessorBase(Processor):
    def __init__(
        self,
        share_runtime: ProcessorShareRuntimeBase,
    ):
        super().__init__(share_runtime=share_runtime)

    def fuse_overlap(self, task: SubTaskBase, mode: str = "before") -> SubTaskBase:
        """
        fuse overlap frames

        :type task: SubTaskBase
        :param mode:  "before" | "after"  | "cosine" | "linear" | "sigmoid" | f"value:{float}"
        :type mode: str | float
        :return:
        :rtype: SubTaskBase
        """
        if task._tmp_overlap_len < 1:
            return task

        before_gen = task.__cache_overlap_output_frames__.data.to(
            device=task._tmp_video_ori_modified.device,
            dtype=task._tmp_video_ori_modified.dtype,
        )

        task._tmp_video_ori_modified.data[: task._tmp_overlap_len] = tensors_blend(
            before_gen,
            task._tmp_video_ori_modified.data[: task._tmp_overlap_len],
            mode=mode,
            dim=0,
        )
