# SPDX-License-Identifier: Apache-2.0
from collections.abc import Callable

import torch

from ..base.processor import ExecutorProcessorBase
from ..bench.time_bench import test_time
from ..common import GlobalValues
from ..context.progress_recorder import EraseProgressRecorder
from ..context.task import EraseTask
from ..memory.module_offload import offload_tools
from .inference import EraseInferenceProcessor
from .post_process import ErasePostProcessor
from .pre_process import ErasePreProcessor
from .processor_runtime import EraseProcessorShareRuntime


class EraseExecutor(ExecutorProcessorBase):
    def __init__(
        self,
        pre_processor: ErasePreProcessor,
        inference_processor: EraseInferenceProcessor,
        post_processor: ErasePostProcessor,
        share_runtime: EraseProcessorShareRuntime,
    ):
        super().__init__(
            share_runtime=share_runtime,
            pre_processor=pre_processor,
            inference_processor=inference_processor,
            post_processor=post_processor,
        )
        self.pre_processor: ErasePreProcessor
        self.inference_processor: EraseInferenceProcessor
        self.post_processor: ErasePostProcessor

    @test_time(enable=GlobalValues.ENABLE_PER)
    def step(
        self,
        task: EraseTask,
        pre_call_args: dict,
        infer_call_args: dict,
        post_call_args: dict,
        batch_overlap: int | None = None,
    ) -> EraseTask:
        if batch_overlap is None:
            batch_overlap = self.batch_overlap
        task.flush_subtasks_frames_cache()

        current_task = task.current_task()
        if current_task is None:
            return task

        # load inputs
        if not current_task.check_input_ready():
            assert current_task.is_head_task(), (
                "internal error, need previous task outputs"
            )

            load_indexs = current_task.next_load_indexs()[0]
            print("load_indexs", load_indexs)
            decode_frames = task.share_runtime.ori_video_info.load_data_by_index(
                load_indexs,
                format="NCHW",
                device="cpu",
            )
            assert decode_frames.num_frame > 0, "empty decode video"
            assert decode_frames.try_norm(self.__dtype__)
            current_task.append_input_frames(decode_frames)
            mask_frames = task.share_runtime.ori_mask_video_info.load_data_by_index(
                load_indexs,
                format="NCHW",
                device="cpu",
            )

            assert (
                mask_frames.num_frame == decode_frames.num_frame
                and mask_frames.height == decode_frames.height
                and mask_frames.width == decode_frames.width
            ), (
                f"mask_frame get {mask_frames.shape}, but video_frame get {decode_frames.shape}"
            )
            task.share_runtime.append_mask_frames(
                mask_frames, save_dtype=self.__dtype__
            )

        if not current_task.check_input_ready():
            assert current_task.is_head_task(), "sub-task scheduler error"
            # need to load more frames
            return task

        if current_task.is_tmp_task_finish():
            # only load data, do no other process
            return task

        current_task.set_progress_pos_start()
        current_task.load_input_video_frame()
        current_task.load_subtask_runtime()

        if current_task._tmp_bbox is None:
            print(
                f"skip task-{current_task.task_index}@{len(task)}, effective-start={current_task.__to_start_index__}, bygone-overlap={current_task._tmp_overlap_len}, effective-len={current_task.__to_deal_length__}, future-load={current_task._tmp_video_ori.num_frame - current_task.__to_deal_length__ - current_task._tmp_overlap_len}, no bbox"
            )
            current_task._tmp_video_ori_modified = (
                current_task._tmp_video_ori.shallow_copy()
            )

            current_task._tmp_next_expected_overlap_len = batch_overlap
            current_task.set_tmp_task_finish()
            task.progress_recorder().set_pos_end()
            current_task.add_progress_batch_step()
            current_task.next_pos(infer_len=self.expect_infer_len)
            return task

        print(
            f"start deal: task-{current_task.task_index}@{len(task)}, effective-start={current_task.__to_start_index__}, bygone-overlap={current_task._tmp_overlap_len}, effective-len={current_task.__to_deal_length__}, future-load={current_task._tmp_video_ori.num_frame - current_task.__to_deal_length__ - current_task._tmp_overlap_len}, max support batch-len={self.expect_infer_len}"
        )

        # run infer
        task = self.pre_processor(
            task=task, batch_overlap=batch_overlap, **pre_call_args
        )
        task.progress_recorder().set_pos_preprocess()
        task = self.inference_processor(task=task, **infer_call_args)
        task = self.post_processor(task=task, **post_call_args)
        task.progress_recorder().set_pos_postprocess()
        task.progress_recorder().print_progress()

        # set end flag
        current_task.set_tmp_task_finish()
        task.progress_recorder().set_pos_end()
        current_task.add_progress_batch_step()
        current_task.next_pos(infer_len=self.expect_infer_len)

        return task

    @test_time(enable=GlobalValues.ENABLE_PER)
    def modal_embedding(self, task: EraseTask) -> EraseTask:
        """
        do audio and text embedding for each sub-task

        :param task: task to process
        :type task: EraseTask
        :return: task itself
        :rtype: EraseTask
        """
        assert task is not None

        if len(task.sub_tasks) < 1:
            return task

        self.__model_manager__.cuda_module_text_encoder()
        task.erase_tasks_embedding_txt(
            encode_function=self.inference_processor.prompt_embedding, cpu_offload=False
        )
        self.__model_manager__.offload_module_text_encoder()
        return task

    @test_time(enable=GlobalValues.ENABLE_PER)
    @torch.no_grad()
    def __call__(
        self,
        task: EraseTask,
        *,
        start_callback: Callable[[], None] | None = None,
        end_callback: Callable[[], None] | None = None,
        pre_call_args: dict,
        infer_call_args: dict,
        post_call_args: dict,
        overlap_frames: int | None = None,
    ) -> EraseTask:
        try:
            # overlap_frames overrides the model default (PreConfig time_overlap)
            batch_overlap = (
                self.batch_overlap if overlap_frames is None else overlap_frames
            )
            assert 0 <= batch_overlap < self.expect_infer_len, (
                f"overlap_frames must be in [0, {self.expect_infer_len}), got {batch_overlap}"
            )
            print(
                f"batch overlap frames: {batch_overlap} (request={overlap_frames}, default={self.batch_overlap})"
            )

            if GlobalValues.reload_env_flag():
                GlobalValues.reload_env_values()
                print("reload env value.")

            offload_tools.flush_memory()

            if task.progress_recorder() is None:
                task.share_runtime.progress_recorder = EraseProgressRecorder(
                    time_evaluator=self.__model_assember__.NewTimeEvaluate()
                )

            if start_callback:
                start_callback()
            task.init_subtask_pos(self.expect_infer_len, overlap=batch_overlap)
            task = self.modal_embedding(task)
            while not task.is_finish():
                task.next_task()
                if task.current_task() is None:
                    break
                task.progress_recorder().print_progress()
                task = self.step(
                    task,
                    pre_call_args=pre_call_args,
                    infer_call_args=infer_call_args,
                    post_call_args=post_call_args,
                    batch_overlap=batch_overlap,
                )
                offload_tools.flush_memory()
                task.progress_recorder().print_progress()
            task.progress_recorder().done()
            task.done()
        except Exception as ex:
            if end_callback:
                end_callback()
            task.interrupt()
            print(f"executor receive exception: {ex}")
            raise
        return task
