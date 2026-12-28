# SPDX-License-Identifier: Apache-2.0
import os

import torch
import torch.distributed as dist

from ..base.processor import InferenceProcessorBase
from ..bench.cuda_bench import test_time_cuda
from ..bench.time_bench import test_time
from ..common import GlobalValues
from ..context.erase_sub_task import EraseSubTask
from ..context.task import EraseTask
from ..memory.module_offload import offload_tools
from ..video.video_data import VideoData
from .processor_runtime import EraseProcessorShareRuntime


class EraseInferenceProcessor(InferenceProcessorBase):
    def __init__(
        self,
        share_runtime: EraseProcessorShareRuntime,
        seed: int | None = None,
        cpu_offload: bool = True,
    ):
        super().__init__(
            share_runtime=share_runtime, seed=seed, cpu_offload=cpu_offload
        )

    @test_time_cuda(
        enable=GlobalValues.ENABLE_PER,
        contain_cpu=GlobalValues.PERF_CPU,
        contain_cuda=GlobalValues.PERF_CUDA,
    )
    def vae_encode(
        self,
        video_data: VideoData,
        do_vae_norm: bool = True,
        cpu_offload: bool | None = None,
    ) -> torch.Tensor:
        return super().vae_encode(
            video_data=video_data, do_vae_norm=do_vae_norm, cpu_offload=cpu_offload
        )

    @test_time_cuda(
        enable=GlobalValues.ENABLE_PER,
        contain_cpu=GlobalValues.PERF_CPU,
        contain_cuda=GlobalValues.PERF_CUDA,
    )
    def mask_encode(
        self,
        mask_data: VideoData,
        aim_shape: tuple,
        use_conv_3d: bool = False,
        return_one_channel: bool = True,
    ) -> torch.Tensor:
        return super().mask_encode(
            mask_data=mask_data,
            aim_shape=aim_shape,
            use_conv_3d=use_conv_3d,
            return_one_channel=return_one_channel,
        )

    @test_time(enable=GlobalValues.ENABLE_PER)
    @torch.no_grad()
    def __call__(
        self,
        task: EraseTask,
        generator: torch.Generator | None = None,
        strength: float = 1.0,
        decode_timestep: float = 0.0,
        decode_noise_scale: float = 0.0,
        guidance_scale: float = 3.0,
        num_inference_steps: int = 50,
        dynamic_cfg=True,
        cfg_step=10,
        enable_dynamic_cfg_space=True,
        teacache_threshold=0.0,
        max_teacache_consecutive_skip=2,
        *args,
        **kwargs,
    ) -> EraseTask:

        offload_tools.flush_memory()
        torch.distributed.barrier()
        current_task = task.current_task()
        assert isinstance(current_task, EraseSubTask), (
            "only support EraseSubTask at this time"
        )

        print(
            f"cfg config: guidance_scale={guidance_scale}, dynamic_cfg={dynamic_cfg}, cfg_step={cfg_step}, enable_dynamic_cfg_space={enable_dynamic_cfg_space}"
        )
        print(
            f"tea-cache config: teacache_threshold={teacache_threshold}, max_teacache_consecutive_skip={max_teacache_consecutive_skip}"
        )

        # videos sample
        cond_latent = self.vae_encode(
            current_task._tmp_video_input,
            do_vae_norm=True,
        )
        current_task.set_progress_pos_vae_encode()

        # guss_mask
        mask_latent = self.mask_encode(
            current_task._tmp_mask_video_input,
            aim_shape=tuple(cond_latent.shape),
            use_conv_3d=True,
            return_one_channel=self.__share_runtime__.mask_one_channel,
        )

        if GlobalValues.save_model_io and dist.get_rank() == 0:
            from ..video.video_writer import TensorSaveVideo

            TensorSaveVideo.videodata_to_video(
                data=current_task._tmp_video_input,
                path=os.path.join(
                    f"{self.__cmd_args__.debug_save_path}",
                    f"{self.task_fold(task=task)}",
                    "video_input.mp4",
                ),
                fps=25,
            )
            TensorSaveVideo.videodata_to_video(
                data=current_task._tmp_mask_video_input,
                path=os.path.join(
                    f"{self.__cmd_args__.debug_save_path}",
                    f"{self.task_fold(task=task)}",
                    "mask_input.mp4",
                ),
                fps=25,
            )

        if self.__cpu_offload__:
            self.__model_manager__.cuda_module_transformer()

        if hasattr(self.__cmd_args__, "only_vae") and self.__cmd_args__.only_vae:
            # only run vae mode
            generate_latent = cond_latent
            print(
                "warning: skip diffusion and only vae encode-decode, this funtion only prepare for debug. If you accidentally enabled it, you can disable it by setting only_vae=false."
            )
        else:
            # inference
            max_seq_len = (
                current_task._tmp_prompt_embedding.size(1)
                if isinstance(current_task._tmp_prompt_embedding, torch.Tensor)
                else current_task._tmp_prompt_embedding[0].size(1)
            )

            current_task._tmp_prompt_embedding = self.__param_device__(
                current_task._tmp_prompt_embedding
            )
            current_task._tmp_negative_prompt_embedding = self.__param_device__(
                current_task._tmp_negative_prompt_embedding
            )

            generate_latent = self.__pipeline__(
                prompt=None,
                negative_prompt=None,
                height=current_task._tmp_video_input.height,
                width=current_task._tmp_video_input.width,
                num_frames=current_task._tmp_video_input.num_frame,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,  # 3.0
                generator=generator if generator is not None else self.Resetgenerator(),
                output_type="latent",
                cond_latents=cond_latent,
                cond_masks=mask_latent,
                prompt_embeds=current_task._tmp_prompt_embedding,
                negative_prompt_embeds=current_task._tmp_negative_prompt_embedding,
                strength=strength,
                max_sequence_length=max_seq_len,
                # decode_timestep=decode_timestep,  # 0.03
                # decode_noise_scale=decode_noise_scale,  # 0.025
                dynamic_cfg=dynamic_cfg,
                cfg_step=cfg_step,
                enable_dynamic_cfg_space=enable_dynamic_cfg_space,
                teacache_threshold=teacache_threshold,
                max_teacache_consecutive_skip=max_teacache_consecutive_skip,
                progress_recorder=task.progress_recorder(),
                device=self.__device__,
            )[0]

        if self.__cpu_offload__:
            self.__model_manager__.offload_module_transformer()

        current_task._tmp_video_gen = current_task._tmp_video_input.shallow_copy()
        current_task._tmp_video_gen.data = self.vae_decode(generate_latent)[0]
        current_task.set_progress_pos_vae_decode()

        if GlobalValues.save_model_io and dist.get_rank() == 0:
            TensorSaveVideo.videodata_to_video(
                data=current_task._tmp_video_gen,
                path=os.path.join(
                    f"{self.__cmd_args__.debug_save_path}",
                    f"{self.task_fold(task=task)}",
                    "video_gen.mp4",
                ),
                fps=25,
            )
        return task
