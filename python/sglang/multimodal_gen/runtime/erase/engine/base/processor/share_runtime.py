# SPDX-License-Identifier: Apache-2.0
import argparse
from abc import ABC

import torch
import torch.distributed as dist

from ...manager.assembler import ModelAssemblerBase


class ProcessorShareRuntimeBase(ABC):
    def __init__(
        self,
        device: torch.device,
        dtype: torch.dtype,
        model_assember: ModelAssemblerBase,
        weights: str,
        use_pin_memory: bool,
        use_dynamic_offload: bool,
        vae_max_parallelism: int = 0,
        cmd_args: argparse.Namespace | None = None,
        pipeline=None,
    ):
        super().__init__()
        self.cmd_args = cmd_args
        self.dtype = dtype
        self.device = device

        self.model_assembler = model_assember
        self.model_manager = None
        self.pipeline = pipeline
        self.time_evaluate = self.model_assembler.NewTimeEvaluate()
        if pipeline is not None:
            # A self-contained model owns its weights and placement.
            return

        self.__init_runtime__(
            weights=weights,
            use_pin_memory=use_pin_memory,
            use_dynamic_offload=use_dynamic_offload,
        )
        self.set_vae_max_parallelism(vae_max_parallelism=vae_max_parallelism)

    def __init_runtime__(
        self, weights: str, use_pin_memory: bool, use_dynamic_offload: bool
    ):
        self.model_manager = self.model_assembler.InitModelManager(
            weight_dtype=self.dtype,
            device=self.device,
            weight=weights,
            pin_memory=use_pin_memory,
            dynamic_offload=use_dynamic_offload,
            cmd_args=self.cmd_args,
        )

        self.model_manager.load_raw_models()
        self.model_manager.transfer()

        self.model_manager.cpu(check_device=False)
        self.pipeline = self.model_manager.InitPipeline()

    def set_vae_max_parallelism(self, vae_max_parallelism: int):
        """
        the maximum parallelism of VAE.

        :param vae_max_parallelism: 1 means disabled parallel, 0 means auto. when using auto, use 4 if cuda memory>=30GB else 1
        :type vae_max_parallelism: int
        """
        cuda_device_memory = torch.cuda.get_device_properties(
            self.device
        ).total_memory / (1024**3)  # GB
        if vae_max_parallelism > 1:
            self.model_manager.enable_vae_parallel(parallelism=vae_max_parallelism)
        elif vae_max_parallelism == 1:
            self.model_manager.disable_vae_parallel()
            if cuda_device_memory < self.model_assembler.InferenceConfig().get(
                "vae", {}
            ).get("memory", {}).get(1, 0):
                print(
                    f"your cuda memory({cuda_device_memory:.1f}GB) less than min require={self.model_assembler.InferenceConfig().get('vae', {}).get('memory', {}).get(1, 0):.1f}GB with 1-gpus, auto enable vae low memory mode."
                )
                self.model_manager.set_vae_low_memory_mode(True)
        else:
            # vae_max_parallelism <= 1
            gpu_num = dist.get_world_size()
            parallel_require_memory = (
                self.model_assembler.InferenceConfig()
                .get("vae", {})
                .get("memory", {})
                .get(min(gpu_num, 4), 0)
            )
            if cuda_device_memory < parallel_require_memory:
                print(
                    f"your cuda memory({cuda_device_memory:.1f}GB) less than min require={parallel_require_memory:.1f}GB with {gpu_num}-gpus [max is 4-gpus], auto enable vae low memory mode and close parallel."
                )
                self.model_manager.set_vae_low_memory_mode(True)
                self.model_manager.disable_vae_parallel()
            else:
                self.model_manager.enable_vae_parallel(min(gpu_num, 4))

    @property
    def align_width(self):
        return self.model_assembler.PreConfig().get("align_w")

    @property
    def align_height(self):
        return self.model_assembler.PreConfig().get("align_h", None)

    @property
    def time_shift(self):
        return self.model_assembler.PreConfig().get("TIME_SHIFT", None)

    @property
    def time_sample(self):
        return self.model_assembler.PreConfig().get("TIME_SAMPLE", None)

    @property
    def expect_infer_len(self):
        return self.model_assembler.PreConfig().get("EXPECT_INFER_LEN", None)

    @property
    def min_infer_len(self):
        return self.model_assembler.PreConfig().get("EXPECT_INFER_LEN", None)

    @property
    def batch_overlap(self):
        return self.model_assembler.PreConfig().get("time_overlap", None)

    @property
    def mask_one_channel(self):
        return self.model_assembler.PreConfig().get("mask_one_channel", True)
