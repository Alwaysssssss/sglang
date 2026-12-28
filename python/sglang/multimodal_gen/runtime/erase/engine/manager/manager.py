# SPDX-License-Identifier: Apache-2.0
import argparse
import gc

import torch

from ..base.models import ModelManagerBase
from ..bench.time_bench import test_time
from ..common import GlobalValues
from ..memory import offload_tools


class EraseModelManagerBase(ModelManagerBase):
    def __init__(
        self,
        weight_dtype: torch.dtype,
        device: torch.device,
        weight: str | None = None,
        pin_memory: bool = False,
        dynamic_offload: bool = False,
        cmd_args: argparse.Namespace | None = None,
    ):
        super().__init__(
            weight_dtype=weight_dtype,
            device=device,
            weight=weight,
            pin_memory=pin_memory,
            dynamic_offload=dynamic_offload,
            cmd_args=cmd_args,
        )

    def weight_env_name(self) -> str:
        return "ERASE_MODEL_PATH"

    def to(
        self,
        device: torch.device,
        modules: torch.nn.Module | list[torch.nn.Module] = None,
        check_device: bool = True,
    ):
        if modules is None:
            modules = self.all_modules()
        elif not isinstance(modules, (list, tuple)):
            modules = [modules]

        for model in modules:
            if device == torch.device("cpu"):
                offload_tools.offload_module(module=model, check_device=check_device)
            else:
                offload_tools.cuda_module(
                    module=model,
                    device=device,
                    contain_sub=True,
                    check_device=check_device,
                )

        gc.collect()
        torch.cuda.empty_cache()

    @test_time(enable=GlobalValues.ENABLE_PER)
    def register_pin_memory(self):
        for model in self.all_modules():
            offload_tools.malloc_pin_memory(model)
            offload_tools.offload_module(module=model, check_device=False)

    @test_time(enable=GlobalValues.ENABLE_PER)
    def register_modules_dynamic_offload(self):
        from ..memory import (
            FlexibleMemoryState,
            FlexibleModuleExtentCudaAsync,
        )

        for model in self.all_modules():
            FlexibleModuleExtentCudaAsync.register_module_extent_by_size(
                module=model,
                calc_device=self.__device__,
                min_size=1024**2 * 15,
                max_size=1024**2 * 500,
            )  # 15MB~500MB
        print(
            f"register flexible CUDA memory (not include all weights): {FlexibleMemoryState.get_device_state(device=self.__device__).total_flexible_register_bytes / (1024**3):.2f}GB"
        )

    def offload_modules_with_dynamic_offload(self):
        from ..memory import FlexibleModuleExtentCudaAsync

        for model in self.all_modules():
            FlexibleModuleExtentCudaAsync.offload_all_module_with_flexible_extent(
                module=model, check_device=False
            )

    @test_time(enable=GlobalValues.ENABLE_PER)
    def quant(self):
        _quant_device = (
            self.__device__
            if (
                not hasattr(self.__cmd_args__, "quant_in_host")
                or not self.__cmd_args__.quant_in_host
            )
            else torch.device("cpu")
        )

        if (
            self.__cmd_args__ is not None
            and hasattr(self.__cmd_args__, "text_encoder_quant")
            and self.__cmd_args__.text_encoder_quant
        ):
            from ..qlinear import W8A8OHalfLinearDynamicInputScaleE2E

            device = self.text_encoder.device
            self.text_encoder = W8A8OHalfLinearDynamicInputScaleE2E(
                self.text_encoder,
                weight_sym_quant=False,
                via_device=_quant_device,
            )
            self.text_encoder = self.text_encoder.to(device)

        if (
            self.__cmd_args__ is not None
            and hasattr(self.__cmd_args__, "transformer_w_quant")
            and self.__cmd_args__.transformer_w_quant
        ):
            from ..qlinear import W8A8OHalfLinearDynamicInputScaleE2E

            device = self.transformer.device
            self.transformer = W8A8OHalfLinearDynamicInputScaleE2E(
                self.transformer, weight_sym_quant=False, via_device=_quant_device
            )
            self.transformer = self.transformer.to(device)

    def set_vae_low_memory_mode(self, enable=True) -> bool:
        if enable:
            self.vae.enable_slicing()
            self.vae.enable_tiling(
                tile_sample_min_width=768,
                tile_sample_min_height=512,
                tile_sample_min_num_frames=16,
                tile_sample_stride_width=512,
                tile_sample_stride_height=384,
                tile_sample_stride_num_frames=8,
            )
        else:
            self.vae.disable_slicing()
            self.vae.disable_tiling()
        return True

    def transfer(self):
        for model in self.all_modules():
            model.eval()

        self.quant()

        if self.__dynamic_offload__:
            self.register_modules_dynamic_offload()

        if self.__pin_memory__:
            self.register_pin_memory()

        if self.__dynamic_offload__:
            self.offload_modules_with_dynamic_offload()
