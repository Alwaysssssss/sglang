# SPDX-License-Identifier: Apache-2.0
import argparse
import gc
import os
import weakref

import torch
from transformers import (
    AutoTokenizer,
    UMT5EncoderModel,
)

from ..bench.time_bench import test_time
from ..common import GlobalValues
from ..manager.manager import EraseModelManagerBase
from .autoencoder_kl_wan import AutoencoderKLWan
from .flow_match import FlowMatchScheduler
from .pipeline_wan_inpainting import WanPipeline
from .transformer_wan import WanTransformer3DModel


class EraseWan2_2Manager(EraseModelManagerBase):
    def __init__(
        self,
        weight_dtype: torch.dtype,
        device: torch.device,
        weight: str = "datas/weights",
        pin_memory: bool = False,
        dynamic_offload: bool = False,
        cmd_args: argparse.Namespace | None = None,
    ):
        super().__init__(
            weight_dtype=weight_dtype,
            cmd_args=cmd_args,
            device=device,
            weight=weight,
            pin_memory=pin_memory,
            dynamic_offload=dynamic_offload,
        )
        self.check_files()

    def check_files(self):
        ok, need_files = self.files_exist(
            self.__weight__,
            [
                "text_encoder",
                "tokenizer",
                "transformer",
                "vae",
            ],
        )

        if not ok:
            raise ValueError(f"model files: ({need_files}) is not exist")

    @test_time(enable=GlobalValues.ENABLE_PER)
    def load_raw_models(self) -> bool:
        assert self.__weight__ is not None, "need weights"

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.__weight__,
            subfolder="tokenizer",
        )
        self.text_encoder = UMT5EncoderModel.from_pretrained(
            self.__weight__,
            subfolder="text_encoder",
            torch_dtype=self.__weight_dtype__,
        )
        self.vae = AutoencoderKLWan.from_pretrained(
            self.__weight__,
            subfolder="vae",
            torch_dtype=self.__weight_dtype__,
        )
        self.vae.latents_mean = (
            torch.tensor(self.vae.config.latents_mean)
            .view(1, -1, 1, 1, 1)
            .to(self.__device__, torch.float32)
        )
        self.vae.latents_std = (
            torch.tensor(self.vae.config.latents_std)
            .view(1, -1, 1, 1, 1)
            .to(self.__device__, torch.float32)
        )
        self.vae.scaling_factor = 1.0

        self.transformer = WanTransformer3DModel.from_pretrained(
            self.__weight__,
            subfolder="transformer",
            torch_dtype=self.__weight_dtype__,
        )

        try:
            import json

            with open(
                os.path.join(self.__weight__, "transformer", "addition_config.json"),
                "r",
            ) as fp:
                addition_config = json.load(fp)
                self.transformer.addition_config = addition_config
        except (OSError, ValueError):
            self.transformer.addition_config = {}

        self.noise_scheduler = FlowMatchScheduler(
            shift=7, sigma_min=0.0, extra_one_step=True
        )

    def vae_encoder_modules(self) -> list[torch.nn.Module]:
        return [self.vae.encoder, self.vae.quant_conv]

    def vae_decoder_modules(self) -> list[torch.nn.Module]:
        return [self.vae.decoder, self.vae.post_quant_conv]

    @test_time(enable=GlobalValues.ENABLE_PER)
    def InitPipeline(self) -> WanPipeline:
        pipeline = WanPipeline(
            tokenizer=self.tokenizer,
            vae=self.vae,
            text_encoder=self.text_encoder,
            transformer=self.transformer,
            scheduler=self.noise_scheduler,
        )

        self.weak_pipeline = weakref.ref(pipeline)
        gc.collect()
        torch.cuda.empty_cache()
        return pipeline

    def transfer(self):
        if torch.cuda.get_device_properties(self.__device__).total_memory < 26 * (
            1024**3
        ):
            # cuda memory <50GB
            self.vae.enable_slicing()
            self.vae.enable_tiling(
                tile_sample_min_width=768,
                tile_sample_min_height=512,
                tile_sample_stride_width=512,
                tile_sample_stride_height=384,
            )

        super().transfer()
