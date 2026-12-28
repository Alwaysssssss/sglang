# SPDX-License-Identifier: Apache-2.0
import argparse
import os
from abc import ABC, abstractmethod

import torch


class ModelManagerBase(ABC):
    def __init__(
        self,
        weight_dtype: torch.dtype,
        device: torch.device,
        weight: str | None = None,
        pin_memory: bool = False,
        dynamic_offload: bool = False,
        cmd_args: argparse.Namespace | None = None,
    ):
        super().__init__()
        self.__cmd_args__ = cmd_args
        self.__pin_memory__ = pin_memory
        self.__dynamic_offload__ = dynamic_offload
        self.__weight_dtype__ = weight_dtype
        self.__device__ = device

        self.__weight__ = (
            weight
            if weight is not None
            else os.environ.get(self.weight_env_name(), None)
        )

        # modules
        self.noise_scheduler = None
        self.vae = None
        # audio
        self.audio_encoder = None
        self.audio_processor = None

        # text
        self.tokenizer = None
        self.text_encoder = None
        self.transformer = None

        self.weak_pipeline = None

    @abstractmethod
    def weight_env_name(self) -> str:
        return "MODEL_PATH"

    def all_modules(self) -> list[torch.nn.Module]:
        return (
            self.text_encoder_modules()
            + self.audio_encoder_modules()
            + self.vae_encoder_modules()
            + self.vae_decoder_modules()
            + self.transformer_modules()
        )

    def text_encoder_modules(self) -> list[torch.nn.Module]:
        return [self.text_encoder] if self.text_encoder is not None else []

    def audio_encoder_modules(self) -> list[torch.nn.Module]:
        return [self.audio_encoder] if self.audio_encoder is not None else []

    def vae_encoder_modules(self) -> list[torch.nn.Module]:
        return [self.vae.encoder] if self.vae is not None else []

    def vae_decoder_modules(self) -> list[torch.nn.Module]:
        return [self.vae.decoder] if self.vae is not None else []

    def transformer_modules(self) -> list[torch.nn.Module]:
        return [self.transformer] if self.transformer is not None else []

    def cuda_module_text_encoder(self):
        self.to(device=self.__device__, modules=self.text_encoder_modules())

    def offload_module_text_encoder(self):
        self.to(device=torch.device("cpu"), modules=self.text_encoder_modules())

    def cuda_module_audio_encoder(self):
        self.to(device=self.__device__, modules=self.audio_encoder_modules())

    def offload_module_audio_encoder(self):
        self.to(device=torch.device("cpu"), modules=self.audio_encoder_modules())

    def cuda_module_vae_encoder(self):
        self.to(
            device=self.__device__,
            modules=self.vae_encoder_modules(),
        )

    def offload_module_vae_encoder(self):
        self.to(
            device=torch.device("cpu"),
            modules=self.vae_encoder_modules(),
        )

    def cuda_module_vae_decoder(self):
        self.to(
            device=self.__device__,
            modules=self.vae_decoder_modules(),
        )

    def offload_module_vae_decoder(self):
        self.to(
            device=torch.device("cpu"),
            modules=self.vae_decoder_modules(),
        )

    def cuda_module_transformer(self):
        self.to(device=self.__device__, modules=self.transformer_modules())

    def offload_module_transformer(self):
        self.to(device=torch.device("cpu"), modules=self.transformer_modules())

    def check_files(self):
        # check root fold
        assert os.path.exists(self.__weight__), (
            f"model path root ({self.__weight__}) is not exist"
        )

        # check models
        assert os.path.exists(os.path.join(self.__weight__, "tokenizer")), (
            "tokenizer path is not exist"
        )
        assert os.path.exists(os.path.join(self.__weight__, "text_encoder")), (
            "text_encoder path is not exist"
        )
        assert os.path.exists(os.path.join(self.__weight__, "vae")), (
            "vae path is not exist"
        )
        assert os.path.exists(os.path.join(self.__weight__, "transformer")), (
            "transformer path is not exist"
        )

    def cpu(
        self,
        check_device: bool = True,
    ):
        self.to(
            torch.device("cpu"), modules=self.all_modules(), check_device=check_device
        )

    def cuda(
        self,
        check_device: bool = True,
    ):
        self.to(self.__device__, modules=self.all_modules(), check_device=check_device)

    @abstractmethod
    def to(
        self,
        device: torch.device,
        modules: torch.nn.Module | list[torch.nn.Module] = None,
        check_device: bool = True,
    ):
        pass

    @abstractmethod
    def load_raw_models(self) -> bool:
        pass

    @abstractmethod
    def register_pin_memory(self):
        pass

    @abstractmethod
    def register_modules_dynamic_offload(self):
        pass

    @abstractmethod
    def offload_modules_with_dynamic_offload(self):
        pass

    def quant(self):
        pass

    def set_vae_low_memory_mode(self, enable=True) -> bool:
        return False

    @abstractmethod
    def InitPipeline(self):
        return None

    def enable_vae_parallel(self, parallelism=1, latent_overlap=4):
        if hasattr(self.vae, "enable_parallel"):
            self.vae.enable_parallel(parallelism, latent_overlap)
        elif parallelism > 1:
            print("Warning: VAE parallel is not Implement, not to enable VAE parallel.")

    def disable_vae_parallel(self):
        if hasattr(self.vae, "disable_parallel"):
            self.vae.disable_parallel()
        else:
            self.enable_vae_parallel(parallelism=1)

    @staticmethod
    def files_exist(root_fold: str, sub_folders: list[str]) -> tuple[bool, list[str]]:
        need_files = []
        if not os.path.exists(root_fold):
            need_files.append(root_fold)

        for sub_folder in sub_folders:
            check_path = os.path.join(root_fold, sub_folder)
            if not os.path.exists(check_path):
                need_files.append(check_path)

        if len(need_files) > 0:
            return False, need_files
        else:
            return True, None
