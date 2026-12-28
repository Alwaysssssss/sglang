# SPDX-License-Identifier: Apache-2.0
import math

import torch
import torch.nn.functional as F

from ...ops.normalize_latents import (
    denormalize_latents,
    normalize_latents,
    retrieve_latents,
)
from ...video.video_data import VideoData
from .processor import Processor
from .share_runtime import ProcessorShareRuntimeBase


class InferenceProcessorBase(Processor):
    def __init__(
        self,
        share_runtime: ProcessorShareRuntimeBase,
        seed: int | None = None,
        cpu_offload: bool = True,
    ):
        super().__init__(share_runtime=share_runtime)
        self.__seed__ = seed
        self.__cpu_offload__ = cpu_offload
        self.generator = None

        if not self.__cpu_offload__:
            self.__model_manager__.cuda(check_device=False)

    def Resetgenerator(self) -> torch.Generator | None:
        if self.__seed__ is not None:
            self.generator = torch.Generator(device=self.__device__).manual_seed(
                self.__seed__
            )
        else:
            self.generator = None

        return self.generator

    def read_vae_mean_std(self):
        return (
            self.__model_manager__.vae.latents_mean,
            self.__model_manager__.vae.latents_std,
        )

    def vae_encode(
        self,
        video_data: VideoData,
        do_vae_norm: bool = True,
        cpu_offload: bool | None = None,
    ) -> torch.Tensor:
        cpu_offload = cpu_offload if cpu_offload is not None else self.__cpu_offload__

        if video_data.format == "NCHW":
            video_tensor = self.__pipeline__.video_processor.preprocess_video(
                video_data.data, height=video_data.height, width=video_data.width
            )  # (B,C,F,H,W)
        else:
            video_tensor = self.__pipeline__.video_processor.preprocess_video(
                video_data.to_nchw().data,
                height=video_data.height,
                width=video_data.width,
            )  # (B,C,F,H,W)

        if cpu_offload:
            self.__model_manager__.cuda_module_vae_encoder()

        latents_mean, latents_std = self.read_vae_mean_std()

        latents = self.__model_manager__.vae.encode(
            video_tensor.to(
                device=self.__model_manager__.vae.device,
                dtype=self.__model_manager__.vae.dtype,
            )
        )

        if cpu_offload:
            self.__model_manager__.offload_module_vae_encoder()

        latents = retrieve_latents(
            latents,
            self.generator,
            sample_mode="argmax",
        )

        if do_vae_norm:
            latents = normalize_latents(
                latents=latents.float(),
                latents_mean=latents_mean,
                latents_std=latents_std,
                scaling_factor=self.__model_manager__.vae.scaling_factor,
            )

        latents = latents.to(dtype=self.__dtype__, device=self.__device__)
        return latents

    def vae_decode(
        self,
        latents: torch.Tensor,
        cpu_offload: bool | None = None,
    ) -> torch.Tensor:
        cpu_offload = cpu_offload if cpu_offload is not None else self.__cpu_offload__

        latents_mean, latents_std = self.read_vae_mean_std()

        latents = denormalize_latents(
            latents=latents.float(),
            latents_mean=latents_mean,
            latents_std=latents_std,
            scaling_factor=self.__model_manager__.vae.scaling_factor,
        )
        latents = latents.to(self.__model_manager__.vae.dtype)

        # ## vae.decode
        if cpu_offload:
            self.__model_manager__.cuda_module_vae_decoder()

        extern_args = (
            self.__model_assember__.InferenceConfig().get("vae", {}).get("decode", {})
        )

        for k, v in extern_args.items():
            if isinstance(v, torch.Tensor):
                extern_args[k] = v.to(latents.device, latents.dtype)
        video = self.__model_manager__.vae.decode(
            latents, return_dict=False, **extern_args
        )[0]

        if cpu_offload:
            self.__model_manager__.offload_module_vae_decoder()

        return self.__pipeline__.video_processor.postprocess_video(
            video, output_type="pt"
        )

    def __space_downsample_mask_with_conv3d__(
        self, mask_fchw: torch.Tensor, factor: int = 16
    ) -> torch.Tensor:
        """
        Performs efficient 16x downsampling using conv3d.

        :param mask_fchw: Mask tensor with dimensions (N, C, H, W).
        :type mask_fchw: torch.Tensor
        :param factor: sample rate
        :type factor: int
        :return: sample tensor with (N, C, H//factor, W//factor).
        :rtype: Tensor
        """

        dtype = mask_fchw.dtype
        mask_conv_in = mask_fchw.movedim(0, 1).unsqueeze(0)
        kernel = torch.ones(
            size=(
                mask_fchw.size(1),
                1,
                1,
                factor,
                factor,
            ),
            device=mask_conv_in.device,
            dtype=mask_conv_in.dtype,
        )

        kernel = kernel / kernel[0].numel()
        conv_out = F.conv3d(
            mask_conv_in, kernel, stride=(1, factor, factor), groups=mask_fchw.size(1)
        ).squeeze(0)
        downsampled_mask = torch.where(conv_out > 0, 1.0, 0.0).to(dtype)
        return downsampled_mask.movedim(1, 0)

    def __space_downsample_mask_with_interpolate__(
        self, mask_fchw: torch.Tensor, factor: int = 16
    ) -> torch.Tensor:
        """
        :param mask_fchw: Mask tensor with dimensions (N, C, H, W).
        :type mask_fchw: torch.Tensor
        :param factor: sample rate
        :type factor: int
        :return: sample tensor with (N, C, H//factor, W//factor).
        :rtype: Tensor
        """
        dtype = mask_fchw.dtype
        return F.interpolate(
            mask_fchw,
            size=(
                mask_fchw.size(2) // factor,
                mask_fchw.size(3) // factor,
            ),
            mode="nearest-exact",
        ).to(dtype)

    def mask_encode(
        self,
        mask_data: VideoData,
        aim_shape: tuple,
        use_conv_3d: bool = False,
        return_one_channel: bool = True,
    ) -> torch.Tensor:
        """
        mask_encode 的 Docstring

        :param self: 说明
        :param mask_data: mask video to encode
        :type mask_data: VideoData
        :param aim_shape: give video vae output shape is ok
        :type aim_shape: tuple
        :param use_conv_3d: use conv3d or interpolate to downsample space
        :type use_conv_3d: bool
        :param return_one_channel: channel to 1 or z_compress, the first frame will repeat
        :type return_one_channel: bool
        :return: (B,C,F,H,W)
        :rtype: Tensor
        """
        _, _, f_, h_, w_ = aim_shape

        # channel to 1
        latents = mask_data.data.max(dim=1, keepdim=True)[0]

        # sample width and height
        factor_w, factor_h = (
            math.ceil(mask_data.width / w_),
            math.ceil(mask_data.height / h_),
        )
        if use_conv_3d:
            latents = self.__space_downsample_mask_with_conv3d__(
                mask_data.data, factor=max(factor_w, factor_h)
            )
        else:
            latents = self.__space_downsample_mask_with_interpolate__(
                mask_data.data, factor=max(factor_w, factor_h)
            )

        n, _, h, w = latents.shape
        assert (n - 1) % (f_ - 1) == 0
        z_compress = (n - 1) // (f_ - 1)

        if return_one_channel:
            latents = torch.cat(
                [
                    latents.narrow(dim=0, start=0, length=1).view(1, 1, h, w),
                    latents.narrow(dim=0, start=1, length=n - 1)
                    .view(n // z_compress, z_compress, h, w)
                    .max(dim=1, keepdim=True)[0],
                ],
                dim=0,
            )  # (1+F//4, 1, H, W)
        else:
            latents = torch.cat(
                [
                    latents.narrow(dim=0, start=0, length=1)
                    .view(1, 1, h, w)
                    .expand(1, z_compress, h, w),
                    latents.narrow(dim=0, start=1, length=n - 1).view(
                        n // z_compress, z_compress, h, w
                    ),
                ],
                dim=0,
            )  # (1+F//4, z_compress, H, W)

        return (
            latents.to(device=self.__device__, dtype=self.__dtype__)
            .movedim(0, 1)
            .unsqueeze(0)
        )

    def prompt_embedding(
        self, txt: str, device: torch.device, cpu_offload: bool | None = None
    ) -> tuple[torch.Tensor] | torch.Tensor:
        if txt is None:
            return None

        max_sequence_length = 512
        if cpu_offload:
            self.__model_manager__.cuda_module_text_encoder()

        outputs = self.__pipeline__._get_t5_prompt_embeds(
            prompt=[txt],
            num_videos_per_prompt=1,
            max_sequence_length=max_sequence_length,
            device=self.__device__,
            dtype=self.__dtype__,
        )

        if cpu_offload:
            self.__model_manager__.offload_module_text_encoder()

        if isinstance(outputs, (tuple, list)):
            result = []
            for output in outputs:
                if isinstance(output, torch.Tensor):
                    result.append(output.to(device=device))
                else:
                    result.append(output)
            return tuple(result)
        else:
            if isinstance(outputs, torch.Tensor):
                return outputs.to(device=device)
            else:
                return outputs
