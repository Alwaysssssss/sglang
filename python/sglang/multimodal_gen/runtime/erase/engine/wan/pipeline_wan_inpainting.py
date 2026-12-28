# Copyright 2025 The Wan Team and The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import html
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, ClassVar

import regex as re
import torch
from diffusers.callbacks import MultiPipelineCallbacks, PipelineCallback
from diffusers.loaders import WanLoraLoaderMixin
from diffusers.pipelines.pipeline_utils import DiffusionPipeline
from diffusers.pipelines.wan.pipeline_output import WanPipelineOutput
from diffusers.utils import (
    is_ftfy_available,
    logging,
    replace_example_docstring,
)
from diffusers.utils.torch_utils import randn_tensor
from diffusers.video_processor import VideoProcessor
from transformers import AutoTokenizer, UMT5EncoderModel

from ..base.context.progress_recorder import ProgressRecorderBase
from ..bench.cuda_bench import test_time_cuda
from ..bench.progress_bar import ProgressBar
from ..common import GlobalValues, InferenceArgs
from ..ops.dynamic_cfg import calc_current_cfg
from ..ops.guss_concrete import concrete_mask
from ..parallel import parallel
from ..teacache.tea_cache import TeaCache
from ..video.video_data import VideoData
from .autoencoder_kl_wan import AutoencoderKLWan
from .flow_match import FlowMatchScheduler
from .transformer_wan import WanTransformer3DModel

XLA_AVAILABLE = False

logger = logging.get_logger(__name__)  # pylint: disable=invalid-name

if is_ftfy_available():
    import ftfy


EXAMPLE_DOC_STRING = """
    Examples:
        ```python
        >>> import torch
        >>> from diffusers.utils import export_to_video
        >>> from diffusers import AutoencoderKLWan, WanPipeline
        >>> from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler

        >>> # Available models: Wan-AI/Wan2.1-T2V-14B-Diffusers, Wan-AI/Wan2.1-T2V-1.3B-Diffusers
        >>> model_id = "Wan-AI/Wan2.1-T2V-14B-Diffusers"
        >>> vae = AutoencoderKLWan.from_pretrained(model_id, subfolder="vae", torch_dtype=torch.float32)
        >>> pipe = WanPipeline.from_pretrained(model_id, vae=vae, torch_dtype=torch.bfloat16)
        >>> flow_shift = 5.0  # 5.0 for 720P, 3.0 for 480P
        >>> pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=flow_shift)
        >>> pipe.to("cuda")

        >>> prompt = "A cat and a dog baking a cake together in a kitchen. The cat is carefully measuring flour, while the dog is stirring the batter with a wooden spoon. The kitchen is cozy, with sunlight streaming through the window."
        >>> negative_prompt = "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, messy background, three legs, many people in the background, walking backwards"

        >>> output = pipe(
        ...     prompt=prompt,
        ...     negative_prompt=negative_prompt,
        ...     height=720,
        ...     width=1280,
        ...     num_frames=81,
        ...     guidance_scale=5.0,
        ... ).frames[0]
        >>> export_to_video(output, "output.mp4", fps=16)
        ```
"""


def basic_clean(text):
    text = ftfy.fix_text(text)
    text = html.unescape(html.unescape(text))
    return text.strip()


def whitespace_clean(text):
    text = re.sub(r"\s+", " ", text)
    text = text.strip()
    return text


def prompt_clean(text):
    text = whitespace_clean(basic_clean(text))
    return text


# offcial diffusers


def retrieve_latents(
    encoder_output: torch.Tensor,
    generator: torch.Generator | None = None,
    sample_mode: str = "sample",
):
    if hasattr(encoder_output, "latent_dist") and sample_mode == "sample":
        return encoder_output.latent_dist.sample(generator)
    elif hasattr(encoder_output, "latent_dist") and sample_mode == "argmax":
        return encoder_output.latent_dist.mode()
    elif hasattr(encoder_output, "latents"):
        return encoder_output.latents
    else:
        raise AttributeError("Could not access latents of provided encoder_output")


def normalize_latents(
    latents: torch.Tensor,
    latents_mean: torch.Tensor,
    latents_std: torch.Tensor,
    scaling_factor: float = 1.0,
) -> torch.Tensor:
    # Normalize latents across the channel dimension [B, C, F, H, W]
    latents_mean = latents_mean.view(1, -1, 1, 1, 1).to(latents.device, latents.dtype)
    latents_std = latents_std.view(1, -1, 1, 1, 1).to(latents.device, latents.dtype)
    latents = (latents - latents_mean) * scaling_factor / latents_std
    return latents


def denormalize_latents(
    latents: torch.Tensor,
    latents_mean: torch.Tensor,
    latents_std: torch.Tensor,
    scaling_factor: float = 1.0,
) -> torch.Tensor:
    # Denormalize latents across the channel dimension [B, C, F, H, W]
    latents_mean = latents_mean.view(1, -1, 1, 1, 1).to(latents.device, latents.dtype)
    latents_std = latents_std.view(1, -1, 1, 1, 1).to(latents.device, latents.dtype)
    latents = latents * latents_std / scaling_factor + latents_mean
    return latents


class WanPipeline(DiffusionPipeline, WanLoraLoaderMixin):
    r"""
    Pipeline for text-to-video generation using Wan.

    This model inherits from [`DiffusionPipeline`]. Check the superclass documentation for the generic methods
    implemented for all pipelines (downloading, saving, running on a particular device, etc.).

    Args:
        tokenizer ([`T5Tokenizer`]):
            Tokenizer from [T5](https://huggingface.co/docs/transformers/en/model_doc/t5#transformers.T5Tokenizer),
            specifically the [google/umt5-xxl](https://huggingface.co/google/umt5-xxl) variant.
        text_encoder ([`T5EncoderModel`]):
            [T5](https://huggingface.co/docs/transformers/en/model_doc/t5#transformers.T5EncoderModel), specifically
            the [google/umt5-xxl](https://huggingface.co/google/umt5-xxl) variant.
        transformer ([`WanTransformer3DModel`]):
            Conditional Transformer to denoise the input latents.
        scheduler ([`UniPCMultistepScheduler`]):
            A scheduler to be used in combination with `transformer` to denoise the encoded image latents.
        vae ([`AutoencoderKLWan`]):
            Variational Auto-Encoder (VAE) Model to encode and decode videos to and from latent representations.
    """

    model_cpu_offload_seq = "text_encoder->transformer->transformer_2->vae"
    _callback_tensor_inputs: ClassVar = [
        "latents",
        "prompt_embeds",
        "negative_prompt_embeds",
    ]
    _optional_components: ClassVar = ["transformer", "transformer_2"]

    def __init__(
        self,
        tokenizer: AutoTokenizer,
        text_encoder: UMT5EncoderModel,
        vae: AutoencoderKLWan,
        scheduler: FlowMatchScheduler,
        transformer: WanTransformer3DModel | None = None,
        transformer_2: WanTransformer3DModel | None = None,
        boundary_ratio: float | None = None,
        expand_timesteps: bool = False,  # Wan2.2 ti2v
    ):
        super().__init__()

        self.register_modules(
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            transformer=transformer,
            scheduler=scheduler,
            transformer_2=transformer_2,
        )
        self.register_to_config(boundary_ratio=boundary_ratio)
        self.register_to_config(expand_timesteps=expand_timesteps)
        self.vae_scale_factor_temporal = (
            self.vae.config.scale_factor_temporal if getattr(self, "vae", None) else 4
        )
        self.vae_scale_factor_spatial = (
            self.vae.config.scale_factor_spatial if getattr(self, "vae", None) else 8
        )
        self.video_processor = VideoProcessor(
            vae_scale_factor=self.vae_scale_factor_spatial
        )

        if TYPE_CHECKING:
            self.transformer = self.transformer

    def _get_t5_prompt_embeds(
        self,
        prompt: str | list[str] | None = None,
        num_videos_per_prompt: int = 1,
        max_sequence_length: int = 226,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        return_mask: bool = True,
    ):
        device = device or self._execution_device
        dtype = dtype or self.text_encoder.dtype

        prompt = [prompt] if isinstance(prompt, str) else prompt
        prompt = [prompt_clean(u) for u in prompt]
        batch_size = len(prompt)

        text_inputs = self.tokenizer(
            prompt,
            padding="max_length",
            max_length=max_sequence_length,
            truncation=True,
            add_special_tokens=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        text_input_ids, mask = text_inputs.input_ids, text_inputs.attention_mask
        seq_lens = mask.gt(0).sum(dim=1).long()

        prompt_embeds = self.text_encoder(
            text_input_ids.to(device), mask.to(device)
        ).last_hidden_state
        prompt_embeds = prompt_embeds.to(dtype=dtype, device=device)
        prompt_embeds = [u[:v] for u, v in zip(prompt_embeds, seq_lens)]
        prompt_embeds = torch.stack(
            [
                torch.cat([u, u.new_zeros(max_sequence_length - u.size(0), u.size(1))])
                for u in prompt_embeds
            ],
            dim=0,
        )

        # duplicate text embeddings for each generation per prompt, using mps friendly method
        _, seq_len, _ = prompt_embeds.shape
        prompt_embeds = prompt_embeds.repeat(1, num_videos_per_prompt, 1)
        prompt_embeds = prompt_embeds.view(
            batch_size * num_videos_per_prompt, seq_len, -1
        )

        if return_mask:
            prompt_attention_mask = text_inputs.attention_mask
            prompt_attention_mask = prompt_attention_mask.bool().to(device)
            prompt_attention_mask = prompt_attention_mask.view(batch_size, -1)
            prompt_attention_mask = prompt_attention_mask.repeat(
                num_videos_per_prompt, 1
            )

            return prompt_embeds, prompt_attention_mask
        else:
            return prompt_embeds

    def encode_prompt(
        self,
        prompt: str | list[str],
        negative_prompt: str | list[str] | None = None,
        do_classifier_free_guidance: bool = True,
        num_videos_per_prompt: int = 1,
        prompt_embeds: torch.Tensor | None = None,
        negative_prompt_embeds: torch.Tensor | None = None,
        max_sequence_length: int = 226,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        r"""
        Encodes the prompt into text encoder hidden states.

        Args:
            prompt (`str` or `List[str]`, *optional*):
                prompt to be encoded
            negative_prompt (`str` or `List[str]`, *optional*):
                The prompt or prompts not to guide the image generation. If not defined, one has to pass
                `negative_prompt_embeds` instead. Ignored when not using guidance (i.e., ignored if `guidance_scale` is
                less than `1`).
            do_classifier_free_guidance (`bool`, *optional*, defaults to `True`):
                Whether to use classifier free guidance or not.
            num_videos_per_prompt (`int`, *optional*, defaults to 1):
                Number of videos that should be generated per prompt. torch device to place the resulting embeddings on
            prompt_embeds (`torch.Tensor`, *optional*):
                Pre-generated text embeddings. Can be used to easily tweak text inputs, *e.g.* prompt weighting. If not
                provided, text embeddings will be generated from `prompt` input argument.
            negative_prompt_embeds (`torch.Tensor`, *optional*):
                Pre-generated negative text embeddings. Can be used to easily tweak text inputs, *e.g.* prompt
                weighting. If not provided, negative_prompt_embeds will be generated from `negative_prompt` input
                argument.
            device: (`torch.device`, *optional*):
                torch device
            dtype: (`torch.dtype`, *optional*):
                torch dtype
        """
        device = device or self._execution_device

        prompt = [prompt] if isinstance(prompt, str) else prompt
        if prompt is not None:
            batch_size = len(prompt)
        else:
            if isinstance(prompt_embeds, (tuple, list)):
                batch_size = prompt_embeds[0].shape[0]
            else:
                batch_size = prompt_embeds.shape[0]

        if prompt_embeds is None:
            prompt_embeds = self._get_t5_prompt_embeds(
                prompt=prompt,
                num_videos_per_prompt=num_videos_per_prompt,
                max_sequence_length=max_sequence_length,
                device=device,
                dtype=dtype,
            )

        if do_classifier_free_guidance and negative_prompt_embeds is None:
            negative_prompt = negative_prompt or ""
            negative_prompt = (
                batch_size * [negative_prompt]
                if isinstance(negative_prompt, str)
                else negative_prompt
            )

            if prompt is not None and type(prompt) is not type(negative_prompt):
                raise TypeError(
                    f"`negative_prompt` should be the same type to `prompt`, but got {type(negative_prompt)} !="
                    f" {type(prompt)}."
                )
            elif batch_size != len(negative_prompt):
                raise ValueError(
                    f"`negative_prompt`: {negative_prompt} has batch size {len(negative_prompt)}, but `prompt`:"
                    f" {prompt} has batch size {batch_size}. Please make sure that passed `negative_prompt` matches"
                    " the batch size of `prompt`."
                )

            negative_prompt_embeds = self._get_t5_prompt_embeds(
                prompt=negative_prompt,
                num_videos_per_prompt=num_videos_per_prompt,
                max_sequence_length=max_sequence_length,
                device=device,
                dtype=dtype,
            )

        return prompt_embeds, negative_prompt_embeds

    def check_inputs(
        self,
        prompt,
        negative_prompt,
        height,
        width,
        prompt_embeds=None,
        negative_prompt_embeds=None,
        callback_on_step_end_tensor_inputs=None,
        guidance_scale_2=None,
        guidance_scale=5.0,
    ):
        if height % 16 != 0 or width % 16 != 0:
            raise ValueError(
                f"`height` and `width` have to be divisible by 16 but are {height} and {width}."
            )

        if callback_on_step_end_tensor_inputs is not None and not all(
            k in self._callback_tensor_inputs
            for k in callback_on_step_end_tensor_inputs
        ):
            raise ValueError(
                f"`callback_on_step_end_tensor_inputs` has to be in {self._callback_tensor_inputs}, but found {[k for k in callback_on_step_end_tensor_inputs if k not in self._callback_tensor_inputs]}"
            )

        if prompt is not None and prompt_embeds is not None:
            raise ValueError(
                f"Cannot forward both `prompt`: {prompt} and `prompt_embeds`: {prompt_embeds}. Please make sure to"
                " only forward one of the two."
            )
        elif negative_prompt is not None and negative_prompt_embeds is not None:
            raise ValueError(
                f"Cannot forward both `negative_prompt`: {negative_prompt} and `negative_prompt_embeds`: {negative_prompt_embeds}. Please make sure to"
                " only forward one of the two."
            )
        elif prompt is None and prompt_embeds is None:
            raise ValueError(
                "Provide either `prompt` or `prompt_embeds`. Cannot leave both `prompt` and `prompt_embeds` undefined."
            )
        elif prompt is not None and (
            not isinstance(prompt, str) and not isinstance(prompt, list)
        ):
            raise ValueError(
                f"`prompt` has to be of type `str` or `list` but is {type(prompt)}"
            )
        elif negative_prompt is not None and (
            not isinstance(negative_prompt, str)
            and not isinstance(negative_prompt, list)
        ):
            raise ValueError(
                f"`negative_prompt` has to be of type `str` or `list` but is {type(negative_prompt)}"
            )

        if self.config.boundary_ratio is None and guidance_scale_2 is not None:
            raise ValueError(
                "`guidance_scale_2` is only supported when the pipeline's `boundary_ratio` is not None."
            )

        # parallel
        if (parallel.cfg_size > 1) and (guidance_scale <= 1):
            raise ValueError(
                "`do_classifier_free_guidance` is not enable, but you set cfg parallel enable"
            )

    def prepare_latents(
        self,
        batch_size: int = 1,
        num_channels_latents: int = 16,
        height: int = 480,
        width: int = 832,
        num_frames: int = 81,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        generator: torch.Generator | list[torch.Generator] | None = None,
        latents: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_latent_frames = (num_frames - 1) // self.vae_scale_factor_temporal + 1
        latent_height = height // self.vae_scale_factor_spatial
        latent_width = width // self.vae_scale_factor_spatial

        shape = (
            batch_size,
            num_channels_latents,
            num_latent_frames,
            latent_height,
            latent_width,
        )
        if isinstance(generator, list) and len(generator) != batch_size:
            raise ValueError(
                f"You have passed a list of generators of length {len(generator)}, but requested an effective batch"
                f" size of {batch_size}. Make sure the batch size matches the length of the generators."
            )

        if latents is None:
            latents = randn_tensor(
                shape, generator=generator, device=device, dtype=dtype
            )
        else:
            latents = latents.to(device=device, dtype=dtype)

        return latents  # latents: noise

    @property
    def guidance_scale(self):
        return self._guidance_scale

    @property
    def do_classifier_free_guidance(self):
        return self._guidance_scale > 1.0

    @property
    def num_timesteps(self):
        return self._num_timesteps

    @property
    def current_timestep(self):
        return self._current_timestep

    @property
    def interrupt(self):
        return self._interrupt

    @property
    def attention_kwargs(self):
        return self._attention_kwargs

    @torch.no_grad()
    @replace_example_docstring(EXAMPLE_DOC_STRING)
    def __call__(
        self,
        prompt: str | list[str] | None = None,
        negative_prompt: str | list[str] | None = None,
        height: int = 480,
        width: int = 832,
        num_frames: int = 81,
        num_inference_steps: int = 50,
        guidance_scale: float = 5.0,
        guidance_scale_2: float | None = None,
        num_videos_per_prompt: int | None = 1,
        generator: torch.Generator | list[torch.Generator] | None = None,
        latents: torch.Tensor | None = None,
        cond_latents: torch.Tensor | None = None,
        cond_masks: torch.Tensor | None = None,
        prompt_embeds: torch.Tensor | None = None,
        negative_prompt_embeds: torch.Tensor | None = None,
        prompt_embeds_mask: torch.Tensor | None = None,
        negative_prompt_embeds_mask: torch.Tensor | None = None,
        output_type: str | None = "np",
        return_dict: bool = True,
        attention_kwargs: dict[str, Any] | None = None,
        callback_on_step_end: Callable[[int, int, dict], None]
        | PipelineCallback
        | MultiPipelineCallbacks
        | None = None,
        callback_on_step_end_tensor_inputs: tuple[str, ...] = ("latents",),
        max_sequence_length: int = 512,
        if_v2v=True,
        strength=1.0,
        enable_attn_mask=False,
        dynamic_cfg=True,
        cfg_step=10,
        enable_dynamic_cfg_space=True,
        teacache_threshold: float = 0.0,
        max_teacache_consecutive_skip=2,
        progress_recorder: ProgressRecorderBase = None,
        **kwargs,
    ):
        r"""
        The call function to the pipeline for generation.

        Args:
            prompt (`str` or `List[str]`, *optional*):
                The prompt or prompts to guide the image generation. If not defined, pass `prompt_embeds` instead.
            negative_prompt (`str` or `List[str]`, *optional*):
                The prompt or prompts to avoid during image generation. If not defined, pass `negative_prompt_embeds`
                instead. Ignored when not using guidance (`guidance_scale` < `1`).
            height (`int`, defaults to `480`):
                The height in pixels of the generated image.
            width (`int`, defaults to `832`):
                The width in pixels of the generated image.
            num_frames (`int`, defaults to `81`):
                The number of frames in the generated video.
            num_inference_steps (`int`, defaults to `50`):
                The number of denoising steps. More denoising steps usually lead to a higher quality image at the
                expense of slower inference.
            guidance_scale (`float`, defaults to `5.0`):
                Guidance scale as defined in [Classifier-Free Diffusion
                Guidance](https://huggingface.co/papers/2207.12598). `guidance_scale` is defined as `w` of equation 2.
                of [Imagen Paper](https://huggingface.co/papers/2205.11487). Guidance scale is enabled by setting
                `guidance_scale > 1`. Higher guidance scale encourages to generate images that are closely linked to
                the text `prompt`, usually at the expense of lower image quality.
            guidance_scale_2 (`float`, *optional*, defaults to `None`):
                Guidance scale for the low-noise stage transformer (`transformer_2`). If `None` and the pipeline's
                `boundary_ratio` is not None, uses the same value as `guidance_scale`. Only used when `transformer_2`
                and the pipeline's `boundary_ratio` are not None.
            num_videos_per_prompt (`int`, *optional*, defaults to 1):
                The number of images to generate per prompt.
            generator (`torch.Generator` or `List[torch.Generator]`, *optional*):
                A [`torch.Generator`](https://pytorch.org/docs/stable/generated/torch.Generator.html) to make
                generation deterministic.
            latents (`torch.Tensor`, *optional*):
                Pre-generated noisy latents sampled from a Gaussian distribution, to be used as inputs for image
                generation. Can be used to tweak the same generation with different prompts. If not provided, a latents
                tensor is generated by sampling using the supplied random `generator`.
            prompt_embeds (`torch.Tensor`, *optional*):
                Pre-generated text embeddings. Can be used to easily tweak text inputs (prompt weighting). If not
                provided, text embeddings are generated from the `prompt` input argument.
            output_type (`str`, *optional*, defaults to `"np"`):
                The output format of the generated image. Choose between `PIL.Image` or `np.array`.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether or not to return a [`WanPipelineOutput`] instead of a plain tuple.
            attention_kwargs (`dict`, *optional*):
                A kwargs dictionary that if specified is passed along to the `AttentionProcessor` as defined under
                `self.processor` in
                [diffusers.models.attention_processor](https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/attention_processor.py).
            callback_on_step_end (`Callable`, `PipelineCallback`, `MultiPipelineCallbacks`, *optional*):
                A function or a subclass of `PipelineCallback` or `MultiPipelineCallbacks` that is called at the end of
                each denoising step during the inference. with the following arguments: `callback_on_step_end(self:
                DiffusionPipeline, step: int, timestep: int, callback_kwargs: Dict)`. `callback_kwargs` will include a
                list of all tensors as specified by `callback_on_step_end_tensor_inputs`.
            callback_on_step_end_tensor_inputs (`List`, *optional*):
                The list of tensor inputs for the `callback_on_step_end` function. The tensors specified in the list
                will be passed as `callback_kwargs` argument. You will only be able to include variables listed in the
                `._callback_tensor_inputs` attribute of your pipeline class.
            max_sequence_length (`int`, defaults to `512`):
                The maximum sequence length of the text encoder. If the prompt is longer than this, it will be
                truncated. If the prompt is shorter, it will be padded to this length.

        Examples:

        Returns:
            [`~WanPipelineOutput`] or `tuple`:
                If `return_dict` is `True`, [`WanPipelineOutput`] is returned, otherwise a `tuple` is returned where
                the first element is a list with the generated images and the second element is a list of `bool`s
                indicating whether the corresponding generated image contains "not-safe-for-work" (nsfw) content.
        """
        if isinstance(guidance_scale, (tuple, list)):
            guidance_scale_min, guidance_scale_max = guidance_scale
        else:
            guidance_scale_min, guidance_scale_max = 1.0, guidance_scale
        guidance_scale = guidance_scale_max

        if isinstance(prompt_embeds, (tuple, list)) and len(prompt_embeds) == 2:
            prompt_embeds, prompt_attention_mask = prompt_embeds

        if (
            isinstance(negative_prompt_embeds, (tuple, list))
            and len(negative_prompt_embeds) == 2
        ):
            negative_prompt_embeds, negative_prompt_attention_mask = (
                negative_prompt_embeds
            )

        if isinstance(callback_on_step_end, (PipelineCallback, MultiPipelineCallbacks)):
            callback_on_step_end_tensor_inputs = callback_on_step_end.tensor_inputs

        # 1. Check inputs. Raise error if not correct
        self.check_inputs(
            prompt,
            negative_prompt,
            height,
            width,
            prompt_embeds,
            negative_prompt_embeds,
            callback_on_step_end_tensor_inputs,
            guidance_scale_2,
            guidance_scale,
        )

        if num_frames % self.vae_scale_factor_temporal != 1:
            logger.warning(
                f"`num_frames - 1` has to be divisible by {self.vae_scale_factor_temporal}. Rounding to the nearest number."
            )
            num_frames = (
                num_frames
                // self.vae_scale_factor_temporal
                * self.vae_scale_factor_temporal
                + 1
            )
        num_frames = max(num_frames, 1)

        if self.config.boundary_ratio is not None and guidance_scale_2 is None:
            guidance_scale_2 = guidance_scale

        self._guidance_scale = guidance_scale
        self._guidance_scale_2 = guidance_scale_2
        self._attention_kwargs = attention_kwargs
        self._current_timestep = None
        self._interrupt = False

        # device = self._execution_device
        if cond_latents is not None:
            device = cond_latents.device
        else:
            device = self._execution_device

        # 2. Define call parameters
        if prompt is not None and isinstance(prompt, str):
            batch_size = 1
        elif prompt is not None and isinstance(prompt, list):
            batch_size = len(prompt)
        else:
            if isinstance(prompt_embeds, (tuple, list)):
                batch_size = prompt_embeds[0].shape[0]
            else:
                batch_size = prompt_embeds.shape[0]

        # 3. Encode input prompt
        prompt_embeds, negative_prompt_embeds = self.encode_prompt(
            prompt=prompt,
            negative_prompt=negative_prompt,
            do_classifier_free_guidance=self.do_classifier_free_guidance,
            num_videos_per_prompt=num_videos_per_prompt,
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
            max_sequence_length=max_sequence_length,
            device=device,
        )

        transformer_dtype = (
            self.transformer.dtype
            if self.transformer is not None
            else self.transformer_2.dtype
        )
        prompt_embeds = prompt_embeds.to(transformer_dtype)
        if prompt_embeds_mask is not None:
            prompt_embeds_mask = prompt_embeds_mask.to(transformer_dtype)
        if negative_prompt_embeds is not None:
            negative_prompt_embeds = negative_prompt_embeds.to(transformer_dtype)
        if negative_prompt_embeds_mask is not None:
            negative_prompt_embeds_mask = negative_prompt_embeds_mask.to(
                transformer_dtype
            )

        # 4. Prepare timesteps
        self.scheduler.set_timesteps(num_inference_steps, shift=7)  # orig=5.0
        timesteps = self.scheduler.timesteps

        # 5. Prepare latent variables
        # num_channels_latents = (
        #    self.transformer.config.in_channels
        #    if self.transformer is not None
        #    else self.transformer_2.config.in_channels
        # )
        num_channels_latents = self.vae.config.z_dim
        latents = self.prepare_latents(
            batch_size * num_videos_per_prompt,
            num_channels_latents,
            height,
            width,
            num_frames,
            torch.float32,
            device,
            generator,
            latents,
        )

        if if_v2v:
            timesteps, num_inference_steps = self.scheduler.get_timesteps(
                num_inference_steps, timesteps, strength
            )

            latent_timestep = timesteps[:1].to(device)
            # latents = self.scheduler.add_noise(cond_latents, latents, latent_timestep)
            latents = self.scheduler.add_noise(
                cond_latents,  # set each-batch mean=0, std=1
                latents,
                latent_timestep,
            )
            latents = latents.to(device)

        # 6. Denoising loop
        num_warmup_steps = len(timesteps) - num_inference_steps
        self._num_timesteps = len(timesteps)

        cond_values = torch.cat([cond_latents, cond_masks], dim=1).to(transformer_dtype)

        # chunk for sp
        _, c1, _, latent_height, latent_width = latents.shape
        b, c2, f, h, w = cond_values.shape
        rotary_emb = self.transformer.rope(None, (b, c1 + c2, f, h, w))

        if dynamic_cfg and enable_dynamic_cfg_space:
            # generate guss mask for mask-video latent
            import torch.distributed as dist

            if dist.get_rank() == 0:
                # only gen in world-rank==0 to avoid guss random influence
                cond_masks_merge = torch.where(
                    cond_masks.sum(dim=1, keepdim=True) > 0, 1.0, 0.0
                ).to(dtype=cond_masks.dtype, device=cond_masks.device)
                guss_cond_value = (
                    concrete_mask(cond_masks_merge.movedim(1, 2), ksize=3)
                    .movedim(1, 2)
                    .contiguous()
                )
                if dist.get_world_size() > 1:
                    dist.broadcast_object_list(
                        [guss_cond_value.shape, guss_cond_value.dtype],
                        src=0,
                        device=cond_masks.device,
                    )

            if dist.get_world_size() > 1:
                if dist.get_rank() != 0:
                    desc = [None, None]
                    dist.broadcast_object_list(
                        desc,
                        src=0,
                        device=cond_masks.device,
                    )
                    guss_cond_value_shape, guss_cond_value_dtype = desc
                    guss_cond_value = torch.empty(
                        size=guss_cond_value_shape,
                        dtype=guss_cond_value_dtype,
                        device=cond_masks.device,
                    ).contiguous()
                dist.broadcast(guss_cond_value, src=0)
        else:
            guss_cond_value = None

        cond_values = self.transformer.sequence_latent(cond_values)
        if guss_cond_value is not None:
            guss_cond_value = self.transformer.sequence_latent(guss_cond_value)

        latents = self.transformer.sequence_latent(latents.to(cond_values.dtype))
        if parallel.sp_size > 1:
            cond_values = parallel.split(cond_values)
            latents = parallel.split(latents)
            rotary_emb = (
                parallel.split(rotary_emb[0]),
                parallel.split(rotary_emb[1]),
            )
            if guss_cond_value is not None:
                guss_cond_value = parallel.split(guss_cond_value)

        if prompt_embeds_mask is not None and enable_attn_mask:
            cross_attn_mask = (
                ((1 - prompt_embeds_mask.to(torch.uint8)) * -10000.0)
                .unsqueeze(1)
                .to(prompt_embeds.dtype)
            )  # (B,1,S_K)
        else:
            cross_attn_mask = None

        if negative_prompt_embeds_mask is not None and enable_attn_mask:
            negative_cross_attn_mask = (
                ((1 - negative_prompt_embeds_mask.to(torch.uint8)) * -10000.0)
                .unsqueeze(1)
                .to(prompt_embeds.dtype)
            )  # (B,1,S_K)
        else:
            negative_cross_attn_mask = None

        self.transformer = self.transformer

        self.teacaches = [
            TeaCache(
                min_skip_step=1,
                max_skip_step=len(timesteps) - 2,
                threshold=teacache_threshold,
                model_keys=self.transformer.addition_config.get("teacache_key"),
                max_consecutive_skip=max_teacache_consecutive_skip,
            )
            for _ in range(2)
        ]

        with ProgressBar(
            total=len(timesteps), rich_progress=GlobalValues.rich_progress
        ) as progress_bar:
            for i, t in enumerate(timesteps):
                if self.interrupt:
                    continue

                self._current_timestep = t
                current_step_do_cfg, current_step_guidance_scale = calc_current_cfg(
                    max_cfg=guidance_scale_max,
                    current_step=i,
                    max_step=cfg_step if cfg_step > 0 else len(timesteps),
                    min_cfg=guidance_scale_min,
                    dynamic_cfg=dynamic_cfg,
                    do_space=enable_dynamic_cfg_space,
                    guss_tensor=guss_cond_value,
                )  # add dynamic cfg

                latents = latents.to(cond_values.dtype)
                latent_model_input = torch.cat([latents, cond_values], dim=2).to(
                    transformer_dtype
                )

                timestep = t.to(dtype=transformer_dtype, device=device).expand(
                    latents.shape[0]
                )

                if current_step_do_cfg:
                    text_embeddings = (prompt_embeds, negative_prompt_embeds)
                    cross_attn_masks = (
                        cross_attn_mask,
                        negative_cross_attn_mask,
                    )

                    if parallel.cfg_size > 1:
                        pred = self.transformer(
                            hidden_states=latent_model_input,
                            timestep=timestep,
                            encoder_hidden_states=text_embeddings[parallel.cfg_rank],
                            attention_kwargs=attention_kwargs,
                            return_dict=False,
                            rotary_emb=rotary_emb,
                            encoder_hidden_states_mask=cross_attn_masks[
                                parallel.cfg_rank
                            ],
                            time_stemp_index=i,
                            teacache=self.teacaches[parallel.cfg_rank],
                        )[0]

                        noise_pred, noise_uncond = parallel.gather_cfg(pred)
                        pred = None
                    else:
                        preds = []
                        for m in range(len(text_embeddings)):
                            preds.append(
                                self.transformer(
                                    hidden_states=latent_model_input,
                                    timestep=timestep,
                                    encoder_hidden_states=text_embeddings[m],
                                    attention_kwargs=attention_kwargs,
                                    return_dict=False,
                                    rotary_emb=rotary_emb,
                                    encoder_hidden_states_mask=cross_attn_masks[m],
                                    time_stemp_index=i,
                                    teacache=self.teacaches[m],
                                )[0]
                            )
                        noise_pred, noise_uncond = preds
                        preds = None

                    noise_pred = noise_pred.float()
                    noise_uncond = noise_uncond.float()
                    noise_pred = noise_uncond + current_step_guidance_scale * (
                        noise_pred - noise_uncond
                    )
                    noise_uncond = None
                else:
                    noise_pred = self.transformer(
                        hidden_states=latent_model_input,
                        timestep=timestep,
                        encoder_hidden_states=prompt_embeds,
                        attention_kwargs=attention_kwargs,
                        return_dict=False,
                        rotary_emb=rotary_emb,
                        encoder_hidden_states_mask=cross_attn_mask,
                        time_stemp_index=i,
                        teacache=self.teacaches[parallel.cfg_rank],
                    )[0]
                    noise_pred = noise_pred.float()

                latents = self.scheduler.step(noise_pred, t, latents)

                if callback_on_step_end is not None:
                    callback_kwargs = {}
                    for k in callback_on_step_end_tensor_inputs:
                        callback_kwargs[k] = locals()[k]
                    callback_outputs = callback_on_step_end(self, i, t, callback_kwargs)

                    latents = callback_outputs.pop("latents", latents)
                    prompt_embeds = callback_outputs.pop("prompt_embeds", prompt_embeds)
                    negative_prompt_embeds = callback_outputs.pop(
                        "negative_prompt_embeds", negative_prompt_embeds
                    )

                if i == len(timesteps) - 1 or (i + 1) > num_warmup_steps:
                    progress_bar.update()
                    if progress_recorder is not None:
                        progress_recorder.set_pos_transformer_block(step_index=i)
                    if InferenceArgs.profiling_handle is not None:
                        InferenceArgs.profiling_handle.step()

        if self.teacaches:
            for teacache in self.teacaches:
                teacache.clear_cache()

            print(
                f"teacache speedup x{self.teacaches[parallel.cfg_rank].current_speedup_rate():.2f}"
            )

        # gather sp
        if parallel.sp_size > 1:
            latents = parallel.gather(latents)

        latents = self.transformer.unsequence_latent(
            latents, latent_width=latent_width, latent_height=latent_height
        )

        self._current_timestep = None

        if output_type != "latent":
            latents_mean = (
                torch.tensor(self.vae.config.latents_mean)
                .view(1, self.vae.config.z_dim, 1, 1, 1)
                .to(latents.device, latents.dtype)
            )
            latents_std = 1.0 / torch.tensor(self.vae.config.latents_std).view(
                1, self.vae.config.z_dim, 1, 1, 1
            ).to(latents.device, latents.dtype)
            latents = latents / latents_std + latents_mean
            latents = latents.to(self.vae.dtype)
            video = self.vae.decode(latents, return_dict=False)[0]
            video = self.video_processor.postprocess_video(
                video, output_type=output_type
            )
        else:
            video = latents

        # Offload all models
        self.maybe_free_model_hooks()

        if not return_dict:
            return (video,)

        return WanPipelineOutput(frames=video)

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
    def vae_decode(
        self,
        latents: torch.Tensor,
        cpu_offload: bool | None = None,
    ) -> torch.Tensor:
        return super().vae_decode(latents=latents, cpu_offload=cpu_offload)
