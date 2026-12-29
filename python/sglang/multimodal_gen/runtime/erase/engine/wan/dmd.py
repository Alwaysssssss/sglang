# SPDX-License-Identifier: Apache-2.0
"""Single-GPU, four-step Wan 2.2 TI2V eraser. No training framework dependency."""

import html
import re
from pathlib import Path

import ftfy
import torch
import torch.nn.functional as F


def pack_mask(mask, latent_shape):
    """CTHW -> B,4,T',H',W'. The causal VAE consumes the first frame alone."""
    batch, channels, frames, height, width = latent_shape
    if (batch, channels) != (1, 48) or mask.shape[:2] != (1, 4 * frames - 3):
        raise ValueError(f"Cannot pack mask {mask.shape} for latent {latent_shape}")
    mask = F.interpolate(
        mask.movedim(0, 1).float(), (height, width), mode="nearest-exact"
    )
    first = mask[:1].expand(1, 4, height, width)
    rest = mask[1:].reshape(frames - 1, 4, height, width)
    return torch.cat((first, rest)).movedim(0, 1).unsqueeze(0)


def flow_sigmas():
    # The training recipe uses shift=5 and an explicit zero Euler endpoint.
    sigma = torch.linspace(1, 0, 5, dtype=torch.float32)
    return 5 * sigma / (1 + 4 * sigma)


def load_generator(checkpoint):
    from accelerate import init_empty_weights
    from diffusers import WanTransformer3DModel
    from safetensors import safe_open

    # Initialize the non-persistent RoPE buffers on CPU, only weights on meta.
    with init_empty_weights(include_buffers=False):
        model = WanTransformer3DModel(
            num_attention_heads=24,
            ffn_dim=14336,
            num_layers=30,
            in_channels=100,
            out_channels=48,
        )
    with safe_open(str(checkpoint), framework="pt", device="cpu") as weights:
        state = {
            key: weights.get_tensor(key).to(torch.bfloat16)
            for key in weights.offset_keys()
        }
    model.load_state_dict(state, strict=True, assign=True)
    # The reference multiplies Q/K and the frequency tables in FP64 before
    # rounding the result back to BF16. Promote through the table operands.
    model.rope.double()
    return model.eval().requires_grad_(False)


class WanDMD:
    def __init__(self, weights, checkpoint, device="cuda"):
        from diffusers import AutoencoderKLWan
        from transformers import AutoTokenizer, UMT5EncoderModel

        self.device = torch.device(device)
        self.transformer = load_generator(checkpoint).to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(
            Path(weights) / "tokenizer", local_files_only=True
        )
        self.text_encoder = (
            UMT5EncoderModel.from_pretrained(
                weights,
                subfolder="text_encoder",
                dtype=torch.bfloat16,
                local_files_only=True,
            )
            .eval()
            .requires_grad_(False)
            .to(self.device)
        )
        self.vae = (
            AutoencoderKLWan.from_pretrained(
                weights,
                subfolder="vae",
                torch_dtype=torch.float32,
                local_files_only=True,
            )
            .eval()
            .requires_grad_(False)
            .to(self.device)
        )
        self.mean, self.std = (
            torch.tensor(values, device=self.device, dtype=torch.float32).view(
                1, 48, 1, 1, 1
            )
            for values in (self.vae.config.latents_mean, self.vae.config.latents_std)
        )
        sigmas = flow_sigmas()
        self.timesteps = (sigmas[:-1] * 1000).to(self.device, torch.bfloat16)
        self.deltas = sigmas.diff().to(self.device)

    def encode_prompt(self, prompt):
        clean = html.unescape(html.unescape(ftfy.fix_text(prompt)))
        tokens = self.tokenizer(
            [re.sub(r"\s+", " ", clean).strip()],
            padding="max_length",
            max_length=512,
            truncation=True,
            return_tensors="pt",
        ).to(self.device)
        mask = tokens.attention_mask
        embeddings = self.text_encoder(tokens.input_ids, mask).last_hidden_state
        return embeddings.masked_fill(mask.unsqueeze(-1) == 0, 0)

    @torch.no_grad()
    def __call__(self, prompt, masked_video, mask, seed, progress=None):
        """Accept normalized CTHW video and a binary 1THW mask, return uint8 TCHW."""
        if (
            masked_video.ndim != 4
            or masked_video.shape[0] != 3
            or mask.shape != (1, *masked_video.shape[1:])
            or masked_video.shape[1] % 4 != 1
            or any(size % 32 for size in masked_video.shape[2:])
        ):
            raise ValueError(
                f"Invalid DMD clip {masked_video.shape}, mask {mask.shape}"
            )

        if progress is not None:
            progress.set_num_inference(len(self.timesteps))
        context = self.encode_prompt(prompt)
        if progress is not None:
            progress.set_pos_t5()
        video = masked_video.unsqueeze(0).to(self.device, torch.float32)
        posterior = self.vae.encode(video).latent_dist.mode()
        condition = ((posterior - self.mean) / self.std).to(torch.bfloat16)
        packed = pack_mask(mask.to(self.device), condition.shape).to(torch.bfloat16)
        latent = torch.randn(
            condition.shape,
            generator=torch.Generator(device=self.device).manual_seed(seed),
            dtype=torch.bfloat16,
            device=self.device,
        )
        if progress is not None:
            progress.set_pos_vae_encode()

        for i, (timestep, delta) in enumerate(zip(self.timesteps, self.deltas)):
            flow = self.transformer(
                hidden_states=torch.cat((latent, condition, packed), dim=1),
                timestep=timestep.expand(1),
                encoder_hidden_states=context,
                return_dict=False,
            )[0]
            latent = (latent.float() + delta * flow.float()).to(torch.bfloat16)
            if progress is not None:
                progress.set_pos_transformer_block(i)

        result = self.vae.decode(
            latent.float() * self.std + self.mean, return_dict=False
        )[0]
        if not torch.isfinite(result).all():
            raise ValueError("Non-finite pixels in DMD output")
        pixels = (result[0].movedim(0, 1) + 1).div_(2).clamp_(0, 1)
        return pixels.mul_(255).round_().to(torch.uint8)
