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

import json
import math
import os
from contextlib import ExitStack
from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.loaders import FromOriginalModelMixin, PeftAdapterMixin
from diffusers.utils import USE_PEFT_BACKEND, deprecate, logging, scale_lora_layers, unscale_lora_layers
from diffusers.models.attention import AttentionMixin, AttentionModuleMixin, FeedForward
from diffusers.models.attention_dispatch import dispatch_attention_fn
from diffusers.models.cache_utils import CacheMixin
from diffusers.models.embeddings import PixArtAlphaTextProjection, TimestepEmbedding, Timesteps, get_1d_rotary_pos_embed
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.models.modeling_utils import ModelMixin
from diffusers.models.normalization import FP32LayerNorm

from sglang.multimodal_gen.runtime.utils.layerwise_offload import OffloadableDiTMixin


logger = logging.get_logger(__name__)  # pylint: disable=invalid-name


def _apply_rotary_eager(x, freqs_cos, freqs_sin):
    x1, x2 = x.unflatten(-1, (-1, 2)).unbind(-1)
    cos = freqs_cos[..., 0::2]
    sin = freqs_sin[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out


def _apply_rotary_qk(query, key, cos, sin):
    if (
        query.is_cuda
        and torch.version.cuda is not None
        and not torch.is_grad_enabled()
        and torch.cuda.get_device_capability(query.device)[0] >= 8
        and query.dtype == key.dtype == torch.bfloat16
        and cos.dtype == sin.dtype
        and cos.dtype in (torch.float32, torch.bfloat16)
        and query.device == key.device == cos.device == sin.device
        and query.ndim == 4
        and query.shape == key.shape
        and query.shape[0] <= 65535
        and query.shape[-1] == 128
        and cos.shape == sin.shape == (1, query.shape[1], 1, 128)
        and query.numel() > 0
        and all(t.is_contiguous() for t in (query, key, cos, sin))
    ):
        from .rotary_kernel import apply_rotary_qk

        return apply_rotary_qk(query, key, cos, sin)
    return _apply_rotary_eager(query, cos, sin), _apply_rotary_eager(key, cos, sin)


def _can_fuse_per_frame(x, scale):
    return (
        x.is_cuda and torch.version.cuda is not None and not torch.is_grad_enabled()
        and x.ndim == 4 and x.is_contiguous() and x.numel() > 0
        and x.shape[0] * x.shape[1] <= 65535
        and scale.shape == (*x.shape[:2], 1, x.shape[-1])
        and scale.dtype == torch.float32 and scale.device == x.device and scale.stride(-1) == 1
        and torch.cuda.get_device_capability(x.device)[0] >= 8
    )


def _modulate(normalized, scale, shift, output_dtype):
    if (
        output_dtype == torch.bfloat16 and normalized.dtype == torch.float32
        and _can_fuse_per_frame(normalized, scale)
        and shift.shape == scale.shape and shift.dtype == scale.dtype
        and shift.device == scale.device and shift.stride(-1) == 1
    ):
        from .framewise_kernel import framewise_affine

        return framewise_affine(normalized, scale, shift, modulation=True)
    return (normalized * (1 + scale) + shift).to(output_dtype)


def _gated_residual(residual, update, gate, *, cast_update=False):
    if (
        residual.dtype == update.dtype == torch.bfloat16
        and _can_fuse_per_frame(update, gate) and residual.is_contiguous()
        and residual.shape == update.shape and residual.device == update.device
    ):
        from .framewise_kernel import framewise_affine

        return framewise_affine(update, gate, residual, modulation=False)
    if cast_update:
        update = update.float()
    return (residual.float() + update * gate).to(residual.dtype)


def _adjacent_qkv(tensors):
    """View Q/K/V parameters already adjacent in the current offload allocation."""
    first, *tail = tensors
    if not first.is_contiguous():
        return None
    storage = first.untyped_storage().data_ptr()
    for index, part in enumerate(tail, 1):
        if (part.shape != first.shape or part.dtype != first.dtype or not part.is_contiguous()
                or part.untyped_storage().data_ptr() != storage
                or part.storage_offset() != first.storage_offset() + index * first.numel()):
            return None
    return first.as_strided((3 * first.shape[0], *first.shape[1:]), first.stride())


def _identical_tail(key, value):
    # Bitwise comparison across the batch, heads and channels. A shared
    # suffix can only be folded if both its K and V are identical.
    if not key.shape[1] or key.dtype != torch.bfloat16 or value.dtype != key.dtype:
        return 0
    identical = torch.ones(key.shape[1], device=key.device, dtype=torch.bool)
    for tensor in (key, value):
        bits = tensor.view(torch.int16)
        identical &= (bits == bits[:, -1:]).all(dim=(0, 2, 3))
    different = (~identical).nonzero().flatten()
    return key.shape[1] - (different[-1].item() + 1 if different.numel() else 0)


def _cross_kv(attn, context, text_cache=None, fold_padding=False):
    image_key = image_value = None
    if attn.add_k_proj is not None:
        # The model uses 512 text tokens following its image tokens.
        image_length = context.shape[1] - 512
        image, context = context[:, :image_length], context[:, image_length:]
        if attn.fused_projections:
            image_key, image_value = attn.to_added_kv(image).chunk(2, dim=-1)
        else:
            image_key, image_value = attn.add_k_proj(image), attn.add_v_proj(image)
        image_key = attn.norm_added_k(image_key).unflatten(2, (attn.heads, -1))
        image_value = image_value.unflatten(2, (attn.heads, -1))
    bias = None
    if text_cache is not None and attn in text_cache:
        key, value, bias = text_cache[attn]
    else:
        if attn.fused_projections:
            key, value = attn.to_kv(context).chunk(2, dim=-1)
        else:
            key, value = attn.to_k(context), attn.to_v(context)
        key = attn.norm_k(key).unflatten(2, (attn.heads, -1))
        value = value.unflatten(2, (attn.heads, -1))
        repeat = _identical_tail(key, value) if fold_padding else 0
        if repeat > 1:
            length = key.shape[1] - repeat + 1
            key = key[:, :length].clone(memory_format=torch.contiguous_format)
            value = value[:, :length].clone(memory_format=torch.contiguous_format)
            bias = key.new_zeros((1, 1, 1, length))
            bias[..., -1] = math.log(repeat)
        if text_cache is not None:
            text_cache[attn] = key, value, bias
    result = (key, value, image_key, image_value)
    return result if bias is None else (*result, bias)


class WanAttnProcessor:
    _attention_backend = None
    # (SparseConfig, layer, shared state) on the self-attention of a sparse block, set by
    # WanTransformer3DModel.enable_sparse_attention; None = dense.
    sparse = None

    def __init__(self):
        if not hasattr(F, "scaled_dot_product_attention"):
            raise ImportError(
                "WanAttnProcessor requires PyTorch 2.0. To use it, please upgrade PyTorch to version 2.0 or higher."
            )

    def __call__(
        self,
        attn: "WanAttention",
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        projected_kv=None,
    ) -> torch.Tensor:
        key_img = value_img = None
        text_bias = None
        packed_qkv = False
        if encoder_hidden_states is None:
            if (self.sparse is not None and self.sparse[2].get("batch_opt")
                    and os.environ.get("SGLANG_WAN21_VSR_PACKED_QKV") == "1"
                    and all(type(p) is nn.Linear and p.bias is not None and not p._forward_hooks
                            and not p._forward_pre_hooks for p in (attn.to_q, attn.to_k, attn.to_v))):
                layers = (attn.to_q, attn.to_k, attn.to_v)
                weight = _adjacent_qkv([p.weight for p in layers])
                bias = _adjacent_qkv([p.bias for p in layers])
                packed_qkv = weight is not None and bias is not None
            if packed_qkv:
                query, key, value = F.linear(hidden_states, weight, bias).chunk(3, -1)
                value = value.contiguous()
            elif attn.fused_projections:
                query, key, value = attn.to_qkv(hidden_states).chunk(3, dim=-1)
            else:
                query = attn.to_q(hidden_states)
                key, value = attn.to_k(hidden_states), attn.to_v(hidden_states)
            key = attn.norm_k(key).unflatten(2, (attn.heads, -1))
            value = value.unflatten(2, (attn.heads, -1))
        else:
            query = attn.to_q(hidden_states)
            if projected_kv is None:
                projected_kv = _cross_kv(attn, encoder_hidden_states)
            key, value, key_img, value_img = projected_kv[:4]
            if len(projected_kv) == 5:
                text_bias = projected_kv[4]
        query = attn.norm_q(query).unflatten(2, (attn.heads, -1))

        packed_sta = False
        if (self.sparse is not None and rotary_emb is not None and encoder_hidden_states is None
                and attention_mask is None and os.environ.get("SGLANG_WAN21_VSR_STA_ROPE") == "1"):
            cfg, layer, state = self.sparse
            packed_sta = (state.get("batch_opt") and cfg.mode == "sta" and cfg.layer_kind(layer) == "local"
                          and query.shape == key.shape == (1, 129600, 40, 128)
                          and query.dtype == key.dtype == torch.bfloat16 and query.is_cuda
                          and torch.cuda.get_device_capability(query.device) == (8, 9)
                          and all(t.is_contiguous() for t in (query, key, *rotary_emb))
                          and all(t.shape == (1, 129600, 1, 128) and t.device == query.device
                                  and t.dtype in (torch.bfloat16, torch.float32) for t in rotary_emb))
        if rotary_emb is not None and not packed_sta:
            query, key = _apply_rotary_qk(query, key, *rotary_emb)

        # I2V task
        hidden_states_img = None
        if key_img is not None:
            hidden_states_img = dispatch_attention_fn(
                query,
                key_img,
                value_img,
                attn_mask=None,
                dropout_p=0.0,
                is_causal=False,
                backend=self._attention_backend,
            )
            hidden_states_img = hidden_states_img.flatten(2, 3)
            hidden_states_img = hidden_states_img.type_as(query)

        cached = None
        is_self = encoder_hidden_states is None and attention_mask is None and rotary_emb is not None
        if packed_sta and is_self:
            from .sparse_attn import sta_attention
            cached = sta_attention(query, key, value, state["grid"], cfg, batch_opt=True, rotary_emb=rotary_emb)
        elif is_self and self.sparse is not None:
            # Sparse self-attention uses the model recipe and current token grid.
            from .sparse_attn import self_attention as sparse_self_attention
            cfg, layer, state = self.sparse
            cached = sparse_self_attention(query, key, value, cfg, layer, state)
        elif is_self:
            if self._attention_backend is None:
                # dense self-attention: FA3 on H100 (wan21/flash_ops.py), else dispatch (SDPA)
                from . import flash_ops
                o = flash_ops.attention(*(x.transpose(1, 2) for x in (query, key, value)))
                cached = None if o is None else o.transpose(1, 2)
        if text_bias is not None:
            cached = F.scaled_dot_product_attention(
                query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2), attn_mask=text_bias
            ).transpose(1, 2)
        hidden_states = cached if cached is not None else dispatch_attention_fn(
            query,
            key,
            value,
            attn_mask=attention_mask,
            dropout_p=0.0,
            is_causal=False,
            backend=self._attention_backend,
        )
        hidden_states = hidden_states.flatten(2, 3)
        hidden_states = hidden_states.type_as(query)

        if hidden_states_img is not None:
            hidden_states = hidden_states + hidden_states_img

        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)
        return hidden_states


class WanAttnProcessor2_0:
    def __new__(cls, *args, **kwargs):
        deprecation_message = (
            "The WanAttnProcessor2_0 class is deprecated and will be removed in a future version. "
            "Please use WanAttnProcessor instead. "
        )
        deprecate("WanAttnProcessor2_0", "1.0.0", deprecation_message, standard_warn=False)
        return WanAttnProcessor(*args, **kwargs)


class WanAttention(torch.nn.Module, AttentionModuleMixin):
    _default_processor_cls = WanAttnProcessor
    _available_processors = [WanAttnProcessor]

    def __init__(
        self,
        dim: int,
        heads: int = 8,
        dim_head: int = 64,
        eps: float = 1e-5,
        dropout: float = 0.0,
        added_kv_proj_dim: Optional[int] = None,
        cross_attention_dim_head: Optional[int] = None,
        processor=None,
        is_cross_attention=None,
    ):
        super().__init__()

        self.inner_dim = dim_head * heads
        self.heads = heads
        self.added_kv_proj_dim = added_kv_proj_dim
        self.cross_attention_dim_head = cross_attention_dim_head
        self.kv_inner_dim = self.inner_dim if cross_attention_dim_head is None else cross_attention_dim_head * heads

        self.to_q = torch.nn.Linear(dim, self.inner_dim, bias=True)
        self.to_k = torch.nn.Linear(dim, self.kv_inner_dim, bias=True)
        self.to_v = torch.nn.Linear(dim, self.kv_inner_dim, bias=True)
        self.to_out = torch.nn.ModuleList(
            [
                torch.nn.Linear(self.inner_dim, dim, bias=True),
                torch.nn.Dropout(dropout),
            ]
        )
        self.norm_q = torch.nn.RMSNorm(dim_head * heads, eps=eps, elementwise_affine=True)
        self.norm_k = torch.nn.RMSNorm(dim_head * heads, eps=eps, elementwise_affine=True)

        self.add_k_proj = self.add_v_proj = None
        if added_kv_proj_dim is not None:
            self.add_k_proj = torch.nn.Linear(added_kv_proj_dim, self.inner_dim, bias=True)
            self.add_v_proj = torch.nn.Linear(added_kv_proj_dim, self.inner_dim, bias=True)
            self.norm_added_k = torch.nn.RMSNorm(dim_head * heads, eps=eps)

        self.is_cross_attention = cross_attention_dim_head is not None

        self.set_processor(processor)

    def fuse_projections(self):
        if getattr(self, "fused_projections", False):
            return

        if self.cross_attention_dim_head is None:
            concatenated_weights = torch.cat([self.to_q.weight.data, self.to_k.weight.data, self.to_v.weight.data])
            concatenated_bias = torch.cat([self.to_q.bias.data, self.to_k.bias.data, self.to_v.bias.data])
            out_features, in_features = concatenated_weights.shape
            with torch.device("meta"):
                self.to_qkv = nn.Linear(in_features, out_features, bias=True)
            self.to_qkv.load_state_dict(
                {"weight": concatenated_weights, "bias": concatenated_bias}, strict=True, assign=True
            )
        else:
            concatenated_weights = torch.cat([self.to_k.weight.data, self.to_v.weight.data])
            concatenated_bias = torch.cat([self.to_k.bias.data, self.to_v.bias.data])
            out_features, in_features = concatenated_weights.shape
            with torch.device("meta"):
                self.to_kv = nn.Linear(in_features, out_features, bias=True)
            self.to_kv.load_state_dict(
                {"weight": concatenated_weights, "bias": concatenated_bias}, strict=True, assign=True
            )

        if self.added_kv_proj_dim is not None:
            concatenated_weights = torch.cat([self.add_k_proj.weight.data, self.add_v_proj.weight.data])
            concatenated_bias = torch.cat([self.add_k_proj.bias.data, self.add_v_proj.bias.data])
            out_features, in_features = concatenated_weights.shape
            with torch.device("meta"):
                self.to_added_kv = nn.Linear(in_features, out_features, bias=True)
            self.to_added_kv.load_state_dict(
                {"weight": concatenated_weights, "bias": concatenated_bias}, strict=True, assign=True
            )

        self.fused_projections = True

    @torch.no_grad()
    def unfuse_projections(self):
        if not getattr(self, "fused_projections", False):
            return

        if hasattr(self, "to_qkv"):
            delattr(self, "to_qkv")
        if hasattr(self, "to_kv"):
            delattr(self, "to_kv")
        if hasattr(self, "to_added_kv"):
            delattr(self, "to_added_kv")

        self.fused_projections = False

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        **kwargs,
    ) -> torch.Tensor:
        return self.processor(self, hidden_states, encoder_hidden_states, attention_mask, rotary_emb, **kwargs)


class WanImageEmbedding(torch.nn.Module):
    def __init__(self, in_features: int, out_features: int, pos_embed_seq_len=None):
        super().__init__()

        self.norm1 = FP32LayerNorm(in_features)
        self.ff = FeedForward(in_features, out_features, mult=1, activation_fn="gelu")
        self.norm2 = FP32LayerNorm(out_features)
        if pos_embed_seq_len is not None:
            self.pos_embed = nn.Parameter(torch.zeros(1, pos_embed_seq_len, in_features))
        else:
            self.pos_embed = None

    def forward(self, encoder_hidden_states_image: torch.Tensor) -> torch.Tensor:
        if self.pos_embed is not None:
            batch_size, seq_len, embed_dim = encoder_hidden_states_image.shape
            encoder_hidden_states_image = encoder_hidden_states_image.view(-1, 2 * seq_len, embed_dim)
            encoder_hidden_states_image = encoder_hidden_states_image + self.pos_embed

        hidden_states = self.norm1(encoder_hidden_states_image)
        hidden_states = self.ff(hidden_states)
        hidden_states = self.norm2(hidden_states)
        return hidden_states


class WanTimeTextImageEmbedding(nn.Module):
    def __init__(
        self,
        dim: int,
        time_freq_dim: int,
        time_proj_dim: int,
        text_embed_dim: int,
        image_embed_dim: Optional[int] = None,
        pos_embed_seq_len: Optional[int] = None,
    ):
        super().__init__()

        self.timesteps_proj = Timesteps(num_channels=time_freq_dim, flip_sin_to_cos=True, downscale_freq_shift=0)
        self.time_embedder = TimestepEmbedding(in_channels=time_freq_dim, time_embed_dim=dim)
        self.act_fn = nn.SiLU()
        self.time_proj = nn.Linear(dim, time_proj_dim)
        self.text_embedder = PixArtAlphaTextProjection(text_embed_dim, dim, act_fn="gelu_tanh")

        self.image_embedder = None
        if image_embed_dim is not None:
            self.image_embedder = WanImageEmbedding(image_embed_dim, dim, pos_embed_seq_len=pos_embed_seq_len)

    def forward(
        self,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_hidden_states_image: Optional[torch.Tensor] = None,
        timestep_seq_len: Optional[int] = None,
        context_projected: bool = False,
    ):
        timestep = self.timesteps_proj(timestep)
        if timestep_seq_len is not None:
            timestep = timestep.unflatten(0, (-1, timestep_seq_len))

        time_embedder_dtype = next(iter(self.time_embedder.parameters())).dtype
        if timestep.dtype != time_embedder_dtype and time_embedder_dtype != torch.int8:
            timestep = timestep.to(time_embedder_dtype)
        temb = self.time_embedder(timestep).type_as(encoder_hidden_states)
        timestep_proj = self.time_proj(self.act_fn(temb))

        if not context_projected:
            encoder_hidden_states = self.text_embedder(encoder_hidden_states)
            if encoder_hidden_states_image is not None:
                encoder_hidden_states_image = self.image_embedder(encoder_hidden_states_image)

        return temb, timestep_proj, encoder_hidden_states, encoder_hidden_states_image


class WanRotaryPosEmbed(nn.Module):
    def __init__(
        self,
        attention_head_dim: int,
        patch_size: Tuple[int, int, int],
        max_seq_len: int,
        theta: float = 10000.0,
    ):
        super().__init__()

        self.attention_head_dim = attention_head_dim
        self.patch_size = patch_size
        self.max_seq_len = max_seq_len

        h_dim = w_dim = 2 * (attention_head_dim // 6)
        t_dim = attention_head_dim - h_dim - w_dim
        freqs_dtype = torch.float32 if torch.backends.mps.is_available() else torch.float64

        freqs_cos = []
        freqs_sin = []

        for dim in [t_dim, h_dim, w_dim]:
            freq_cos, freq_sin = get_1d_rotary_pos_embed(
                dim,
                max_seq_len,
                theta,
                use_real=True,
                repeat_interleave_real=True,
                freqs_dtype=freqs_dtype,
            )
            freqs_cos.append(freq_cos)
            freqs_sin.append(freq_sin)

        self.register_buffer("freqs_cos", torch.cat(freqs_cos, dim=1), persistent=False)
        self.register_buffer("freqs_sin", torch.cat(freqs_sin, dim=1), persistent=False)

    def forward(
        self, hidden_states: torch.Tensor, temporal_ids: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        batch_size, num_channels, num_frames, height, width = hidden_states.shape
        p_t, p_h, p_w = self.patch_size
        ppf, pph, ppw = num_frames // p_t, height // p_h, width // p_w

        split_sizes = [
            self.attention_head_dim - 2 * (self.attention_head_dim // 3),
            self.attention_head_dim // 3,
            self.attention_head_dim // 3,
        ]

        freqs_cos = self.freqs_cos.split(split_sizes, dim=1)
        freqs_sin = self.freqs_sin.split(split_sizes, dim=1)

        # Temporal position index per (post-patch) latent frame. Default is the
        # contiguous 0..ppf-1 range; `temporal_ids` lets a caller place a frame at an
        # arbitrary RoPE position, e.g. to park an out-of-timeline frame away from the
        # video frames. No current caller passes it — all of them use the default.
        if temporal_ids is None:
            t_cos = freqs_cos[0][:ppf]
            t_sin = freqs_sin[0][:ppf]
        else:
            # Validate on CPU (the caller builds this on CPU anyway) so the bounds check
            # does not force a device->host sync on every denoising step.
            t_ids = temporal_ids.reshape(-1).to(dtype=torch.long)
            if t_ids.numel() != ppf:
                raise ValueError(
                    f"temporal_ids has {t_ids.numel()} entries but hidden_states has "
                    f"{ppf} post-patch frames"
                )
            lo, hi = int(t_ids.min()), int(t_ids.max())
            # Negative ids must be rejected explicitly: they would silently wrap around
            # via Python-style negative indexing instead of raising.
            if lo < 0 or hi >= self.max_seq_len:
                raise ValueError(
                    f"temporal_ids must lie in [0, rope_max_seq_len={self.max_seq_len}), "
                    f"got range [{lo}, {hi}]"
                )
            t_ids = t_ids.to(device=freqs_cos[0].device)
            t_cos = freqs_cos[0][t_ids]
            t_sin = freqs_sin[0][t_ids]

        freqs_cos_f = t_cos.view(ppf, 1, 1, -1).expand(ppf, pph, ppw, -1)
        freqs_cos_h = freqs_cos[1][:pph].view(1, pph, 1, -1).expand(ppf, pph, ppw, -1)
        freqs_cos_w = freqs_cos[2][:ppw].view(1, 1, ppw, -1).expand(ppf, pph, ppw, -1)

        freqs_sin_f = t_sin.view(ppf, 1, 1, -1).expand(ppf, pph, ppw, -1)
        freqs_sin_h = freqs_sin[1][:pph].view(1, pph, 1, -1).expand(ppf, pph, ppw, -1)
        freqs_sin_w = freqs_sin[2][:ppw].view(1, 1, ppw, -1).expand(ppf, pph, ppw, -1)

        freqs_cos = torch.cat([freqs_cos_f, freqs_cos_h, freqs_cos_w], dim=-1).reshape(1, ppf * pph * ppw, 1, -1)
        freqs_sin = torch.cat([freqs_sin_f, freqs_sin_h, freqs_sin_w], dim=-1).reshape(1, ppf * pph * ppw, 1, -1)

        return freqs_cos, freqs_sin


class WanTransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        ffn_dim: int,
        num_heads: int,
        qk_norm: str = "rms_norm_across_heads",
        cross_attn_norm: bool = False,
        eps: float = 1e-6,
        added_kv_proj_dim: Optional[int] = None,
    ):
        super().__init__()

        # 1. Self-attention
        self.norm1 = FP32LayerNorm(dim, eps, elementwise_affine=False)
        self.attn1 = WanAttention(
            dim=dim,
            heads=num_heads,
            dim_head=dim // num_heads,
            eps=eps,
            cross_attention_dim_head=None,
            processor=WanAttnProcessor(),
        )

        # 2. Cross-attention
        self.attn2 = WanAttention(
            dim=dim,
            heads=num_heads,
            dim_head=dim // num_heads,
            eps=eps,
            added_kv_proj_dim=added_kv_proj_dim,
            cross_attention_dim_head=dim // num_heads,
            processor=WanAttnProcessor(),
        )
        self.norm2 = FP32LayerNorm(dim, eps, elementwise_affine=True) if cross_attn_norm else nn.Identity()

        # 3. Feed-forward
        self.ffn = FeedForward(dim, inner_dim=ffn_dim, activation_fn="gelu-approximate")
        self.norm3 = FP32LayerNorm(dim, eps, elementwise_affine=False)

        self.scale_shift_table = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)
        self.use_fused_norm1 = os.environ.get("SGLANG_WAN21_VSR_FUSED_NORM1") == "1"

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb: torch.Tensor,
        rotary_emb: torch.Tensor,
        cross_kv_cache=None,
        text_cache=None,
        light_hits=None,
    ) -> torch.Tensor:
        # fold / unfold are identities except in the per-frame mode, where tokens are
        # viewed as (B, frames, tokens_per_frame, C) so a (B, frames, 1, C) modulation
        # broadcasts over each frame's tokens without a per-token table.
        fold = unfold = lambda x: x  # noqa: E731
        if temb.ndim == 4 and temb.shape[1] != hidden_states.shape[1]:
            # temb: batch_size, num_frames, 6, inner_dim (per-frame timestep)
            n_frames = temb.shape[1]
            fold = lambda x: x.unflatten(1, (n_frames, -1))  # noqa: E731
            unfold = lambda x: x.flatten(1, 2)  # noqa: E731
            shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = (
                self.scale_shift_table.unsqueeze(0) + temb.float()
            ).unsqueeze(3).unbind(2)  # each batch_size, num_frames, 1, inner_dim
        elif temb.ndim == 4:
            # temb: batch_size, seq_len, 6, inner_dim (wan2.2 ti2v)
            shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = (
                self.scale_shift_table.unsqueeze(0) + temb.float()
            ).chunk(6, dim=2)
            # batch_size, seq_len, 1, inner_dim
            shift_msa = shift_msa.squeeze(2)
            scale_msa = scale_msa.squeeze(2)
            gate_msa = gate_msa.squeeze(2)
            c_shift_msa = c_shift_msa.squeeze(2)
            c_scale_msa = c_scale_msa.squeeze(2)
            c_gate_msa = c_gate_msa.squeeze(2)
        else:
            # temb: batch_size, 6, inner_dim (wan2.1/wan2.2 14B)
            shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = (
                self.scale_shift_table + temb.float()
            ).chunk(6, dim=1)

        if light_hits is not None:
            block_hits = {"input_contiguous": hidden_states.is_contiguous(), "fused_norm1": False,
                          "fp8_chunks": 0, "standard_ffn_chunks": 0}
            light_hits.append(block_hits)

        # 1. Self-attention
        if (self.use_fused_norm1 and cross_kv_cache is not None and not torch.is_grad_enabled()
                and hidden_states.shape == (1, 129600, 5120) and hidden_states.dtype == torch.bfloat16
                and hidden_states.is_cuda and hidden_states.is_contiguous()
                and torch.cuda.get_device_capability(hidden_states.device) == (8, 9)
                and self.norm1.eps == 1e-6 and not self.norm1.elementwise_affine
                and scale_msa.shape == shift_msa.shape == (1, 9, 1, 5120)
                and scale_msa.device == shift_msa.device == hidden_states.device
                and scale_msa.dtype == shift_msa.dtype == torch.float32
                and scale_msa.stride(-1) == shift_msa.stride(-1) == 1):
            from .framewise_kernel import fused_norm_modulation

            norm_hidden_states = fused_norm_modulation(hidden_states, scale_msa, shift_msa)
            if light_hits is not None:
                block_hits["fused_norm1"] = True
        else:
            norm_hidden_states = unfold(_modulate(
                fold(self.norm1(hidden_states.float())), scale_msa, shift_msa, hidden_states.dtype))
        attn_output = self.attn1(norm_hidden_states, None, None, rotary_emb)
        hidden_states = unfold(_gated_residual(fold(hidden_states), fold(attn_output), gate_msa))

        cross_kwargs = {}
        fp8 = None
        if cross_kv_cache is not None:
            del norm_hidden_states, attn_output
            if type(self.attn2.processor) is WanAttnProcessor:
                if self not in cross_kv_cache:
                    cross_kv_cache[self] = _cross_kv(
                        self.attn2, encoder_hidden_states, text_cache,
                        fold_padding=os.environ.get("SGLANG_WAN21_VSR_FOLD_TEXT_PADDING") == "1",
                    )
                cross_kwargs["projected_kv"] = cross_kv_cache[self]

        def cross_and_ffn(hidden_states, c_shift_msa, c_scale_msa, c_gate_msa, fold, unfold,
                          frames=None):
            if frames is not None:
                # Slice frame modulation without changing the per-frame broadcast.
                f0, f1 = frames
                c_shift_msa, c_scale_msa, c_gate_msa = (m[:, f0:f1] for m in (c_shift_msa, c_scale_msa, c_gate_msa))
            # 2. Cross-attention
            norm_hidden_states = self.norm2(hidden_states.float()).type_as(hidden_states)
            attn_output = self.attn2(norm_hidden_states, encoder_hidden_states, None, None, **cross_kwargs)
            hidden_states = hidden_states + attn_output

            # 3. Feed-forward
            norm_hidden_states = unfold(_modulate(
                fold(self.norm3(hidden_states.float())), c_scale_msa, c_shift_msa, hidden_states.dtype))
            if fp8 is None:
                ff_output = self.ffn(norm_hidden_states)
                if light_hits is not None:
                    block_hits["standard_ffn_chunks"] += 1
            else:
                run_ffn, weights = fp8
                ff_output = run_ffn(norm_hidden_states, *weights)
                if light_hits is not None:
                    block_hits["fp8_chunks"] += 1
            return unfold(_gated_residual(
                fold(hidden_states), fold(ff_output), c_gate_msa, cast_update=True))

        # No-grad forwards with `infer_chunk_tokens`
        # set: cross-attention + FFN are token-wise, so run them chunk by chunk and
        # concatenate -- same result, without the whole window's FFN intermediate
        # (129,600 x 13,824 at 2K) and its FP8 fp32 cast alive at once. Chunks follow
        # frame boundaries in the per-frame mode. Off (None) by default.
        chunk = getattr(self, "infer_chunk_tokens", None)
        n_tok = hidden_states.shape[1]
        if (chunk and not torch.is_grad_enabled() and n_tok > chunk
                and not (c_shift_msa.ndim == 3 and c_shift_msa.shape[1] > 1)):
            if (getattr(self, "use_fp8_ffn", False) and cross_kv_cache is not None
                    and hidden_states.shape == (1, 129600, 5120) and hidden_states.dtype == torch.bfloat16
                    and hidden_states.is_cuda and torch.cuda.get_device_capability(hidden_states.device) == (8, 9)
                    and hasattr(torch, "_scaled_mm") and chunk in (14400, 28800, 43200)):
                from .fp8_ffn import prepare_ffn
                fp8 = prepare_ffn(self.ffn)
            if not cross_kwargs and type(self.attn2.processor) is WanAttnProcessor:
                cross_kwargs["projected_kv"] = _cross_kv(self.attn2, encoder_hidden_states)
            n_frames = c_shift_msa.shape[1] if c_shift_msa.ndim == 4 else 0
            if n_frames:
                tpf = n_tok // n_frames
                per = max(1, chunk // tpf)
                spans = [(f0 * tpf, min(n_frames, f0 + per) * tpf, f0, min(n_frames, f0 + per))
                         for f0 in range(0, n_frames, per)]
            else:
                spans = [(t0, min(n_tok, t0 + chunk), None, None) for t0 in range(0, n_tok, chunk)]
            # _gated_residual returns fresh storage. Once self-attention has
            # finished, each remaining query chunk depends only on its own rows.
            reuse_residual = cross_kv_cache is not None and hidden_states.is_contiguous()
            outs = []
            for t0, t1, f0, f1 in spans:
                if f0 is None:
                    out = cross_and_ffn(hidden_states[:, t0:t1], c_shift_msa, c_scale_msa, c_gate_msa,
                                        fold, unfold)
                else:
                    nf = f1 - f0
                    out = cross_and_ffn(hidden_states[:, t0:t1], c_shift_msa, c_scale_msa, c_gate_msa,
                                        (lambda x, nf=nf: x.unflatten(1, (nf, -1))), (lambda x: x.flatten(1, 2)),
                                        frames=(f0, f1))
                if reuse_residual:
                    hidden_states[:, t0:t1].copy_(out)
                    del out
                else:
                    outs.append(out)
            return hidden_states if reuse_residual else torch.cat(outs, dim=1)

        return cross_and_ffn(hidden_states, c_shift_msa, c_scale_msa, c_gate_msa, fold, unfold)


class WanTransformer3DModel(
    ModelMixin, ConfigMixin, PeftAdapterMixin, FromOriginalModelMixin, CacheMixin, AttentionMixin,
    OffloadableDiTMixin,
):
    r"""
    A Transformer model for video-like data used in the Wan model.

    Args:
        patch_size (`Tuple[int]`, defaults to `(1, 2, 2)`):
            3D patch dimensions for video embedding (t_patch, h_patch, w_patch).
        num_attention_heads (`int`, defaults to `40`):
            Fixed length for text embeddings.
        attention_head_dim (`int`, defaults to `128`):
            The number of channels in each head.
        in_channels (`int`, defaults to `16`):
            The number of channels in the input.
        out_channels (`int`, defaults to `16`):
            The number of channels in the output.
        text_dim (`int`, defaults to `512`):
            Input dimension for text embeddings.
        freq_dim (`int`, defaults to `256`):
            Dimension for sinusoidal time embeddings.
        ffn_dim (`int`, defaults to `13824`):
            Intermediate dimension in feed-forward network.
        num_layers (`int`, defaults to `40`):
            The number of layers of transformer blocks to use.
        window_size (`Tuple[int]`, defaults to `(-1, -1)`):
            Window size for local attention (-1 indicates global attention).
        cross_attn_norm (`bool`, defaults to `True`):
            Enable cross-attention normalization.
        qk_norm (`bool`, defaults to `True`):
            Enable query/key normalization.
        eps (`float`, defaults to `1e-6`):
            Epsilon value for normalization layers.
        add_img_emb (`bool`, defaults to `False`):
            Whether to use img_emb.
        added_kv_proj_dim (`int`, *optional*, defaults to `None`):
            The number of channels to use for the added key and value projections. If `None`, no projection is used.
    """

    _supports_gradient_checkpointing = False
    layer_names = ["blocks"]
    _skip_layerwise_casting_patterns = ["patch_embedding", "condition_embedder", "norm"]
    _no_split_modules = ["WanTransformerBlock"]
    _keep_in_fp32_modules = ["time_embedder", "scale_shift_table", "norm1", "norm2", "norm3"]
    _keys_to_ignore_on_load_unexpected = ["norm_added_q"]
    _repeated_blocks = ["WanTransformerBlock"]

    @register_to_config
    def __init__(
        self,
        patch_size: Tuple[int] = (1, 2, 2),
        num_attention_heads: int = 40,
        attention_head_dim: int = 128,
        in_channels: int = 36,
        out_channels: int = 16,
        text_dim: int = 4096,
        freq_dim: int = 256,
        ffn_dim: int = 13824,
        num_layers: int = 40,
        cross_attn_norm: bool = True,
        qk_norm: Optional[str] = "rms_norm_across_heads",
        eps: float = 1e-6,
        image_dim: Optional[int] = None,
        added_kv_proj_dim: Optional[int] = None,
        rope_max_seq_len: int = 1024,
        pos_embed_seq_len: Optional[int] = None,
    ) -> None:
        super().__init__()

        inner_dim = num_attention_heads * attention_head_dim
        self.layerwise_offload_managers = []
        self.cached_parameter_suffixes = ()
        self.persistent_parameter_suffixes = ()
        self.packed_parameter_order = ()
        if os.environ.get("SGLANG_WAN21_VSR_PACKED_QKV") == "1":
            self.packed_parameter_order = tuple(
                f".attn1.{name}.{param}" for param in ("weight", "bias") for name in ("to_q", "to_k", "to_v")
            )
        self._fixed_text_kv = None
        self._dit_hits_path = os.environ.get("SGLANG_WAN21_VSR_DIT_HITS")
        self._dit_hits_step = 0
        if os.environ.get("SGLANG_WAN21_VSR_SPLIT_KV_WEIGHTS") == "1":
            self.cached_parameter_suffixes = tuple(
                f".attn2.{module}.{param}"
                for module in ("to_k", "to_v", "to_kv", "add_k_proj", "add_v_proj", "to_added_kv",
                               "norm_k", "norm_added_k")
                for param in ("weight", "bias")
            )
            if os.environ.get("SGLANG_WAN21_VSR_WORKER_TEXT_KV") == "1":
                self.persistent_parameter_suffixes = tuple(
                    f".attn2.{name}.{param}" for name in ("to_k", "to_v", "to_kv", "norm_k")
                    for param in ("weight", "bias")
                )
        out_channels = out_channels or in_channels

        # 1. Patch & position embedding
        self.rope = WanRotaryPosEmbed(attention_head_dim, patch_size, rope_max_seq_len)
        self.patch_embedding = nn.Conv3d(in_channels, inner_dim, kernel_size=patch_size, stride=patch_size)

        # 2. Condition embeddings
        # image_embedding_dim=1280 for I2V model
        self.condition_embedder = WanTimeTextImageEmbedding(
            dim=inner_dim,
            time_freq_dim=freq_dim,
            time_proj_dim=inner_dim * 6,
            text_embed_dim=text_dim,
            image_embed_dim=image_dim,
            pos_embed_seq_len=pos_embed_seq_len,
        )

        # 3. Transformer blocks
        self.blocks = nn.ModuleList(
            [
                WanTransformerBlock(
                    inner_dim, ffn_dim, num_attention_heads, qk_norm, cross_attn_norm, eps, added_kv_proj_dim
                )
                for _ in range(num_layers)
            ]
        )
        if os.environ.get("SGLANG_WAN21_VSR_FP8_FFN") == "1":
            selection = os.environ.get("SGLANG_WAN21_VSR_FP8_FFN_LAYERS", "all")
            layers = set(range(num_layers)) if selection == "all" else {int(x) for x in selection.split(",")}
            if not layers <= set(range(num_layers)):
                raise ValueError("SGLANG_WAN21_VSR_FP8_FFN_LAYERS contains an invalid block index")
            for index in layers:
                self.blocks[index].use_fp8_ffn = True

        # 4. Output norm & projection
        self.norm_out = FP32LayerNorm(inner_dim, eps, elementwise_affine=False)
        self.proj_out = nn.Linear(inner_dim, out_channels * math.prod(patch_size))
        self.scale_shift_table = nn.Parameter(torch.randn(1, 2, inner_dim) / inner_dim**0.5)

        # Token grid shared by the sparse self-attention blocks in this forward.
        self._sparse_state = {"grid": None}
        self.sparse_config = None

    def set_infer_chunk_tokens(self, n):
        """No-grad forwards: cross-attention + FFN of every block in chunks of about `n`
        tokens (frame-aligned in the per-frame mode). Same output, lower peak memory;
        None / 0 = off. Gradient-enabled forwards are never chunked here."""
        for block in self.blocks:
            block.infer_chunk_tokens = int(n) if n else None

    def clear_fixed_text_cache(self):
        self._fixed_text_kv = None

    def _apply(self, fn, recurse=True):
        self.clear_fixed_text_cache()
        return super()._apply(fn, recurse=recurse)

    def _text_cache(self, text, context, lora_scale):
        if (text.ndim != 3 or text.shape[1] != 512 or text.device != context.device
                or text.dtype != context.dtype or not torch.equal(context[:, -512:], text)
                or (context.shape[1] != 512 and any(b.attn2.add_k_proj is None for b in self.blocks))):
            self.clear_fixed_text_cache()
            return None
        managers = self.layerwise_offload_managers
        # CPU masters are authoritative under offload. A refit or device->CPU
        # synchronization increments the manager version even when a write fails.
        if managers:
            versions = tuple((id(m), m.weight_version) for m in managers)
        else:
            versions = []
            for block in self.blocks:
                attn = block.attn2
                projections = (attn.to_kv,) if attn.fused_projections else (attn.to_k, attn.to_v)
                for module in (*projections, attn.norm_k):
                    for p in module.parameters():
                        if torch.is_inference(p):
                            self.clear_fixed_text_cache()
                            return None
                        versions.append((id(p), p._version, p.device, p.dtype))
            versions = tuple(versions)
        amp = torch.get_autocast_dtype(text.device.type) if torch.is_autocast_enabled(text.device.type) else None
        key = (versions, lora_scale, text.device, text.dtype, amp,
               os.environ.get("SGLANG_WAN21_VSR_FOLD_TEXT_PADDING") == "1")
        cached = self._fixed_text_kv
        if cached is None or cached[0] != key or cached[1] is not text or not torch.equal(cached[2], text):
            # A snapshot also detects in-place prompt changes in inference mode,
            # where tensors do not expose a version counter.
            cached = self._fixed_text_kv = (key, text, text.detach().clone(), {})
        return cached[3]

    def enable_sparse_attention(self, cfg):
        """Sparse self-attention (wan21/sparse_attn.SparseConfig) in every block that
        `cfg.is_dense_layer` does not keep dense. cfg.mode == "dense" restores dense
        attention everywhere. Returns the indices of the sparse blocks."""
        sparse_layers = []
        for i, block in enumerate(self.blocks):
            proc = block.attn1.processor
            if cfg.is_dense_layer(i):
                proc.sparse = None
            else:
                proc.sparse = (cfg, cfg.canonical_layer(i), self._sparse_state)
                sparse_layers.append(i)
        self.sparse_config = cfg
        return sparse_layers

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.LongTensor,
        encoder_hidden_states: torch.Tensor,
        encoder_hidden_states_image: Optional[torch.Tensor] = None,
        return_dict: bool = True,
        attention_kwargs: Optional[Dict[str, Any]] = None,
        temporal_ids: Optional[torch.Tensor] = None,
        context_projected: bool = False,
        cross_kv_cache=None,
        fixed_text_context=None,
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """`temporal_ids`: optional 1-D LongTensor of length `num_frames // patch_size[0]`
        giving each latent frame's RoPE temporal position. None = contiguous 0..F-1
        (unchanged default, what every current caller uses). Kept for callers that need
        to place latent frames at non-contiguous temporal positions."""
        if attention_kwargs is not None:
            attention_kwargs = attention_kwargs.copy()
            lora_scale = attention_kwargs.pop("scale", 1.0)
        else:
            lora_scale = 1.0

        if USE_PEFT_BACKEND:
            # weight the lora layers by setting `lora_scale` for each PEFT layer
            scale_lora_layers(self, lora_scale)
        else:
            if attention_kwargs is not None and attention_kwargs.get("scale", None) is not None:
                logger.warning(
                    "Passing `scale` via `attention_kwargs` when not using the PEFT backend is ineffective."
                )

        # The caller allocates a fresh dictionary for each denoising window.
        # Only a preprojected, fixed conditioning tensor has this lifetime.
        if self.training or torch.is_grad_enabled() or not context_projected:
            cross_kv_cache = None
        hidden_states, encoder_hidden_states, timestep_proj, temb, rotary_emb, out_ctx = self.forward_pre(
            hidden_states, timestep, encoder_hidden_states, encoder_hidden_states_image, temporal_ids, context_projected,
            rotary_cache=cross_kv_cache if os.environ.get("SGLANG_WAN21_VSR_CACHE_ROPE") == "1" else None)
        self._sparse_state["grid"] = out_ctx[1:4]
        self._sparse_state["batch_opt"] = cross_kv_cache is not None

        # 4. Transformer blocks; weight residency is handled by the shared hooks.
        kwargs = {} if cross_kv_cache is None else {"cross_kv_cache": cross_kv_cache}
        if self._dit_hits_path:
            kwargs["light_hits"] = []
        window_hit = cross_kv_cache is not None and all(b in cross_kv_cache for b in self.blocks)
        text_cache = None
        if (fixed_text_context is not None and cross_kv_cache is not None and not window_hit
                and os.environ.get("SGLANG_WAN21_VSR_WORKER_TEXT_KV") == "1"):
            text_cache = self._text_cache(fixed_text_context, encoder_hidden_states, lora_scale)
            kwargs["text_cache"] = text_cache
        text_hit = text_cache is not None and all(b.attn2 in text_cache for b in self.blocks)
        with ExitStack() as stack:
            if self.cached_parameter_suffixes and (window_hit or text_hit):
                for manager in self.layerwise_offload_managers:
                    stack.enter_context(manager.use_cached_parameters(persistent_only=not window_hit))
            for block in self.blocks:
                hidden_states = block(hidden_states, encoder_hidden_states, timestep_proj, rotary_emb, **kwargs)

        output = self.forward_post(hidden_states, temb, out_ctx)

        if self._dit_hits_path:
            record = {"pid": os.getpid(), "step": self._dit_hits_step, "blocks": kwargs["light_hits"]}
            with open(self._dit_hits_path, "a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, separators=(",", ":")) + "\n")
            self._dit_hits_step += 1

        if USE_PEFT_BACKEND:
            # remove `lora_scale` from each PEFT layer
            unscale_lora_layers(self, lora_scale)

        if not return_dict:
            return (output,)

        return Transformer2DModelOutput(sample=output)

    def forward_pre(self, hidden_states, timestep, encoder_hidden_states, encoder_hidden_states_image=None,
                    temporal_ids=None, context_projected=False, rotary_cache=None):
        """Everything before the blocks: RoPE, patch embedding, timestep / text / image
        conditioning. Returns (tokens, context, timestep_proj, temb, rotary_emb, out_ctx);
        out_ctx = (batch, frames, h, w) post-patch, for forward_post. Split out of forward()
        for wan21/pipeline_parallel.py, which runs the blocks on other devices."""
        batch_size, num_channels, num_frames, height, width = hidden_states.shape
        p_t, p_h, p_w = self.config.patch_size
        post_patch_num_frames = num_frames // p_t
        post_patch_height = height // p_h
        post_patch_width = width // p_w

        if rotary_cache is None or temporal_ids is not None:
            rotary_emb = self.rope(hidden_states, temporal_ids=temporal_ids)
        else:
            key = ("rope", num_frames, height, width, hidden_states.device, hidden_states.dtype)
            if key not in rotary_cache:
                rotary_cache[key] = self.rope(hidden_states)
            rotary_emb = rotary_cache[key]

        hidden_states = self.patch_embedding(hidden_states)
        hidden_states = hidden_states.flatten(2).transpose(1, 2)

        # timestep shape: batch_size; batch_size, seq_len (wan 2.2 ti2v); or
        # batch_size, num_frames (per latent frame -- e.g. t=0 on clean history frames,
        # broadcast over each frame's tokens inside the blocks, so it costs no
        # (batch, seq_len, 6, inner_dim) table)
        if timestep.ndim == 2 and timestep.shape[1] not in (post_patch_num_frames, hidden_states.shape[1]):
            raise ValueError(f"2-D timestep must have {post_patch_num_frames} (frames) or "
                             f"{hidden_states.shape[1]} (tokens) entries, got {timestep.shape[1]}")
        if timestep.ndim == 2:
            ts_seq_len = timestep.shape[1]
            timestep = timestep.flatten()  # batch_size * seq_len
        else:
            ts_seq_len = None

        temb, timestep_proj, encoder_hidden_states, encoder_hidden_states_image = self.condition_embedder(
            timestep, encoder_hidden_states, encoder_hidden_states_image, timestep_seq_len=ts_seq_len,
            context_projected=context_projected,
        )
        if ts_seq_len is not None:
            # batch_size, seq_len, 6, inner_dim
            timestep_proj = timestep_proj.unflatten(2, (6, -1))
        else:
            # batch_size, 6, inner_dim
            timestep_proj = timestep_proj.unflatten(1, (6, -1))

        if encoder_hidden_states_image is not None:
            encoder_hidden_states = torch.concat([encoder_hidden_states_image, encoder_hidden_states], dim=1)

        return hidden_states, encoder_hidden_states, timestep_proj, temb, rotary_emb, (
            batch_size, post_patch_num_frames, post_patch_height, post_patch_width)

    def forward_post(self, hidden_states, temb, out_ctx):
        """Output norm, projection and unpatchify (the part of forward() after the blocks)."""
        batch_size, post_patch_num_frames, post_patch_height, post_patch_width = out_ctx
        p_t, p_h, p_w = self.config.patch_size
        # 5. Output norm, projection & unpatchify
        out_fold = out_unfold = lambda x: x  # noqa: E731
        if temb.ndim == 3 and temb.shape[1] != hidden_states.shape[1]:
            # batch_size, num_frames, inner_dim (per-frame timestep)
            n_frames = temb.shape[1]
            out_fold = lambda x: x.unflatten(1, (n_frames, -1))  # noqa: E731
            out_unfold = lambda x: x.flatten(1, 2)  # noqa: E731
            shift, scale = (self.scale_shift_table.unsqueeze(0) + temb.unsqueeze(2)).unbind(2)
            shift, scale = shift.unsqueeze(2), scale.unsqueeze(2)  # batch, frames, 1, inner_dim
        elif temb.ndim == 3:
            # batch_size, seq_len, inner_dim (wan 2.2 ti2v)
            shift, scale = (self.scale_shift_table.unsqueeze(0) + temb.unsqueeze(2)).chunk(2, dim=2)
            shift = shift.squeeze(2)
            scale = scale.squeeze(2)
        else:
            # batch_size, inner_dim
            shift, scale = (self.scale_shift_table + temb.unsqueeze(1)).chunk(2, dim=1)

        # Move the shift and scale tensors to the same device as hidden_states.
        # When using multi-GPU inference via accelerate these will be on the
        # first device rather than the last device, which hidden_states ends up
        # on.
        shift = shift.to(hidden_states.device)
        scale = scale.to(hidden_states.device)

        hidden_states = out_unfold(
            out_fold(self.norm_out(hidden_states.float())) * (1 + scale) + shift).type_as(hidden_states)
        hidden_states = self.proj_out(hidden_states)

        hidden_states = hidden_states.reshape(
            batch_size, post_patch_num_frames, post_patch_height, post_patch_width, p_t, p_h, p_w, -1
        )
        hidden_states = hidden_states.permute(0, 7, 1, 4, 2, 5, 3, 6)
        return hidden_states.flatten(6, 7).flatten(4, 5).flatten(2, 3)
