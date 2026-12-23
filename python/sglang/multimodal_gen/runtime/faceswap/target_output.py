# SPDX-License-Identifier: Apache-2.0
"""Final H3 projections for the generated audio and video suffix only."""

from copy import copy

import torch
import torch.nn.functional as F
from lightx2v.common.ops.norm.rms_norm_weight import RMSWeightNative
from lightx2v.common.ops.rope import TorchRealRope
from lightx2v.models.networks.minimax_h3.infer.module_io import MiniMaxH3VelocityOutput
from lightx2v.models.networks.minimax_h3.infer.post_infer import MiniMaxH3PostInfer

from . import qk_rope


def _norm_rope(x, norm, rope, freqs, fused, *, key=False, owned=False):
    # QKRotary.apply expects matching Q and K lengths. Its two independent
    # kernels also work on a shorter Q with the corresponding frequency rows.
    if (
        fused
        and type(norm) is RMSWeightNative
        and x.shape[1:] == (56, 128)
        and freqs[0].shape[1] == 96
    ):
        weight = norm._get_actual_weight()
        if (
            x.is_cuda
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
            and 0 < x.numel() < 2**31
            and norm.eps == 1e-5
            and weight is not None
            and weight.device == x.device
            and weight.dtype == x.dtype
            and weight.shape == (128,)
            and weight.is_contiguous()
            and not weight.requires_grad
            and not x.requires_grad
        ):
            return fused.run(x, weight, freqs, key=key, owned=owned)
    return rope.apply_single(norm.apply(x), freqs, rotary_dim=freqs[0].shape[1])


def _project(layer, rows, prefix):
    # Target.step ignores condition rows. Keep their slots for the scheduler.
    result = layer.apply(rows)
    return F.pad(result, (0, 0, prefix, 0)) if prefix else result


class TargetOutput:
    """Request-local hooks for a previously verified [audio, video] suffix."""

    @classmethod
    def create(cls, model, start, stats):
        post = getattr(model, "post_infer", None)
        tr = model.transformer_infer
        if (
            start is None
            or type(post) is not MiniMaxH3PostInfer
            or "infer" in vars(post)
            or "_prepare_qkv" in vars(tr)  # e.g. dynamic FP8 quantization
            or tr.infer_dtype != torch.bfloat16
            or torch.is_autocast_enabled()
        ):
            return None
        scheduler = model.pre_infer.scheduler
        layout, cpu = scheduler.layout, scheduler.layout_cpu
        for name in ("audio", "video"):
            indices = getattr(layout, name + "_indices", None)
            count = getattr(layout, f"num_condition_{name}_rows", None)
            if (
                count != getattr(cpu, f"num_condition_{name}_rows")
                or not isinstance(indices, torch.Tensor)
                or indices.ndim != 1
                or indices.shape != getattr(cpu, name + "_indices").shape
                or not 0 <= count < indices.numel()
            ):
                return None
        return cls(post, tr, layout, start, stats)

    def __init__(self, post, tr, layout, start, stats):
        self.post = post
        self.original = post.infer
        self.tr = tr
        self.layout = layout
        self.start = start
        self.stats = stats
        self.audio_rows = layout.audio_indices.numel() - layout.num_condition_audio_rows

    def prepare_qkv(self, weights, x, rotary):
        tr = self.tr
        if (
            tr.use_fused_qkv
            or (
                tr.use_fused_qkv_norm_rope
                and type(tr.qkv_norm_rope) is not qk_rope.QKRotary
            )
            or type(weights.rope) is not TorchRealRope
            or weights.rope.layout != "split_half"
            or weights.rope.compute_dtype != torch.float32
            or not isinstance(x, torch.Tensor)
            or x.ndim != 2
            or x.shape[0] != self.layout.sequence_length
            or x.dtype != torch.bfloat16
            or not isinstance(rotary, tuple)
            or len(rotary) != 2
            or not all(
                isinstance(t, torch.Tensor)
                and t.ndim == 2
                and t.shape[0] == len(x)
                and t.device == x.device
                and t.dtype == torch.float32
                and t.is_contiguous()
                for t in rotary
            )
            or rotary[0].shape != rotary[1].shape
        ):
            return None
        heads = (tr.num_heads, tr.head_dim)
        q = weights.to_q.apply(x[self.start :])
        k = weights.to_k.apply(x)
        v = weights.to_v.apply(x)
        fused = tr.qkv_norm_rope if tr.use_fused_qkv_norm_rope else None
        owned = bool(fused and fused.inplace and qk_rope._owned(q, k, v))
        q, k, v = (t.unflatten(-1, heads) for t in (q, k, v))
        target = tuple(t[self.start :] for t in rotary)
        q = _norm_rope(q, weights.norm_q, weights.rope, target, fused, owned=owned)
        k = _norm_rope(
            k, weights.norm_k, weights.rope, rotary, fused, key=True, owned=owned
        )
        self.stats["target_q_hits"] += 1
        return q, k, v

    def _normalize(self, weights, x, pre):
        rows = pre.timestep_indices[self.start :]
        table = pre.norm_out_modulation
        fuse = getattr(self.tr, "_faceswap_fused_norm", None)
        norm = weights.norm_out
        if (
            fuse is not None
            and table is not None
            and type(norm) is RMSWeightNative
            and norm.eps == 1e-5
            and "apply" not in vars(norm)
        ):
            result = fuse(x, norm, table, rows)
            if result is not None:
                return result[1].float()
        # Keep the native online AdaLN path and its BF16-to-FP32 boundary.
        target = copy(pre)
        target.timestep_indices = rows
        return self.post.norm_out(weights, x, target)

    def infer(self, weights, hidden_states, pre_infer_out):
        pre, layout = pre_infer_out, self.layout
        if (
            pre.sequence_parallel_state is not None
            or pre.video_indices is not layout.video_indices
            or pre.audio_indices is not layout.audio_indices
            or hidden_states.shape != (layout.sequence_length, self.tr.hidden_size)
            or hidden_states.dtype != torch.bfloat16
            or pre.timestep_indices.shape != (layout.sequence_length,)
        ):
            return self.original(weights, hidden_states, pre)
        packed = self._normalize(weights, hidden_states[self.start :], pre)
        video = _project(
            weights.proj_out, packed[self.audio_rows :], layout.num_condition_video_rows
        )
        audio = _project(
            weights.audio_proj_out,
            packed[: self.audio_rows],
            layout.num_condition_audio_rows,
        )
        self.stats["target_output_hits"] += 1
        return MiniMaxH3VelocityOutput(video=video, audio=audio)
