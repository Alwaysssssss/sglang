# SPDX-License-Identifier: Apache-2.0
"""Batched H3 projections on the single-GPU worker's existing offload slots."""

import torch
from lightx2v.common.ops.mm.mm_weight import MMWeight

from .qk_rope import QKRotary


def supports_rows(rows):
    # The batched GEMM may select a different reduction for small M. Keep
    # the original three independent projections outside the measured range.
    return 32768 <= rows <= 131072


def _layers(attn):
    return attn.to_q, attn.to_k, attn.to_v


def _supported(layer):
    return (
        type(layer) is MMWeight
        and "apply" not in vars(layer)
        and not layer.has_lora_branch
        and not layer.has_diff
        and not hasattr(layer, "weight_diff")
        and getattr(layer, "bias_name", None) is None
    )


def _pack(attn, attr):
    layers = _layers(attn)
    weights = [getattr(layer, attr, None) for layer in layers]
    if not all(
        isinstance(w, torch.Tensor)
        and w.is_cuda
        and w.dtype == torch.bfloat16
        and w.shape == (5376, 7168)
        and w.t().is_contiguous()
        and not w.requires_grad
        for w in weights
    ):
        return False
    # The existing prefetcher still copies each pinned master to its original
    # leaf. It now fills three disjoint planes of one device allocation.
    batch = torch.stack([w.t() for w in weights]).transpose(1, 2)
    for layer, matrix in zip(layers, batch.unbind(), strict=True):
        setattr(layer, attr, matrix)
    return True


def install_qkv_bmm(model):
    tr = model.transformer_infer
    slots = tr.offload_manager.cuda_buffers
    if (
        len(slots) != 2
        or getattr(tr, "use_fused_qkv", False)
        or "_prepare_qkv" in vars(tr)
        or type(tr.qkv_norm_rope) is not QKRotary
        or not tr.qkv_norm_rope.inplace
        or any(
            not _supported(layer)
            for b in (*model.transformer_weights.blocks, *slots)
            for layer in _layers(b.attn)
        )
    ):
        return False
    for b in slots:
        if not _pack(b.attn, "weight_cuda_buffer"):
            return False
    model._faceswap_qkv_bmm = True
    return True


def pack_resident(blocks, indices):
    # ResidentBlocks.release restores each leaf's original weight. Keep no
    # additional references to any resident storage after this request.
    for i in indices:
        if 0 < i < len(blocks) - 1:
            _pack(blocks[i].attn, "weight")


def project(backend, attn, x, rotary):
    if (
        x.ndim != 2
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.shape[1] != 5376
        or not x.is_contiguous()
        or x.requires_grad
        or torch.is_autocast_enabled()
        or not supports_rows(len(x))
    ):
        return None
    q, k, v = (layer.weight for layer in _layers(attn))
    # Re-check active views. Loading, eviction or a custom offload manager
    # could have rebound one plane to an independent allocation.
    if any(
        w is None
        or w.device != x.device
        or w.dtype != x.dtype
        or w.shape != (5376, 7168)
        or w.stride() != (1, 5376)
        or w.storage_offset() != i * w.numel()
        or w.untyped_storage().data_ptr() != q.data_ptr()
        or w.untyped_storage().nbytes() != 3 * w.nbytes
        or w.requires_grad
        for i, w in enumerate((q, k, v))
    ):
        return None
    weights = q.as_strided((3, *q.shape), (q.numel(), *q.stride()))
    # Only the three disjoint planes of this fresh result may be normalized
    # in place. The public QKRotary.apply guard still rejects aliased views.
    batch = torch.bmm(x.expand(3, -1, -1), weights)
    return backend._apply(
        *batch.unbind(), attn.norm_q, attn.norm_k, attn.rope, rotary, owned=True
    )
