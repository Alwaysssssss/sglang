# SPDX-License-Identifier: Apache-2.0
"""H3 BF16 modulation without materializing the six per-token table gathers."""

import logging
from types import MethodType
from typing import NamedTuple

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

# In torch 2.5.1, aten.rms_norm calls add_.Scalar with eps cast to the
# input dtype. Adding the Python float 1e-5 directly has different rounding.
_BF16_EPS = 1.0013580322265625e-5


@triton.jit
def _pointwise(
    out,
    x,
    residual,
    table,
    indices,
    inv,
    weight,
    N: tl.constexpr,
    STRIDE: tl.constexpr,
    GATED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    valid = col < N
    offset = row * N + col
    base = tl.load(indices + row) * STRIDE + col
    a = tl.load(x + offset, valid, 0.0).to(tl.float32)
    b = tl.load(table + base, valid, 0.0).to(tl.float32)
    # Each PyTorch operation writes a BF16 intermediate. Round before the
    # next operation, even when both could be contracted into a single FMA.
    if GATED:
        value = (a * b).to(tl.bfloat16).to(tl.float32)
        result = tl.load(residual + offset, valid, 0.0).to(tl.float32) + value
    else:
        if inv is not None:
            factor = tl.load(inv + row).to(tl.float32)
            w = tl.load(weight + col, valid, 0.0).to(tl.float32)
            scaled = (a * factor).to(tl.bfloat16).to(tl.float32)
            a = (scaled * w).to(tl.bfloat16).to(tl.float32)
        scale = tl.load(table + base + N, valid, 0.0).to(tl.float32)
        factor = (1.0 + scale).to(tl.bfloat16).to(tl.float32)
        result = (a * factor).to(tl.bfloat16).to(tl.float32) + b
    tl.store(out + offset, result.to(tl.bfloat16), valid)


def modulate(x, table, indices, residual=None, norm=None):
    """Use either [shift, scale] or [gate] views of the same small H3 table."""
    gated = residual is not None
    width = x.shape[-1]
    if (
        x.is_cuda
        and x.ndim == 2
        and x.is_contiguous()
        and x.dtype == torch.bfloat16
        and 0 < x.numel() < 2**31
        and table.dtype == x.dtype
        and table.device == x.device
        and table.ndim == 2
        and table.stride(1) == 1
        and table.shape[1] == width * (1 if gated else 2)
        and indices.is_contiguous()
        and indices.shape == (x.shape[0],)
        and indices.device == x.device
        and indices.dtype in (torch.int32, torch.int64)
        and (
            not gated
            or (
                residual.is_contiguous()
                and residual.dtype == x.dtype
                and residual.shape == x.shape
                and residual.device == x.device
            )
        )
    ):
        inv = weight = None
        if norm is not None:
            weight = norm._get_actual_weight()
            if (
                weight is not None
                and weight.device == x.device
                and weight.dtype == x.dtype
                and weight.is_contiguous()
                and weight.shape == (width,)
            ):
                # Retain the image's square, reduction and rsqrt unchanged.
                inv = x.square().mean(-1, keepdim=True).add_(_BF16_EPS).rsqrt_()
            else:
                weight = None
                x = norm.apply(x)
        out = torch.empty_like(x)
        _pointwise[(x.shape[0], triton.cdiv(width, 1024))](
            out,
            x,
            residual,
            table,
            indices,
            inv,
            weight,
            width,
            table.stride(0),
            gated,
            1024,
            enable_fp_fusion=False,
        )
        return out
    if gated:
        return residual + table.index_select(0, indices) * x
    if norm is not None:
        x = norm.apply(x)
    shift, scale = table.chunk(2, dim=-1)
    return x * (1.0 + scale.index_select(0, indices)) + shift.index_select(0, indices)


def _normalize(tr, norm, hidden_states, table, rows):
    if tr._faceswap_norm:
        return modulate(hidden_states, table, rows, norm=norm)
    return modulate(norm.apply(hidden_states), table, rows)


class _PendingFF(NamedTuple):
    # The offload manager passes state untouched to the next logical block.
    # Keep values, never a reference to a reusable offload weight buffer.
    residual: torch.Tensor
    update: torch.Tensor
    gate: torch.Tensor


def _infer_block(self, weights, hidden_states, pre_infer_out, modulation=None):
    if modulation is None:
        modulation = self._compute_adaln_table(weights, pre_infer_out)
    w = self.hidden_size
    shift_a, gate_a, shift_b, gate_b = modulation.split((2 * w, w, 2 * w, w), dim=-1)
    rows = pre_infer_out.adaln_indices
    fuse = getattr(self, "_faceswap_fused_norm", None)
    chain = getattr(self, "_faceswap_chain", None)
    if isinstance(hidden_states, _PendingFF):
        residual, previous, gate = hidden_states
        first = fuse(previous, weights.norm1, shift_a, rows, residual, gate)
        if first is None:
            hidden_states = modulate(previous, gate, rows, residual)
        else:
            hidden_states = first[0]
            chain[1]["cross_block_hits"] += 1
        del residual, previous, gate
    else:
        first = fuse(hidden_states, weights.norm1, shift_a, rows) if fuse else None
    attn = (
        first[1]
        if first is not None
        else _normalize(self, weights.norm1, hidden_states, shift_a, rows)
    )
    del first
    prefetch = getattr(self, "_faceswap_prefetch", None)
    if prefetch is not None:
        prefetch.wait_attention(weights)
    dispatch = getattr(self, "_faceswap_residual_gemm", None)
    if dispatch is None:
        update = self._attention(weights.attn, attn, pre_infer_out)
        gated = False
    else:
        update, gated = dispatch.run(
            "attn",
            self._attention,
            weights.attn,
            hidden_states,
            gate_a,
            rows,
            attn,
            pre_infer_out,
        )
    del attn
    # Only the final FaceSwap attention can omit the condition prefix. Keep
    # the FP32 output heads at their original, fully packed GEMM shapes.
    start = hidden_states.shape[0] - update.shape[0]
    if start:
        prefix = hidden_states[:start]
        hidden_states = hidden_states[start:]
        rows = rows[start:]
    fuse = getattr(self, "_faceswap_ff_norm", fuse)
    if gated:
        # The projection already rounded and added the residual once.
        hidden_states = update
        second = fuse(update, weights.norm2, shift_b, rows) if fuse else None
    else:
        second = (
            fuse(update, weights.norm2, shift_b, rows, hidden_states, gate_a)
            if fuse
            else None
        )
    if second is None:
        if not gated:
            hidden_states = modulate(update, gate_a, rows, hidden_states)
        del update
        mlp = _normalize(self, weights.norm2, hidden_states, shift_b, rows)
    else:
        if not gated:
            hidden_states = second[0]
        mlp = second[1]
        del second, update
    if prefetch is not None:
        prefetch.wait_ffn(weights)
    if dispatch is None:
        ff = self._ff(weights.ff, mlp)
        gated = False
    else:
        ff, gated = dispatch.run(
            "ffn", self._ff, weights.ff, hidden_states, gate_b, rows, mlp
        )
    if not gated and chain is not None and not start and self.block_idx < chain[0]:
        return _PendingFF(hidden_states, ff, gate_b)
    result = ff if gated else modulate(ff, gate_b, rows, hidden_states)
    # sampling.Target.step discards the condition predictions for both heads.
    return torch.cat((prefix, result)) if start else result


def _check(width):
    gen = torch.Generator(device="cuda").manual_seed(617)

    def rand(n, d):
        return torch.randn((n, d), generator=gen, device="cuda", dtype=torch.bfloat16)

    x, residual = rand(17, width), rand(17, width)
    rows = torch.arange(17, device="cuda") % 9
    for half in rand(9, 6 * width).chunk(2, 1):
        shift, scale, gate = half.chunk(3, 1)
        expected = x * (1.0 + scale[rows]) + shift[rows]
        actual = modulate(x, half[:, : 2 * width], rows)
        target = residual + gate[rows] * x
        updated = modulate(x, gate, rows, residual)
        for a, b in ((actual, expected), (updated, target)):
            if not torch.equal(a.view(torch.int16), b.view(torch.int16)):
                raise ValueError("H3 BF16 pointwise self-check failed")


def _check_norm(width):
    from types import SimpleNamespace

    import torch.nn.functional as F

    rng = torch.Generator(device="cuda").manual_seed(317)

    def rand(n):
        return torch.randn(n, width, dtype=torch.bfloat16, device="cuda", generator=rng)

    w = rand(1)[0]
    norm = SimpleNamespace(_get_actual_weight=lambda: w)
    rows = torch.arange(32, device="cuda") % 9
    table = rand(54).view(9, 6 * width)[:, : 2 * width]
    x = rand(32)
    x[:16] *= 0.003
    # For this row using an unrounded epsilon changes the first channel.
    x[0].fill_(0.0002994537353515625)
    w[0] = 1
    table[0].zero_()
    expected = modulate(F.rms_norm(x, (width,), w, 1e-5), table, rows)
    actual = modulate(x, table, rows, norm=norm)
    if not torch.equal(expected.view(torch.int16), actual.view(torch.int16)):
        raise ValueError("RMSNorm plus modulation differs from native H3")


def _compatible_norm(model):
    from lightx2v.common.ops.norm.rms_norm_weight import RMSWeightNative

    if torch.__version__ != "2.5.1+cu124" or torch.cuda.get_device_capability() != (
        8,
        9,
    ):
        return False
    weights = model.transformer_weights
    slots = getattr(weights, "offload_block_cuda_buffers", None)
    return all(
        type(norm) is RMSWeightNative and norm.eps == 1e-5 and "apply" not in vars(norm)
        for b in (*weights.blocks, *(slots or ()))
        for norm in (b.norm1, b.norm2)
    )


def install_modulation(model, *, block_norm=False, fuse=False):
    tr = model.transformer_infer
    if tr.use_compile or tr.infer_dtype != torch.bfloat16 or tr.tp_size != 1:
        return False
    try:
        _check(tr.hidden_size)
    except Exception as exc:  # noqa: BLE001 - keep the original kernel on self-check failure
        logger.warning("Using native H3 modulation: %s", exc)
        return False
    tr._faceswap_norm = False
    if block_norm:
        try:
            if _compatible_norm(model):
                _check_norm(tr.hidden_size)
                tr._faceswap_norm = True
        except Exception as exc:  # noqa: BLE001 - normalization remains native
            logger.warning("Using native H3 RMSNorm: %s", exc)
    tr._faceswap_fused_norm = None
    if fuse and tr._faceswap_norm and tr.hidden_size == 5376:
        try:
            from . import fused_norm

            fused_norm._check()
            tr._faceswap_fused_norm = fused_norm.try_norm
        except Exception as exc:  # noqa: BLE001 - preserve the verified two-pass path
            logger.warning("Keeping separate H3 reductions: %s", exc)
    tr.infer_block = MethodType(_infer_block, tr)
    return True
