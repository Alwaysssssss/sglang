"""Flash-attention forward / backward with an explicit logsumexp, for MUSA and CUDA.

sparse_attn.py (gathered attention) calls the flash
kernels directly so that backward reuses the forward's `out` + `lse` instead of re-running
attention. Backends, in order of preference:

  CUDA sm90  FlashAttention-3 (flash_attn_interface, `hopper/` build), wrapped as the torch
             custom ops vsr_flash::fa3_fwd / fa3_bwd so selective checkpointing (wan21/sac.py)
             sees them. 1.9x faster than the aten FA2 op on H100 at 2K (fwd + bwd).
  CUDA       _scaled_dot_product_flash_attention[_backward] (aten FA2; L20 / L40S)
  MUSA       _scaled_dot_product_attention_flash_musa[_backward]

VSR_FLASH_OPS=aten forces the aten op on CUDA (comparison / debugging).
Layout (B, H, S, D), fp16 / bf16 only, no dropout, no mask, default scale.
"""

import os

import torch

_OPS = {}
_FA3 = None


def _fa3():
    """flash_attn_interface on an sm90 device, else False."""
    global _FA3
    if _FA3 is None:
        _FA3 = False
        if os.environ.get("VSR_FLASH_OPS", "") != "aten" and torch.cuda.is_available() \
                and torch.cuda.get_device_capability() == (9, 0):
            try:
                import flash_attn_interface
                _FA3 = flash_attn_interface
            except ImportError:
                pass
    return _FA3


# (B, H, S, D) in and out; FA3 itself works on (B, S, H, D) views (last dim contiguous).
@torch.library.custom_op("vsr_flash::fa3_fwd", mutates_args=())
def _fa3_fwd(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    fa3 = _fa3()
    out, lse, *_ = fa3._flash_attn_forward(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), None, None, None, None,
        None, None, None, None, None, None, None, None, None, None, None, None, None,
        None, None, None, q.shape[-1] ** -0.5, False)
    return out.transpose(1, 2), lse


@_fa3_fwd.register_fake
def _(q, k, v):
    B, H, S, D = q.shape
    return q.new_empty(B, S, H, D).transpose(1, 2), q.new_empty(B, H, S, dtype=torch.float32)


@torch.library.custom_op("vsr_flash::fa3_bwd", mutates_args=())
def _fa3_bwd(g: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, out: torch.Tensor,
             lse: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    fa3 = _fa3()
    t = [x.transpose(1, 2) for x in (g, q, k, v, out)]
    if t[0].stride(-1) != 1:
        t[0] = t[0].contiguous()
    dq, dk, dv = (torch.empty_like(x) for x in t[1:4])
    fa3._flash_attn_backward(t[0], t[1], t[2], t[3], t[4], lse, None, None, None, None, None, None,
                             dq, dk, dv, q.shape[-1] ** -0.5, False)
    return dq.transpose(1, 2), dk.transpose(1, 2), dv.transpose(1, 2)


@_fa3_bwd.register_fake
def _(g, q, k, v, out, lse):
    return tuple(x.new_empty(x.shape[0], x.shape[2], x.shape[1], x.shape[3]).transpose(1, 2)
                 for x in (q, k, v))


def _ops(device_type):
    if device_type not in _OPS:
        a = torch.ops.aten
        try:
            if device_type == "musa":
                _OPS[device_type] = (a._scaled_dot_product_attention_flash_musa,
                                     a._scaled_dot_product_attention_flash_musa_backward)
            elif device_type == "cuda":
                _OPS[device_type] = (a._scaled_dot_product_flash_attention,
                                     a._scaled_dot_product_flash_attention_backward)
            else:
                _OPS[device_type] = None
        except (AttributeError, RuntimeError):
            _OPS[device_type] = None
    return _OPS[device_type]


def backend(x):
    """'fa3' / 'aten' / None: what flash_fwd / flash_bwd use for tensors like `x`."""
    if x.dtype not in (torch.float16, torch.bfloat16):
        return None
    if x.device.type == "cuda" and x.shape[-1] <= 256 and _fa3():
        return "fa3"
    return "aten" if _ops(x.device.type) is not None else None


def available(x):
    """True if `x` (a q / k / v tensor) can go through flash_fwd / flash_bwd."""
    return backend(x) is not None


def flash_fwd(q, k, v):
    """-> (out (B, H, Sq, D), lse (B, H, Sq) fp32)."""
    if backend(q) == "fa3":
        return torch.ops.vsr_flash.fa3_fwd(q, k, v)
    r = _ops(q.device.type)[0](q, k, v)
    return r[0], r[1]


class _FlashAttn(torch.autograd.Function):
    """Dense attention through flash_fwd / flash_bwd (FA3 on H100)."""

    @staticmethod
    def forward(ctx, q, k, v):
        out, lse = flash_fwd(q, k, v)
        ctx.save_for_backward(q, k, v, out, lse)
        return out

    @staticmethod
    def backward(ctx, g):
        return flash_bwd(g, *ctx.saved_tensors)


def attention(q, k, v):
    """(B, H, S, D) dense attention with autograd, FA3 on H100; None if FA3 is not in use
    (the caller keeps its own SDPA / dispatch path)."""
    if backend(q) != "fa3":
        return None
    return _FlashAttn.apply(q, k, v)


def flash_bwd(grad_out, q, k, v, out, lse):
    """-> (dq, dk, dv). `out` / `lse` must come from flash_fwd with the same backend."""
    if backend(q) == "fa3":
        return torch.ops.vsr_flash.fa3_bwd(grad_out, q, k, v, out, lse)
    bwd = _ops(q.device.type)[1]
    grad_out = grad_out.contiguous()
    if q.device.type == "musa":
        empty = q.new_empty(0, dtype=torch.float32)
        rng = torch.zeros(2, dtype=torch.uint64, device=q.device)
        return bwd(grad_out, q, k, v, out, lse, empty, rng, 0.0, False)[:3]
    # dropout_p = 0: the philox seed / offset are never read; cum_seq_* = None -> dense path.
    seed = torch.zeros((), dtype=torch.int64, device=q.device)
    return bwd(grad_out, q, k, v, out, lse, None, None, q.shape[2], k.shape[2],
               0.0, False, seed, seed)
