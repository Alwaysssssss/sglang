# SPDX-License-Identifier: Apache-2.0
"""Optional SM89 FA2 kernel for one contiguous BF16 H3 sequence."""

import ctypes as ct
import logging

import torch

logger = logging.getLogger(__name__)

FORWARD_VARIANTS = ("no_lse", "head_major", "prefetch", "grouped")


class SM89Attention:
    # Select routes from shapes only. No online tuning in the denoising loop.
    long_kernel = None
    tuned = False
    variant = "base"

    def for_rows(self, rows, query_rows=None):
        if self.long_kernel is None:
            return self
        if self.tuned:
            # The last layer still reads all keys, but a short query suffix
            # can leave an entire wave of 256-row thread blocks underfilled.
            if rows < 24576 or (query_rows is not None and query_rows < 20480):
                return self
            return self.long_kernel
        return self.long_kernel if rows >= 98304 else self

    def __init__(
        self, path="/opt/faceswap-sm89.so", *, wide_kv=0, static=False, variant="base"
    ):
        if wide_kv not in (0, 32, 64):
            raise ValueError("SM89 wide attention requires a KV tile of 32 or 64")
        if variant != "base" and variant not in FORWARD_VARIANTS:
            raise ValueError(f"Unknown SM89 attention variant {variant!r}")
        # Only Wide32 retains Q in registers and has room for two K/V tiles.
        if variant == "prefetch" and wide_kv != 32:
            variant = "no_lse"
        self.variant = variant
        self.wide_kv = wide_kv
        self.static = static or variant != "base"
        self.library = ct.CDLL(str(path))
        prefix = "h3_bf16_sm89_static" if static else "h3_bf16_sm89"
        if variant != "base":
            prefix = f"h3_bf16_sm89_{variant}"
        tile = f"q256_n{wide_kv}" if wide_kv else "v1"
        self.launch = getattr(self.library, f"{prefix}_{tile}")
        self.launch.argtypes = [ct.c_int, ct.c_int] + [ct.c_void_p] * 6
        self.launch.restype = ct.c_int

    def __call__(self, q, k, v):
        head_major = self.variant == "head_major"
        if (
            q.ndim != 3
            or k.ndim != 3
            or q.shape[1:] != (56, 128)
            or k.shape[1:] != (56, 128)
            or k.shape != v.shape
            or not 0 < len(q) <= len(k) <= 1 << 20
            or not q.is_cuda
            or torch.cuda.get_device_capability(q.device) != (8, 9)
            or not q.is_contiguous()
            or any(
                not t.is_contiguous()
                and not (head_major and t.stride() == (128, len(k) * 128, 1))
                for t in (k, v)
            )
            or any(
                t.device != q.device
                or t.dtype != torch.bfloat16
                or t.requires_grad
                or t.data_ptr() % 16
                for t in (q, k, v)
            )
        ):
            return None

        # Keep the producer's logical [N,H,D] shape. A head-major producer
        # already has contiguous [H,N,D] planes, so the conversion is a view.
        n = len(k)
        with torch.cuda.device(q.device):
            if head_major:
                k = k.transpose(0, 1).contiguous()
                v = v.transpose(0, 1).contiguous()
            out = torch.empty_like(q)
            lse = None
            if self.variant == "base":
                lse = torch.empty((56, len(q)), device=q.device, dtype=torch.float32)
            status = self.launch(
                len(q),
                n,
                q.data_ptr(),
                k.data_ptr(),
                v.data_ptr(),
                out.data_ptr(),
                lse.data_ptr() if lse is not None else None,
                torch.cuda.current_stream().cuda_stream,
            )
            if status:
                raise RuntimeError(f"SM89 H3 attention launch failed (CUDA {status})")
            return out


def _startup_matches(result, ref, wide_kv):
    if result is None or result.shape != ref.shape or result.dtype != ref.dtype:
        return False
    if wide_kv != 64:
        return torch.equal(result.view(torch.int16), ref.view(torch.int16))
    # N=64 reorders the FP32 reduction and rounding of BF16 probabilities.
    # These limits apply only to the seeded startup probes, not real outputs.
    delta = result.float() - ref.float()
    return bool(
        (delta.abs().amax() <= 0.01) & (delta.norm() <= 0.002 * ref.float().norm())
    )


@torch.no_grad()
def install_sm89_attention(model, *, wide_kv=0, static=False, variant="base"):
    from flash_attn import flash_attn_varlen_func

    if not getattr(model, "_faceswap_invariants", False):
        return False
    if torch.cuda.get_device_capability() != (8, 9):
        return False
    try:
        widths = {"auto": (0, 32), "tuned": (0, 64)}.get(wide_kv, (wide_kv,))
        kernels = [
            SM89Attention(wide_kv=width, static=static, variant=variant)
            for width in widths
        ]
    except (OSError, AttributeError) as exc:
        logger.warning("Keeping FA2. Failed to load the H3 SM89 kernel. %s", exc)
        return False

    gen = torch.Generator(device="cuda").manual_seed(174)
    q, k, v = (
        torch.randn(1031, 56, 128, device="cuda", dtype=torch.bfloat16, generator=gen)
        for _ in range(3)
    )
    lengths = torch.tensor([0, len(k)], device="cuda", dtype=torch.int32)
    for query in (q, q[-257:]):
        cu_q = torch.tensor([0, len(query)], device=q.device, dtype=torch.int32)
        ref = flash_attn_varlen_func(query, k, v, cu_q, lengths, len(query), len(k))
        for width, kernel in zip(widths, kernels, strict=True):
            if not _startup_matches(kernel(query, k, v), ref, width):
                logger.warning(
                    "Keeping FA2. H3 SM89 attention startup comparison failed."
                )
                return False
    if len(kernels) == 2:
        kernels[0].long_kernel = kernels[1]
        kernels[0].tuned = wide_kv == "tuned"
    model._faceswap_sm89 = kernels[0]
    return True
