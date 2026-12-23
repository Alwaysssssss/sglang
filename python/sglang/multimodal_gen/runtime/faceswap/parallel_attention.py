# SPDX-License-Identifier: Apache-2.0
"""Dense BF16 Ulysses attention for the L40S FaceSwap worker."""

import ctypes as ct
import logging

import torch
from flash_attn import flash_attn_func

from .sm89_attention import _startup_matches

logger = logging.getLogger(__name__)


def select_tile(sp, transport, rows):
    """Return (KV width, heads per transfer) for full queries only.

    None keeps the stock path. A width of 0 denotes 128x32, 32 and 64
    denote 256x32 and 256x64. Short SP2 clips only change FA2 grouping.
    """
    if (sp, transport) not in ((2, "torch"), (4, "p2p"), (8, "p2p")):
        return None
    if rows < 32768:
        if sp == 2 and rows >= 15360:
            return None, 2
        if sp == 4 and rows >= 26624:
            return 0, 1
        # A single 7-head transfer serializes both P2P directions with
        # attention. At 16k-32k rows, 3+3+1 hides most of that latency.
        if sp == 8 and rows >= 15360:
            return 0, 3
        return None
    if rows > 131072:
        return None
    # The wide query tile can fill 142 SMs per head until the 143rd
    # block spills into the next wave. Keep FA2's smaller KV tile on SP4.
    if rows <= 142 * 256:
        return {2: (64, 2), 4: (32, 2), 8: (32, 3)}[sp]
    if sp == 2:
        return 0, 2
    if sp == 4:
        return 0, 1
    if rows >= 114688:
        return (64 if rows >= 126976 else 0), 1
    return 0, (3 if rows < 65536 else 2)


class GroupAttention:
    """Forward only. Q/K/V are interleaved views of the local receive buffer."""

    def __init__(self, library, width):
        suffix = f"q256_n{width}" if width else "v1"
        self.launch = getattr(library, f"h3_bf16_sm89_sp_{suffix}")
        self.launch.argtypes = [ct.c_int] * 2 + [ct.c_void_p] * 5
        self.launch.restype = ct.c_int

    def __call__(self, q, k, v):
        if q.ndim != 3 or not q.is_cuda:
            return None
        rows, heads, dim = q.shape
        if (
            not 0 < rows <= 131072
            or heads not in (1, 2, 3)
            or dim != 128
            or torch.cuda.current_device() != q.device.index
            or any(
                t.device != q.device
                or t.dtype != torch.bfloat16
                or t.shape != q.shape
                or t.stride() != (3 * heads * 128, 128, 1)
                or t.requires_grad
                or t.data_ptr() % 16
                for t in (q, k, v)
            )
        ):
            return None
        out = q.new_empty(q.shape)
        status = self.launch(
            rows,
            heads,
            q.data_ptr(),
            k.data_ptr(),
            v.data_ptr(),
            out.data_ptr(),
            torch.cuda.current_stream().cuda_stream,
        )
        if status:
            raise RuntimeError(f"SM89 Ulysses attention launch failed (CUDA {status})")
        return out


@torch.no_grad()
def load_kernels(sp, path="/opt/faceswap-sm89.so"):
    # This dispatch table was measured specifically on L40S. Old P1-only
    # builds can stay mounted and will keep using the original FA2 path.
    for rank in range(sp):
        props = torch.cuda.get_device_properties(rank)
        if (props.major, props.minor, props.multi_processor_count) != (8, 9, 142):
            logger.warning("Keeping FA2. Unsupported H3 SP device %s", props.name)
            return None
    try:
        library = ct.CDLL(str(path))
        kernels = {w: GroupAttention(library, w) for w in (0, 32, 64)}
    except (OSError, AttributeError) as exc:
        logger.warning("Keeping FA2. Rebuild the H3 SM89 library for SP. %s", exc)
        return None
    # Small sequences can select a different FA2 kernel. Probe the actual
    # large-query path, including a single-head tail. Do not consume model RNG.
    with torch.cuda.device(0):
        gen = torch.Generator(device="cuda").manual_seed(9032)
        for heads in (1, 2, 3):
            q, k, v = torch.randn(
                33739, 3, heads, 128, device=0, dtype=torch.bfloat16, generator=gen
            ).unbind(1)
            ref = flash_attn_func(q[None], k[None], v[None], causal=False)[0]
            for width, kernel in kernels.items():
                if not _startup_matches(kernel(q, k, v), ref, width):
                    logger.warning("Keeping FA2. H3 SP attention startup check failed.")
                    return None
    return kernels


class AttentionPlan:
    """Request-local kernel and group selection for the 49 ordinary blocks."""

    def __init__(self, sp, transport, rows, kernels, stats):
        plan = select_tile(sp, transport, rows) if kernels else None
        self.groups = None
        self.kernel = None
        self.pack_heads = 0
        self.stats = stats
        stats.update(sp_attention="fa2", sp_kernel_calls=0, sp_kernel_fallbacks=0)
        if plan is None:
            return
        width, heads = plan
        count, tail = divmod(56 // sp, heads)
        self.groups = (heads,) * count + ((tail,) if tail else ())
        stats["sp_head_groups"] = self.groups
        # SP8's existing 3+3+1 pipeline at 32k-64k rows already hides
        # packing well enough that compiling the fused producer cost more
        # than it saved in a 29-step request. Longer clips pack 4-7 groups.
        if sp == 4 or (sp == 8 and not 32768 <= rows < 65536):
            self.pack_heads = heads
            stats["sp_packed_blocks"] = 0
        if width is not None:
            self.kernel = kernels[width]
            stats["sp_attention"] = f"256x{width}" if width else "128x32"

    def __call__(self, q, k, v):
        if self.kernel is not None:
            out = self.kernel(q, k, v)
            if out is not None:
                self.stats["sp_kernel_calls"] += 1
                return out
            self.stats["sp_kernel_fallbacks"] += 1
        return flash_attn_func(q[None], k[None], v[None], causal=False)[0]
