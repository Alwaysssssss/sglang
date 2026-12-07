"""Trainable sparse self-attention for the Wan DiT blocks (SDPA only, any device).

At 2K a window is 9 x 90 x 160 = 129,600 tokens and dense self-attention is ~84 % of a
block's training time. Two sparse layouts, both built from plain scaled_dot_product_attention
calls (FlashAttention on CUDA, the vendor flash kernel on MUSA), so the same code trains on
S5000 and runs inference on L20 / L40S:

  window  (plan A) every latent frame is cut into a grid of spatial windows of about
          --sparse_window tokens (h x w); a window spans ALL latent frames of the chunk
          (the prefix included) and attends densely inside itself. Odd layers move the
          window boundaries by half a window (Swin, without the cyclic roll: the edge
          windows are half size), so information crosses window edges layer by layer.
  topk    (plan B) tokens are grouped into query groups of about --sparse_group_tokens
          tokens; each group attends to the --sparse_keep fraction of KV tiles (one frame,
          about --sparse_tile tokens) with the highest mean-pooled q . k score, per head.

Both can also attend to a pooled copy of the whole chunk (--sparse_global_pool p: keys and
values averaged over p x p token patches of every frame), so every query keeps some global
context. --sparse_dense_every k keeps every k-th block (0, k, 2k, ...) dense.

Measured on S5000 at 2K (one layer's self-attention fwd + bwd, dense 3.77 s; one block's
linears are 0.74 s): window 3 x 4 + pool 10 is 8.8x faster, topk with 1440-token groups at
10 % kept is 3.3x. Training-free mask errors, the speed / granularity trade-off and why
a fine-grained top-k needs a real block-sparse kernel: /tmp/sparse_eval (2026-11-05).

The layout needs the token grid (frames, h, w), which the attention processor does not see:
WanTransformer3DModel.forward writes it into the shared `state` dict before running the
blocks, and checkpoint re-runs in the backward read it from there. The top-k selection is
recomputed from the same q / k in the re-run, so it is the same.

Sparse attention is selected by the model recipe (see
WanAttnProcessor). Selective checkpointing (wan21/sac.py) saves the windowed SDPA outputs
like it saves the dense one.
"""

import inspect
import json
import math
import os
from dataclasses import dataclass
from functools import cache

import torch
import torch.nn.functional as F

from . import flash_ops

MODES = ("dense", "window", "topk", "sta")
GLOBAL_BLOCK = 128   # sparse global layers: query / key block size (FlexAttention BlockMask)


@dataclass(frozen=True)
class SparseConfig:
    mode: str = "dense"
    window: tuple = (30, 40)     # window: target tokens per latent frame (h, w)
    shift: bool = True           # window: odd layers move the boundaries by half a window
    global_pool: int = 10        # both: p x p token patches pooled into global keys / values; 0 = off
    dense_every: int = 0         # keep blocks 0, k, 2k, ... dense; 0 = every block sparse
    keep: float = 0.10           # topk: fraction of KV tiles each query group attends to
    tile: tuple = (9, 8)         # topk: target KV tile (h, w) in tokens, one frame
    group_tokens: int = 1440     # topk: target query-group size in tokens
    global_every: int = 0        # blocks 0, k, 2k, ... are sparse GLOBAL layers (FlashVSR+); 0 = none
    global_keep: float = 0.10    # global layers: fraction of 128-token key blocks each query block keeps
    global_band: int = 8         # global layers: token rows per band of the block order (8 x 16 tiles at 2K)
    sta_tile: tuple = (8, 16)    # sta: spatial tile (h, w) in tokens; 8 x 16 = one 128-token kernel block
    sta_kernel: tuple = (3, 3)   # sta: tiles each query tile attends, (rows, cols), odd; all frames

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"sparse mode must be one of {MODES}, got {self.mode!r}")
        if min(self.window) < 1 or min(self.tile) < 1 or self.group_tokens < 1:
            raise ValueError("sparse window / tile / group sizes must be positive")
        if not 0 < self.keep <= 1:
            raise ValueError(f"sparse keep must be in (0, 1], got {self.keep}")
        if self.global_pool < 0 or self.dense_every < 0 or self.global_every < 0:
            raise ValueError("sparse global_pool / dense_every / global_every must be >= 0")
        if min(self.sta_tile) < 1 or min(self.sta_kernel) < 1 or self.sta_kernel[0] % 2 == 0 \
                or self.sta_kernel[1] % 2 == 0:
            raise ValueError("sparse sta_tile must be positive, sta_kernel positive and odd")
        if not 0 < self.global_keep <= 1 or self.global_band < 1:
            raise ValueError("sparse global_keep must be in (0, 1], global_band >= 1")

    def is_dense_layer(self, layer):
        return self.mode == "dense" or (self.dense_every > 0 and layer % self.dense_every == 0)

    def layer_kind(self, layer):
        """'dense' / 'global' (block-sparse top-k over the whole chunk) / 'local' (self.mode)."""
        if self.is_dense_layer(layer):
            return "dense"
        if self.global_every > 0 and layer % self.global_every == 0:
            return "global"
        return "local"

    def canonical_layer(self, layer):
        """The smallest layer index that runs the same attention as `layer` (kind and, for
        local layers, shift parity). The processors store this one, so torch.compile builds
        one graph per kind of layer instead of one per layer (it guards on the int)."""
        kind = self.layer_kind(layer)
        parity = kind == "local" and self.mode == "window" and self.shift
        for j in range(layer + 1):
            if self.layer_kind(j) == kind and (not parity or j % 2 == layer % 2):
                return j
        return layer

    @classmethod
    def from_args(cls, args):
        """From the --sparse_* fields of a train_sr_ar.py / infer_sr_ar.py namespace."""
        return cls(mode=args.sparse_attn, window=parse_hw(args.sparse_window), shift=args.sparse_shift,
                   global_pool=args.sparse_global_pool, dense_every=args.sparse_dense_every,
                   keep=args.sparse_keep, tile=parse_hw(args.sparse_tile),
                   group_tokens=args.sparse_group_tokens,
                   global_every=getattr(args, "sparse_global_every", 0) or 0,
                   global_keep=getattr(args, "sparse_global_keep", 0.10),
                   global_band=getattr(args, "sparse_global_band", 8),
                   sta_tile=parse_hw(getattr(args, "sparse_sta_tile", "8x16")),
                   sta_kernel=parse_hw(getattr(args, "sparse_sta_kernel", "3x3")))

    def describe(self):
        if self.mode == "dense":
            return "dense"
        common = (f"global pool {self.global_pool or 'off'}, dense every {self.dense_every or 'none'}"
                  + (f", sparse global every {self.global_every} (keep {self.global_keep:g} of "
                     f"{GLOBAL_BLOCK}-token blocks)" if self.global_every else ""))
        if self.mode == "sta":
            return (f"sta tile {self.sta_tile[0]}x{self.sta_tile[1]} tok, {self.sta_kernel[0]}x"
                    f"{self.sta_kernel[1]} tiles over all frames, {common}")
        if self.mode == "window":
            return (f"window {self.window[0]}x{self.window[1]} tok/frame"
                    f"{' + shifted' if self.shift else ''}, {common}")
        return (f"topk keep {self.keep:g} of {self.tile[0]}x{self.tile[1]} tiles, "
                f"query groups ~{self.group_tokens} tok, {common}")


def parse_hw(spec):
    """'30x40' -> (30, 40)."""
    h, w = (int(v) for v in str(spec).lower().split("x"))
    return h, w


_PLANS = {}


@torch.compiler.disable
def _cached(key, build):
    """Layout tables (token permutations, block masks) per grid, built once and reused.

    Runs outside torch.compile (wan21/speedup.py compiles every block): traced, the first
    forward would build the tables inside the graph while the checkpoint re-run of the same
    block finds them cached, so the two passes save different tensors and the backward fails
    with "Recomputed values ... have different metadata"."""
    plan = _PLANS.get(key)
    if plan is None:
        if len(_PLANS) > 256:   # mixed tiers produce a handful of grids; never grow without bound
            _PLANS.clear()
        plan = _PLANS[key] = build()
    return plan


# ── global context: keys / values pooled over p x p token patches ──

def pool_tokens(x, grid, p):
    """(B, S, H, D) frame-major tokens -> (B, F * ceil(h/p) * ceil(w/p), H, D) patch means.

    Plain reshape + sum (MUSA's avg_pool2d backward rejects bf16); edge patches are
    averaged over their real tokens only."""
    B, S, H, D = x.shape
    f, hg, wg = grid
    ph, pw = -(-hg // p), -(-wg // p)
    x = x.reshape(B, f, hg, wg, H, D)
    if pw * p != wg or ph * p != hg:
        x = F.pad(x, (0, 0, 0, 0, 0, pw * p - wg, 0, ph * p - hg))
    s = x.view(B, f, ph, p, pw, p, H, D).sum((3, 5), dtype=torch.float32)
    device = x.device
    def counts():
        ch = torch.full((ph,), p, device=device)
        cw = torch.full((pw,), p, device=device)
        ch[-1], cw[-1] = hg - (ph - 1) * p, wg - (pw - 1) * p
        return (ch[:, None] * cw[None, :]).view(1, 1, ph, pw, 1, 1)

    s = s / _cached(("pool_counts", hg, wg, p, str(device)), counts)
    return s.to(x.dtype).reshape(B, f * ph * pw, H, D)


# ── plan A: spatial windows over all frames ──

def _segments(n, size, shifted):
    """[lo, hi) pieces covering 0..n: round(n / size) near-equal pieces, or with `shifted`
    the same boundaries moved by half a piece (k + 1 pieces, the two edge pieces half size)."""
    k = max(1, round(n / size))
    bounds = [round(i * n / k) for i in range(k + 1)]
    if shifted and k > 1:
        bounds = [0] + [(bounds[i] + bounds[i + 1]) // 2 for i in range(k)] + [n]
    return [(a, b) for a, b in zip(bounds[:-1], bounds[1:]) if b > a]


def window_plan(grid, window, shifted, device):
    """([idx (n_windows, L) per window size], inverse permutation): token indices of every
    window, windows of the same size batched together; every token in exactly one window."""
    def build():
        f, hg, wg = grid
        tok = torch.arange(f * hg * wg).view(f, hg, wg)
        classes = {}
        for h0, h1 in _segments(hg, window[0], shifted):
            for w0, w1 in _segments(wg, window[1], shifted):
                classes.setdefault((h1 - h0, w1 - w0), []).append(tok[:, h0:h1, w0:w1].reshape(-1))
        idx = [torch.stack(v) for v in classes.values()]
        inv = torch.argsort(torch.cat([i.reshape(-1) for i in idx]))
        return [i.to(device) for i in idx], inv.to(device)
    return _cached(("window", grid, window, shifted, str(device)), build)


def _expand_global(g, B, n):
    """(B, Ng, H, D) -> (B * n, H, Ng, D), the same global tokens for each of n windows."""
    return g[:, None].expand(B, n, *g.shape[1:]).flatten(0, 1).transpose(1, 2)


def window_attention(q, k, v, grid, cfg, shifted):
    """q, k, v: (B, S, H, D), post-RoPE, frame-major tokens. Returns (B, S, H, D)."""
    B, S, H, D = q.shape
    idx_list, inv = window_plan(grid, cfg.window, shifted, q.device)
    if cfg.global_pool > 0:
        gk, gv = pool_tokens(k, grid, cfg.global_pool), pool_tokens(v, grid, cfg.global_pool)
    outs = []
    for idx in idx_list:
        n, L = idx.shape
        qw, kw, vw = (x[:, idx].flatten(0, 1).transpose(1, 2) for x in (q, k, v))   # (B*n, H, L, D)
        if cfg.global_pool > 0:
            kw = torch.cat([kw, _expand_global(gk, B, n)], 2)
            vw = torch.cat([vw, _expand_global(gv, B, n)], 2)
        o = F.scaled_dot_product_attention(qw, kw, vw)
        outs.append(o.transpose(1, 2).reshape(B, n * L, H, D))
    return torch.cat(outs, 1)[:, inv]


# ── plan B: top-k KV tiles per query group ──

def _divisors(n):
    return [d for d in range(1, n + 1) if n % d == 0]


def _closest_divisor(n, target):
    return min(_divisors(n), key=lambda d: (abs(math.log(d / target)), d))


@dataclass(frozen=True)
class TopkLayout:
    perm: torch.Tensor   # frame-major -> group-major token order (tiles contiguous in a group)
    inv: torch.Tensor
    tile_tokens: int     # L
    group_tiles: int     # G
    n_tiles: int         # NT
    kb: int              # KV tiles kept per query group


def topk_layout(grid, cfg, device):
    """KV tiles of (1, th, tw) tokens and query groups of (1, gh x th, gw x tw), every size an
    exact divisor of the grid (the closest one to the target), so all tiles and all groups
    are the same size and one batched SDPA covers them."""
    def build():
        f, hg, wg = grid
        th, tw = _closest_divisor(hg, cfg.tile[0]), _closest_divisor(wg, cfg.tile[1])
        nh, nw = hg // th, wg // tw
        L = th * tw
        gh, gw = min(((a, b) for a in _divisors(nh) for b in _divisors(nw)),
                     key=lambda ab: (abs(math.log(ab[0] * ab[1] * L / cfg.group_tokens)),
                                     abs(math.log(ab[0] * th / (ab[1] * tw)))))
        tok = torch.arange(f * hg * wg).view(f, nh // gh, gh, th, nw // gw, gw, tw)
        perm = tok.permute(0, 1, 4, 2, 5, 3, 6).reshape(-1)
        n_tiles = f * nh * nw
        kb = min(n_tiles, max(1, round(cfg.keep * n_tiles)))
        return TopkLayout(perm.to(device), torch.argsort(perm).to(device), L, gh * gw, n_tiles, kb)
    return _cached(("topk", grid, cfg.tile, cfg.group_tokens, cfg.keep, str(device)), build)


def _bh(x):
    """(B, S, H, D) -> (B * H, S, D)."""
    B, S, H, D = x.shape
    return x.transpose(1, 2).reshape(B * H, S, D)


def topk_attention(q, k, v, grid, cfg):
    """q, k, v: (B, S, H, D), post-RoPE, frame-major tokens. Returns (B, S, H, D)."""
    B, S, H, D = q.shape
    lay = topk_layout(grid, cfg, q.device)
    L, G, NT = lay.tile_tokens, lay.group_tiles, lay.n_tiles
    ng = NT // G
    qp, kp, vp = (_bh(x).index_select(1, lay.perm) for x in (q, k, v))
    qg = qp.view(B * H, ng, G * L, D)
    with torch.no_grad():
        score = torch.einsum("bgd,bkd->bgk", qg.mean(2, dtype=torch.float32),
                             kp.view(B * H, NT, L, D).mean(2, dtype=torch.float32))
        sel = score.topk(lay.kb, -1).indices                                       # (BH, ng, kb)
        tok = (sel[..., None] * L + torch.arange(L, device=q.device)).flatten(-2)    # (BH, ng, kb*L)
    if cfg.global_pool > 0:
        gk, gv = (_bh(pool_tokens(x, grid, cfg.global_pool)) for x in (k, v))
        kp, vp = torch.cat([kp, gk], 1), torch.cat([vp, gv], 1)
        n_g = gk.shape[1]
        tok = torch.cat([tok, (S + torch.arange(n_g, device=q.device)).expand(B * H, ng, n_g)], -1)
    o = gather_attention(qg, kp, vp, tok)
    return o.reshape(B * H, S, D).index_select(1, lay.inv).view(B, H, S, D).transpose(1, 2)


# ── gathered attention: query group g attends to keys kx[tok[g]] ──

def _chunk(qg, tok, kx):
    """Query groups per gather: keep the gathered K + V of one chunk near 2 GiB."""
    BH, ng = qg.shape[:2]
    per_group = 2 * BH * tok.shape[-1] * qg.shape[-1] * kx.element_size()
    return max(1, min(ng, int(2 ** 31 // per_group)))


def _gather(x, tok):
    """x (BH, S', D), tok (BH, c, Lk) -> (BH, c, Lk, D)."""
    return x[torch.arange(x.shape[0], device=x.device)[:, None, None], tok]


class _GatherAttn(torch.autograd.Function):
    """Chunked gather + SDPA without keeping a graph: the backward re-gathers each chunk and
    index_add-s the K / V gradients into one fp32 buffer, so memory stays at one chunk."""

    @staticmethod
    def forward(ctx, qg, kx, vx, tok, chunk):
        flash = flash_ops.available(qg)
        outs, lses = [], []
        for s in range(0, qg.shape[1], chunk):
            sl = slice(s, s + chunk)
            qc, kc, vc = qg[:, sl].contiguous(), _gather(kx, tok[:, sl]), _gather(vx, tok[:, sl])
            if flash:
                o, lse = flash_ops.flash_fwd(qc, kc, vc)
                lses.append(lse)
            else:
                o = F.scaled_dot_product_attention(qc, kc, vc)
            outs.append(o)
        out = torch.cat(outs, 1)
        ctx.flash, ctx.chunk = flash, chunk
        ctx.save_for_backward(qg, kx, vx, tok, out, torch.cat(lses, 1) if flash else out.new_empty(0))
        return out

    @staticmethod
    def backward(ctx, gout):
        qg, kx, vx, tok, out, lse = ctx.saved_tensors
        BH, Sx, D = kx.shape
        dq = torch.empty_like(qg)
        dk = torch.zeros(BH * Sx, D, device=kx.device, dtype=torch.float32)
        dv = torch.zeros_like(dk)
        base = (torch.arange(BH, device=kx.device) * Sx)[:, None, None]
        for s in range(0, qg.shape[1], ctx.chunk):
            sl = slice(s, s + ctx.chunk)
            tc = tok[:, sl]
            qc, kc, vc, gc = qg[:, sl].contiguous(), _gather(kx, tc), _gather(vx, tc), gout[:, sl].contiguous()
            if ctx.flash:
                gq, gk, gv = flash_ops.flash_bwd(gc, qc, kc, vc, out[:, sl].contiguous(), lse[:, sl].contiguous())
            else:
                with torch.enable_grad():
                    qc, kc, vc = (x.detach().requires_grad_(True) for x in (qc, kc, vc))
                    gq, gk, gv = torch.autograd.grad(F.scaled_dot_product_attention(qc, kc, vc), (qc, kc, vc), gc)
            dq[:, sl] = gq
            flat = (base + tc).reshape(-1)
            dk.index_add_(0, flat, gk.reshape(-1, D).float())
            dv.index_add_(0, flat, gv.reshape(-1, D).float())
        return dq, dk.view_as(kx).to(kx.dtype), dv.view_as(vx).to(vx.dtype), None, None


def gather_attention(qg, kx, vx, tok):
    """qg (BH, ng, Lq, D); kx, vx (BH, S', D); tok (BH, ng, Lk) -> (BH, ng, Lq, D)."""
    chunk = _chunk(qg, tok, kx)
    if torch.is_grad_enabled() and any(x.requires_grad for x in (qg, kx, vx)):
        return _GatherAttn.apply(qg, kx, vx, tok, chunk)
    outs = [F.scaled_dot_product_attention(qg[:, s:s + chunk], _gather(kx, tok[:, s:s + chunk]),
                                           _gather(vx, tok[:, s:s + chunk]))
            for s in range(0, qg.shape[1], chunk)]
    return torch.cat(outs, 1)


# ── sparse global layers: block-sparse top-k over the whole chunk (FlexAttention) ──
#
# FlashVSR+ (2610.17552) keeps one sparse GLOBAL attention block every 5 DiT blocks and makes
# the rest local. Here a global layer reorders the chunk's tokens into bands of `global_band`
# rows (column-major inside a band, so consecutive 128 tokens are an 8 x 16 tile when the band
# is 8 rows), cuts that order into 128-token blocks, scores every (query block, key block) pair
# by mean-pooled q . k and lets each query block attend its top `global_keep` fraction of key
# blocks over ALL frames (its own block always included). The block mask is defined on this
# order, not on a kernel's tiling, so FlexAttention's Triton backend runs the same mask on
# H100 (training) and L20 / L40S (sm89, inference). The FA4 backend (BACKEND="FLASH") is NOT
# used: on torch 2.11 / flash-attn-4 4.0.0b38 it returns wrong outputs when the length is not
# a multiple of 128 and is 5x slower than Triton on this mask (H100, 2026-11-06).

_FLEX = {}


def _flex(dynamic=False):
    """Compiled flex_attention.

    Training sees a new sequence length on almost every step (whole frames of any aspect ratio,
    short windows). A static compile builds one graph per length, and after dynamo's
    recompile_limit (8 by default) it stops compiling and runs flex_attention EAGERLY, whose
    backward materialises the dense S x S scores: the 480 smoke ran out of memory at step 53
    that way (12.4 GiB for one 14k-token layer; 62 GiB at 8k tokens in isolation).

    The global layers use dynamic=True: one graph for every length, same speed (H100, 12
    480-tier lengths), no fallback. STA stays static, because its FA4 backend (2x faster than
    Triton) does not take dynamic shapes; its lengths are padded to whole tiles (84 distinct
    padded lengths at 480, 19 at 720, 8 at 2K), so the recompile limit is raised well past that.
    The limit is per compiled function, so it does not let other code recompile without bound
    any more than before."""
    import torch._dynamo
    from torch.nn.attention.flex_attention import flex_attention
    if torch.compiler.is_compiling():
        # Inside a compiled block (training): dynamo traces flex_attention itself. Do NOT
        # build and cache the torch.compile wrapper here -- created mid-trace it is a no-op,
        # and the later eager-block call (validation, wan21/speedup.eager_blocks) then ran
        # the unfused flex that materialises the dense S x S scores (2.5 TB at 2K).
        return flex_attention
    if dynamic not in _FLEX:
        torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 256)
        torch._dynamo.config.accumulated_recompile_limit = max(
            torch._dynamo.config.accumulated_recompile_limit, 4096)
        _FLEX[dynamic] = torch.compile(flex_attention, dynamic=dynamic)
    return _FLEX[dynamic]


def band_order(grid, band, device):
    """(perm, inv): frame-major -> banded order (frame, band, column, row in band)."""
    def build():
        f, hg, wg = grid
        tok = torch.arange(f * hg * wg).view(f, hg, wg)
        parts = [tok[:, r0:r0 + band].permute(0, 2, 1).reshape(f, -1) for r0 in range(0, hg, band)]
        perm = torch.cat(parts, 1).reshape(-1)
        return perm.to(device), torch.argsort(perm).to(device)
    return _cached(("band", grid, band, str(device)), build)


def _block_means(x, nb):
    """(B, H, S, D) -> (B, H, nb, D) fp32 means over GLOBAL_BLOCK tokens (last block: real ones)."""
    B, H, S, D = x.shape
    pad = nb * GLOBAL_BLOCK - S
    # The R1 global layers need only 64 padding tokens. Reducing the full
    # blocks through a view avoids copying the 1.24 GiB input to append that tail.
    # Keep the padded 128-token reduction and tensor division for the tail.
    if (x.shape == (1, 40, 129600, 128) and x.dtype == torch.bfloat16
            and x.is_cuda and x.is_contiguous() and not torch.is_grad_enabled()
            and torch.cuda.get_device_capability(x.device) == (8, 9)):
        split = (nb - 1) * GLOBAL_BLOCK
        prefix = x[:, :, :split].view(B, H, nb - 1, GLOBAL_BLOCK, D)
        tail = F.pad(x[:, :, split:], (0, 0, 0, pad)).view(B, H, 1, GLOBAL_BLOCK, D)
        s = torch.cat((prefix.sum(3, dtype=torch.float32), tail.sum(3, dtype=torch.float32)), dim=2)
    else:
        s = F.pad(x, (0, 0, 0, pad)).view(B, H, nb, GLOBAL_BLOCK, D).sum(3, dtype=torch.float32)
    cnt = torch.full((nb,), GLOBAL_BLOCK, device=x.device, dtype=torch.float32)
    cnt[-1] = GLOBAL_BLOCK - pad
    return s / cnt[:, None]


def global_block_selection(q, k, keep):
    """q, k (B, H, S, D) in banded order -> (counts (B, H, nb) int32, kv block indices (B, H, nb, kb))."""
    nb = -(-q.shape[2] // GLOBAL_BLOCK)
    kb = min(nb, max(1, round(keep * nb)))
    with torch.no_grad():
        score = _block_means(q, nb) @ _block_means(k, nb).transpose(-1, -2)    # (B, H, nb, nb)
        score.diagonal(dim1=-2, dim2=-1).fill_(float("inf"))                    # own block always in
        idx = score.topk(kb, -1).indices.sort(-1).values.to(torch.int32)
    cnt = torch.full(idx.shape[:-1], kb, device=q.device, dtype=torch.int32)
    return cnt, idx


@cache
def _supports_forward_only_mask():
    from torch.nn.attention.flex_attention import BlockMask

    return "compute_q_blocks" in inspect.signature(BlockMask.from_kv_blocks).parameters


def _restore_token_order(attention, inverse, batch_opt):
    # BSHD lets the output projection flatten (H, D) as a view. The previous
    # BHSD gather followed by transpose needed another entire activation copy.
    if (
        batch_opt
        and not torch.is_grad_enabled()
        and attention.is_cuda and torch.version.cuda is not None
        and attention.dtype == torch.bfloat16
        and attention.shape[:2] == (1, 40) and attention.shape[3] == 128
        and attention.stride(3) == 1 and inverse.numel() == 129600
        and torch.cuda.get_device_capability(attention.device) == (8, 9)
    ):
        from .sparse_layout_kernel import restore_token_order

        return restore_token_order(attention, inverse)
    return attention.index_select(2, inverse).transpose(1, 2)


def global_attention(q, k, v, grid, cfg, *, batch_opt=False):
    """q, k, v: (B, S, H, D), post-RoPE, frame-major tokens. Returns (B, S, H, D)."""
    from torch.nn.attention.flex_attention import BlockMask
    B, S, H, D = q.shape
    perm, inv = band_order(grid, cfg.global_band, q.device)
    qp, kp, vp = (x.transpose(1, 2).index_select(2, perm) for x in (q, k, v))      # (B, H, S, D)
    cnt, idx = global_block_selection(qp, kp, cfg.global_keep)
    nb = cnt.shape[-1]
    # The transposed Q index is only consumed by the attention backward kernel.
    options = {}
    if not torch.is_grad_enabled() and _supports_forward_only_mask():
        options["compute_q_blocks"] = False
    if options and os.environ.get("SGLANG_WAN21_VSR_COMPACT_MASK") == "1":
        full_idx = idx
    else:
        full_idx = torch.zeros(*cnt.shape, nb, device=q.device, dtype=torch.int32)
        full_idx[..., :idx.shape[-1]] = idx
    bm = BlockMask.from_kv_blocks(
        cnt, full_idx, BLOCK_SIZE=GLOBAL_BLOCK, seq_lengths=(S, S), **options
    )
    o = _flex(dynamic=True)(qp, kp, vp, block_mask=bm, kernel_options=_kernel_options("GLOBAL"))
    return _restore_token_order(o, inv, batch_opt)


# ── sliding tile attention (STA, 2502.04507), spatial only, all frames ──
#
# Every frame is padded to whole tiles of sta_tile tokens and the tokens are reordered tile by
# tile, so one tile is one kernel block (8 x 16 = 128 at 2K). A query tile attends the
# sta_kernel tiles around it in every frame of the chunk; at the frame edge the tile window is
# clamped inside the grid (STA), so every query sees the same number of keys and there are no
# half-full blocks. Unlike the cut windows of `window` there are no window edges: neighbouring
# tiles share most of their keys. Plus the pooled global tokens, like the other layouts.
# FlexAttention: FA4 backend (BACKEND="FLASH") on sm90 -- the padded lengths are multiples of
# 128, where it matches the Triton backend -- and Triton elsewhere (L20 / L40S).

def sta_plan(grid, cfg, device):
    """Gather indices for local and global slots, inverse permutation, mask and lengths."""
    direct = (not torch.is_grad_enabled() and math.prod(cfg.sta_tile) == 128
              and os.environ.get("SGLANG_WAN21_VSR_GEOMETRY_MASK") == "1"
              and _supports_forward_only_mask())
    def build():
        from torch.nn.attention.flex_attention import create_block_mask
        f, hg, wg = grid
        th, tw = cfg.sta_tile
        nth, ntw = -(-hg // th), -(-wg // tw)
        kh, kw = min(cfg.sta_kernel[0], nth), min(cfg.sta_kernel[1], ntw)
        rh, rw = kh // 2, kw // 2
        hp, wp = nth * th, ntw * tw
        pad_idx = torch.full((f, hp, wp), -1, dtype=torch.long)
        pad_idx[:, :hg, :wg] = torch.arange(f * hg * wg).view(f, hg, wg)
        perm = pad_idx.view(f, nth, th, ntw, tw).permute(0, 1, 3, 2, 4).reshape(-1)
        sp = perm.numel()
        pos = torch.arange(sp)
        rem = pos % (nth * ntw * th * tw)
        tile = rem // (th * tw)
        tr, tc = tile // ntw, tile % ntw
        valid = perm >= 0
        ch, cw = tr.clamp(rh, max(rh, nth - 1 - rh)), tc.clamp(rw, max(rw, ntw - 1 - rw))
        ng = 0
        if cfg.global_pool > 0:
            p = cfg.global_pool
            ng = f * (-(-hg // p)) * (-(-wg // p))
        ngp = -(-ng // 128) * 128
        tr_d, tc_d, valid_d, ch_d, cw_d = (x.to(device) for x in (tr, tc, valid, ch, cw))

        def mask_mod(b, h, qi, ki):
            is_g = ki >= sp
            kk = torch.where(is_g, 0, ki)
            local = ((tr_d[kk] - ch_d[qi]).abs() <= rh) & ((tc_d[kk] - cw_d[qi]).abs() <= rw) & valid_d[kk]
            return torch.where(is_g, ki - sp < ng, local)

        if direct:
            from torch.nn.attention.flex_attention import BlockMask

            # Each tile is exactly one 128-token attention block. Every query
            # within it has the same neighbours, including padded query rows.
            qr, qc = ch_d[::128, None], cw_d[::128, None]
            neighbours = ((tr_d[None, ::128] - qr).abs() <= rh) & ((tc_d[None, ::128] - qc).abs() <= rw)
            key_valid = valid_d.view(-1, 128).sum(-1)
            local = neighbours * key_valid
            pooled = (ng - torch.arange(0, ngp, 128, device=device)).clamp(0, 128)
            counts = torch.cat((local, pooled.expand(local.shape[0], -1)), -1)

            def ordered(mask):
                rows = mask.to(torch.int32)[None, None]
                return rows.sum(-1, dtype=torch.int32), rows.argsort(dim=-1, descending=True, stable=True).int()

            bm = BlockMask.from_kv_blocks(*ordered((counts > 0) & (counts < 128)),
                                          *ordered(counts == 128), BLOCK_SIZE=128, mask_mod=mask_mod,
                                          seq_lengths=(sp, sp + ngp), compute_q_blocks=False)
        else:
            # The compiled builder avoids materialising a token-level dense mask.
            bm = torch.compile(create_block_mask)(mask_mod, None, None, sp, sp + ngp, device=device,
                                                  BLOCK_SIZE=128)
        inv = torch.empty(f * hg * wg, dtype=torch.long)
        inv[perm[valid]] = pos[valid]                        # real token -> its padded position
        # The mask uses valid_d for padded keys. Gather valid placeholders
        # there and reserve the global suffix before allocating K/V.
        src = F.pad(perm.clamp_min(0), (0, ngp)) if ngp else perm.clamp_min(0)
        return src.to(device), inv.to(device), bm, sp, ngp
    return _cached(("sta", grid, cfg.sta_tile, cfg.sta_kernel, cfg.global_pool, str(device), direct), build)


def _sta_backend(device):
    return "FLASH" if device.type == "cuda" and torch.cuda.get_device_capability(device) == (9, 0) else "TRITON"


def _kernel_options(kind=None, **base):
    """`base` + the JSON dict in VSR_FLEX_KERNEL_OPTIONS (None if both are empty). For the Triton
    backend on sm89 (L20 / L40S, ~100 KB shared memory per SM vs 228 KB on H100): if a flex
    kernel fails with "out of resource: shared memory", set e.g.
    VSR_FLEX_KERNEL_OPTIONS='{"BLOCK_M": 64, "BLOCK_N": 64, "num_stages": 2}'. Tiles only, the
    mask (and so the result) is unchanged."""
    extra = os.environ.get("VSR_FLEX_KERNEL_OPTIONS", "")
    scoped = os.environ.get(f"VSR_FLEX_{kind}_KERNEL_OPTIONS", "") if kind else ""
    opts = {**base, **(json.loads(extra) if extra else {}), **(json.loads(scoped) if scoped else {})}
    return opts or None


def sta_attention(q, k, v, grid, cfg, *, batch_opt=False, rotary_emb=None):
    """q, k, v: (B, S, H, D), post-RoPE, frame-major tokens. Returns (B, S, H, D)."""
    B, S, H, D = q.shape
    src, inv, bm, sp, ngp = sta_plan(grid, cfg, q.device)
    def append_pooled(packed, x):
        if ngp:
            pooled = pool_tokens(x, grid, cfg.global_pool).transpose(1, 2)
            end = sp + pooled.shape[2]
            packed[:, :, sp:end].copy_(pooled)
            packed[:, :, end:].zero_()
        return packed

    if rotary_emb is None:
        qp = q.transpose(1, 2).index_select(2, src[:sp])
        kp = k.transpose(1, 2).index_select(2, src)
    else:
        from .rotary_kernel import pack_rope

        qp, kp, k = pack_rope(q, k, rotary_emb, src, inv, sp, suffix=ngp)
    kp = append_pooled(kp, k)
    vp = append_pooled(v.transpose(1, 2).index_select(2, src), v)
    o = _flex()(qp, kp, vp, block_mask=bm, kernel_options=_kernel_options("STA", BACKEND=_sta_backend(q.device)))
    return _restore_token_order(o, inv, batch_opt)


# ── entry point (WanAttnProcessor, self-attention of the sparse blocks) ──

def self_attention(query, key, value, cfg, layer, state):
    """Drop-in for the self-attention dispatch call, layout (B, S, H, D)."""
    grid = state["grid"]
    if grid is None or grid[0] * grid[1] * grid[2] != query.shape[1]:
        raise RuntimeError(f"sparse attention: token grid {grid} does not match {query.shape[1]} tokens "
                           "(WanTransformer3DModel.forward sets it; was the block called directly?)")
    if cfg.layer_kind(layer) == "global":
        return global_attention(query, key, value, grid, cfg, batch_opt=state.get("batch_opt", False))
    if cfg.mode == "window":
        return window_attention(query, key, value, grid, cfg, shifted=cfg.shift and layer % 2 == 1)
    if cfg.mode == "sta":
        return sta_attention(query, key, value, grid, cfg, batch_opt=state.get("batch_opt", False))
    return topk_attention(query, key, value, grid, cfg)
