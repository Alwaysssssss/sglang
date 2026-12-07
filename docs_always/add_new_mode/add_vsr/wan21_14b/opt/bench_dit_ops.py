"""Compare real captured R1 operators, independent of VAE, decoding or offload."""

import argparse
import math
import os
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from diffusers.models.attention_dispatch import dispatch_attention_fn

from bench_dit_frozen import delta, emit
from sta_direct_replay import frame_major_sta
from sglang.multimodal_gen.runtime.wan21_vsr.rotary_kernel import pack_rope
from sglang.multimodal_gen.runtime.wan21_vsr import sparse_attn as sparse
from sglang.multimodal_gen.runtime.wan21_vsr.control import reference_attention


def load(root, key):
    return torch.load(root / (key + ".pt"), map_location="cuda", weights_only=True)


def checked(args, name, call, ref, repeat=3):
    for rep in range(repeat + 1):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        wall = time.monotonic()
        start.record()
        out = call()
        stop.record()
        stop.synchronize()
        ms = start.elapsed_time(stop)
        elapsed = time.monotonic() - wall
        peak = torch.cuda.max_memory_allocated() - before
        if isinstance(ref, tuple):
            comparisons = [delta(a, b) for a, b in zip(out, ref, strict=True)]
            metrics = dict(
                bitwise_equal=all(row["bitwise_equal"] for row in comparisons),
                differing=sum(row["differing"] for row in comparisons),
                max_abs=max(row["max_abs"] for row in comparisons),
                per_output=comparisons,
            )
        else:
            metrics = delta(out, ref)
        emit(
            args.output,
            op=name,
            rep=rep,
            cold=rep == 0,
            ms=ms,
            wall_seconds=elapsed,
            extra_mib=peak / 2**20,
            **metrics,
        )
        del out


@triton.jit
def _branch(
    q,
    k_ptr,
    v_ptr,
    h,
    valid,
    N: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    col = tl.arange(0, BN)
    d = tl.arange(0, D)
    acc = tl.full([BM, D], 0, tl.float32)
    maxi = tl.full([BM], -float("inf"), tl.float32)
    denom = tl.full([BM], 0, tl.float32)
    for t in range(tl.cdiv(N, BN)):
        n = t * BN + col
        ptr = (n[:, None] * H + h) * D + d[None, :]
        k = tl.load(k_ptr + ptr, n[:, None] < N, 0)
        v = tl.load(v_ptr + ptr, n[:, None] < N, 0)
        score = tl.dot(q, tl.trans(k)) * (1.4426950408889634 * D ** (-0.5))
        score = tl.where(n[None, :] < N, score, -float("inf"))
        new_max = tl.maximum(maxi, tl.max(score, 1))
        old_scale = tl.exp2(maxi - new_max)
        p = tl.exp2(score - new_max[:, None])
        acc = acc * old_scale[:, None] + tl.dot(p.to(tl.bfloat16), v)
        denom = denom * old_scale + tl.sum(p, 1)
        maxi = new_max
    return (acc / denom[:, None]).to(tl.bfloat16)


@triton.jit
def _dual(
    q_ptr,
    kt,
    vt,
    ki,
    vi,
    out,
    M: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    NT: tl.constexpr,
    NI: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    h = tl.program_id(1)
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    ptr = (row[:, None] * H + h) * D + tl.arange(0, D)[None, :]
    q = tl.load(q_ptr + ptr, row[:, None] < M, 0)
    a = _branch(q, kt, vt, h, row < M, NT, H, D, BM, BN)
    b = _branch(q, ki, vi, h, row < M, NI, H, D, BM, BN)
    tl.store(out + ptr, a + b, row[:, None] < M)


def cross_attention(args):
    q = load(args.capture, "cross_q")
    ref = load(args.capture, "cross_y")
    k, v, ki, vi = load(args.capture, "cross_kv")
    q = q.unflatten(-1, k.shape[-2:]).contiguous()

    def branch(q, k, v):
        return dispatch_attention_fn(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, backend=None)

    matched = (k == k[:, -1:]).all((0, 2, 3)) & (v == v[:, -1:]).all((0, 2, 3))
    non_tail = (~matched).nonzero().flatten()
    start = int(non_tail.max()) + 1 if non_tail.numel() else 0
    pad = k.shape[1] - start
    emit(args.output, op="padding", n=pad)
    k_short, v_short = k[:, : start + 1].contiguous(), v[:, : start + 1].contiguous()
    bias = torch.zeros((1, 1, 1, start + 1), dtype=q.dtype, device=q.device)
    bias[..., -1] = math.log(pad)

    def folded(q):
        text = F.scaled_dot_product_attention(
            q.transpose(1, 2), k_short.transpose(1, 2), v_short.transpose(1, 2), attn_mask=bias
        )
        return (text.transpose(1, 2) + branch(q, ki, vi)).flatten(2)

    def dual(q):
        out = torch.empty_like(q)
        _, seq, heads, dim = q.shape
        _dual[(triton.cdiv(seq, 32), heads)](
            q,
            k.contiguous(),
            v.contiguous(),
            ki.contiguous(),
            vi.contiguous(),
            out,
            seq,
            heads,
            dim,
            k.shape[1],
            ki.shape[1],
            BM=32,
            BN=32,
            num_warps=4,
            num_stages=2,
        )
        return out.flatten(2)

    for n in (q.shape[1], q.shape[1] // 2):
        for name, call in (
            ("branches", lambda x: (branch(x, k, v) + branch(x, ki, vi)).flatten(2)),
            ("dual_kernel", dual),
            ("folded_padding", folded),
        ):
            checked(args, f"cross_{n}_{name}", lambda: call(q[:, :n]), ref[:, :n])


def ffn(args):
    from sglang.multimodal_gen.runtime.wan21_vsr.fp8_ffn import compiled_ffn, quantize_tensor

    x, ref, w = (load(args.capture, key) for key in ("ffn_x", "ffn_y", "ffn_weights"))
    wa, wb = (w[key + ".weight"] for key in ("net.0.proj", "net.2"))
    ba, bb = (w[key + ".bias"] for key in ("net.0.proj", "net.2"))

    def eager(x):
        return F.linear(F.gelu(F.linear(x, wa, ba), approximate="tanh"), wb, bb)

    wa8, sa = quantize_tensor(wa)
    wb8, sb = quantize_tensor(wb)

    def fp8(x):
        return compiled_ffn()(x, wa8.T, sa, ba, wb8.T, sb, bb)

    for name, fn in (
        ("bf16", eager),
        ("compiled_bf16", torch.compile(eager, options={"triton.cudagraphs": False})),
        ("compiled_fp8", fp8),
    ):
        try:
            checked(args, "ffn_" + name, lambda: fn(x), ref)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = fn(x)

            def replay():
                graph.replay()
                return out

            checked(args, "ffn_graph_" + name, replay, ref)
            del graph, out
        except (RuntimeError, torch._dynamo.exc.BackendCompilerFailed) as exc:
            emit(args.output, op="ffn_" + name, error=str(exc)[:3000])


def epilogues(args):
    from sglang.multimodal_gen.runtime.wan21_vsr.framewise_kernel import fused_norm_modulation
    from sglang.multimodal_gen.runtime.wan21_vsr.transformer_wan import _modulate

    x, ref, w = (load(args.capture, key) for key in ("ffn_x", "ffn_y", "ffn_weights"))
    wa, wb = (w[key + ".weight"] for key in ("net.0.proj", "net.2"))
    ba, bb = (w[key + ".bias"] for key in ("net.0.proj", "net.2"))
    for n in (28800, 14400):
        q = x[0, :n]
        expected = ref[:, :n]

        def separate():
            return F.linear(F.gelu(F.linear(q, wa, ba), approximate="tanh"), wb, bb).unsqueeze(0)

        def addmm_gelu():
            up = torch.ops.aten._addmm_activation(ba, q, wa.T, use_gelu=True)
            return F.linear(up, wb, bb).unsqueeze(0)

        checked(args, f"ffn_eager_{n}", separate, expected)
        checked(args, f"ffn_addmm_gelu_{n}", addmm_gelu, expected)
        # Collect kernel names once outside timed samples to distinguish a true
        # GEMM epilogue from a library fallback to a separate GELU launch.
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            addmm_gelu()
        emit(args.output, op=f"ffn_addmm_gelu_{n}_kernels",
             kernels=[e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA])
    del x, w, wa, wb, ba, bb, ref, q, expected

    x, _, temb, _ = load(args.capture, "block_x")
    table = load(args.capture, "block_weights")["scale_shift_table"]
    mod = table + temb.float()
    shift, scale = (mod.select(-2, i).contiguous().view(-1, x.shape[-1]) for i in (0, 1))
    x = x.contiguous()
    frames, channels = scale.shape
    rows = x.numel() // channels
    per = rows // frames
    shift, scale = (v.view(1, frames, 1, channels) for v in (shift, scale))

    def separate_norm():
        normalized = F.layer_norm(x.float(), (channels,), eps=1e-6).view(1, frames, per, channels)
        return _modulate(normalized, scale, shift, x.dtype).view_as(x)

    ref = load(args.capture, "to_q_x")
    checked(args, "norm_modulate_eager", separate_norm, ref)
    for warps in (4, 8):
        checked(args, f"norm_modulate_fused_w{warps}",
                lambda: fused_norm_modulation(x, scale, shift, num_warps=warps), ref)


def allocation_ops(args):
    from sglang.multimodal_gen.runtime.wan21_vsr.transformer_wan import WanRotaryPosEmbed

    x, _, _ = load(args.capture, "window_0_0")
    _, _, _, rope_ref = load(args.capture, "block_x")
    rope = WanRotaryPosEmbed(128, (1, 2, 2), 1024).to(x.device, dtype=rope_ref[0].dtype)
    checked(args, "rope_table_construct", lambda: rope(x), rope_ref)
    cache = {tuple(x.shape): rope(x)}
    checked(args, "rope_table_hit", lambda: cache[tuple(x.shape)], rope_ref)
    del cache, rope, rope_ref, x

    reference = load(args.capture, "block_y")
    # Each pre-existing chunk here models the result of cross-attention + FFN.
    # The live residual in the candidate provides this destination allocation.
    parts = [part.clone() for part in reference.split(28800, dim=1)]
    target = torch.empty_like(reference)
    offsets = [offset * 28800 for offset in range(len(parts))]

    def write_back():
        for offset, part in zip(offsets, parts):
            target[:, offset:offset + part.shape[1]].copy_(part)
        return target

    checked(args, "chunk_concat", lambda: torch.cat(parts, dim=1), reference)
    checked(args, "chunk_write_back", write_back, reference)


def projections(args):
    x, ref, w = (load(args.capture, key) for key in ("patch_x", "patch_y", "patch_weights"))
    stride = (1, 2, 2)

    def patch():
        return F.conv3d(x, w["weight"], w["bias"], stride)

    fixed = F.conv3d(x[:, 16:], w["weight"][:, 16:], stride=stride)

    def patch_split():
        dynamic = F.conv3d(x[:, :16], w["weight"][:, :16], stride=stride)
        return (dynamic.float() + fixed.float() + w["bias"].view(1, -1, 1, 1, 1)).to(x.dtype)

    checked(args, "patch", patch, ref)
    checked(args, "patch_split_hit", patch_split, ref)
    del x, ref, w, fixed

    x = load(args.capture, "to_q_x")
    names = ("to_q", "to_k", "to_v")
    weights = [load(args.capture, name + "_weights") for name in names]
    ref = tuple(load(args.capture, name + "_y") for name in names)
    combined_w = torch.cat([p["weight"] for p in weights])
    combined_b = torch.cat([p["bias"] for p in weights])

    def separate():
        return tuple(F.linear(x, p["weight"], p["bias"]) for p in weights)

    def fused():
        return F.linear(x, combined_w, combined_b).chunk(3, -1)

    # Frozen layer 1 provides the exact full-shape GEMMs. Only layer 0 has
    # invariant prefix activations in the real sampler.
    prefix = 2 * (x.shape[1] // 9)
    saved = tuple(t[:, :prefix].clone() for t in ref)

    def prefix_hit():
        return tuple(
            torch.cat((first, F.linear(x[:, prefix:], p["weight"], p["bias"])), dim=1)
            for first, p in zip(saved, weights)
        )

    checked(args, "qkv", separate, ref)
    checked(args, "qkv_fused", fused, ref)
    checked(args, "qkv_prefix_hit_shape", prefix_hit, ref)


def four_local(args):
    from sglang.multimodal_gen.runtime.wan21_vsr.transformer_wan import WanTransformerBlock

    grid = (9, 90, 160)
    cfg = sparse.SparseConfig(mode="sta", sta_tile=(8, 16), sta_kernel=(3, 3), global_pool=10)
    x, context, temb, rope = load(args.capture, "block_x")
    src, inverse, mask, sp, ngp = sparse.sta_plan(grid, cfg, x.device)
    blocks, refs = [], []
    for i in range(1, 5):
        stem = "block" if i == 1 else f"local_block_{i}"
        with torch.device("meta"):
            layer = WanTransformerBlock(5120, 13824, 40, "rms_norm_across_heads", True, 1e-6, 5120)
        layer.load_state_dict(load(args.capture, stem + "_weights"), assign=True)
        layer.attn1.processor.sparse = (cfg, 1, {"grid": grid, "batch_opt": True})
        blocks.append(layer.eval())
        refs.append(load(args.capture, stem + "_y"))

    def tile_attention(q, k, v, cfg, layer, state):
        def kv(z):
            frame_major = z.index_select(1, inverse)
            pooled = sparse.pool_tokens(frame_major, grid, cfg.global_pool)
            packed = torch.empty((1, 40, sp + ngp, 128), dtype=z.dtype, device=z.device)
            packed[:, :, :sp].copy_(z.transpose(1, 2))
            packed[:, :, sp : sp + pooled.shape[1]].copy_(pooled.transpose(1, 2))
            packed[:, :, sp + pooled.shape[1] :].zero_()
            return packed

        out = sparse._flex()(
            q.transpose(1, 2).contiguous(),
            kv(k),
            kv(v),
            block_mask=mask,
            kernel_options=sparse._kernel_options("STA", BACKEND="TRITON"),
        )
        return out.transpose(1, 2)

    for tiled in (False, True):
        # Keep two latent frames per FFN chunk in either layout.
        for block in blocks:
            block.infer_chunk_tokens = sp * 2 // grid[0] if tiled else 28800
        with ExitStack() as stack:
            if tiled:
                stack.enter_context(patch.object(sparse, "self_attention", tile_attention))
            cache = {}
            for rep in range(3):
                times = []
                start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                hidden = x.index_select(1, src[:sp]) if tiled else x
                angles = tuple(r.index_select(1, src[:sp]) for r in rope) if tiled else rope
                stop.record()
                stop.synchronize()
                times.append(start.elapsed_time(stop))
                for i, block in enumerate(blocks):
                    start.record()
                    hidden = block(hidden, context, temb, angles, cross_kv_cache=cache)
                    stop.record()
                    stop.synchronize()
                    times.append(start.elapsed_time(stop))
                    valid = hidden.index_select(1, inverse) if tiled else hidden
                    emit(
                        args.output,
                        op="four_local_layer",
                        tiled=tiled,
                        rep=rep,
                        layer=i + 1,
                        ms=times[-1],
                        **delta(valid, refs[i]),
                    )
                    del valid
                start.record()
                final = hidden.index_select(1, inverse) if tiled else hidden
                stop.record()
                stop.synchronize()
                times.append(start.elapsed_time(stop))
                emit(
                    args.output,
                    op="four_local_group",
                    tiled=tiled,
                    rep=rep,
                    ms=sum(times),
                    stages_ms=times,
                    **delta(final, refs[-1]),
                )
                del hidden, final


def host_int8(args):
    """Pack one entire real block, then count DMA, dequant and computation separately."""
    from sglang.multimodal_gen.runtime.wan21_vsr.transformer_wan import WanTransformerBlock

    x, ctx, temb, rope = load(args.capture, "block_x")
    reference = load(args.capture, "block_y")
    cpu = torch.load(args.capture / "block_weights.pt", map_location="cpu", weights_only=True)
    cfg = sparse.SparseConfig(mode="sta", sta_tile=(8, 16), sta_kernel=(3, 3), global_pool=10)
    with torch.device("meta"):
        block = WanTransformerBlock(5120, 13824, 40, "rms_norm_across_heads", True, 1e-6, 5120)
    block.eval()
    block.attn1.processor.sparse = (cfg, 1, {"grid": (9, 90, 160), "batch_opt": True})
    block.infer_chunk_tokens = 28800
    for compressed in (False, True):
        by_dtype, metadata = {}, {}
        for name, weight in cpu.items():
            scale = None
            if compressed and weight.ndim == 2:
                data = weight.float()
                scale = max(data.abs().amax().item(), 1e-12) / 127
                data = (data / scale).round().clamp(-127, 127).to(torch.int8)
            else:
                data = weight
            group = by_dtype.setdefault(data.dtype, [])
            offset = sum(part.numel() for part in group)
            metadata[name] = (data.dtype, offset, data.numel(), weight.shape, scale)
            group.append(data.flatten())
        pinned = {d: torch.cat(parts).pin_memory() for d, parts in by_dtype.items()}
        size = sum(buf.numel() * buf.element_size() for buf in pinned.values())
        del by_dtype
        for rep in range(4):
            t, h, u, c = (torch.cuda.Event(enable_timing=True) for _ in range(4))
            t.record()
            buffers = {d: buf.to("cuda", non_blocking=True) for d, buf in pinned.items()}
            h.record()
            state = {}
            for name, (dtype, offset, n, shape, scale) in metadata.items():
                weight = buffers[dtype][offset : offset + n].view(shape)
                if scale is not None:
                    weight = (weight.float() * scale).bfloat16()
                state[name] = weight
            block.load_state_dict(state, assign=True)
            u.record()
            out = block(x, ctx, temb, rope, cross_kv_cache={})
            c.record()
            c.synchronize()
            emit(
                args.output,
                op="host_int8" if compressed else "host_bf16",
                rep=rep,
                h2d_bytes=size,
                h2d_ms=t.elapsed_time(h),
                unpack_and_bind_ms=h.elapsed_time(u),
                block_ms=u.elapsed_time(c),
                ms=t.elapsed_time(c),
                **delta(out, reference),
            )
            del out, state, buffers


def regional_compile(args):
    from sglang.multimodal_gen.runtime.wan21_vsr.transformer_wan import WanTransformerBlock

    cfg = sparse.SparseConfig(
        mode="sta",
        sta_tile=(8, 16),
        sta_kernel=(3, 3),
        global_pool=10,
        global_every=5,
        global_keep=0.1,
        global_band=8,
    )
    x, ctx, temb, rope = load(args.capture, "block_x")
    ref = load(args.capture, "block_y")
    with torch.device("meta"):
        block = WanTransformerBlock(5120, 13824, 40, "rms_norm_across_heads", True, 1e-6, 5120)
    block.load_state_dict(load(args.capture, "block_weights"), assign=True)
    block.attn1.processor.sparse = (cfg, 1, {"grid": (9, 90, 160), "batch_opt": True})
    block.infer_chunk_tokens = 28800
    block.eval()
    cache = {}

    def eager():
        return block(x, ctx, temb, rope, cross_kv_cache=cache)

    checked(args, "block_eager", eager, ref)
    compiled = torch.compile(eager, options={"triton.cudagraphs": False})
    checked(args, "block_compiled", compiled, ref)


def rotary_pack(args):
    from sglang.multimodal_gen.runtime.wan21_vsr.transformer_wan import _apply_rotary_qk

    _, _, _, rope = load(args.capture, "block_x")
    weights = load(args.capture, "block_weights")
    q, k = (
        F.rms_norm(
            load(args.capture, "to_" + name + "_y"),
            (5120,),
            weights["attn1.norm_" + name + ".weight"],
            1e-6,
        ).unflatten(-1, (40, 128))
        for name in ("q", "k")
    )
    del weights
    cfg = sparse.SparseConfig(mode="sta", sta_tile=(8, 16), sta_kernel=(3, 3), global_pool=10)
    src, inv, _, sp, _ = sparse.sta_plan((9, 90, 160), cfg, q.device)

    def separate():
        qr, kr = _apply_rotary_qk(q, k, *rope)
        return (
            qr.transpose(1, 2).index_select(2, src[:sp]),
            kr.transpose(1, 2).index_select(2, src[:sp]),
            kr,
        )

    qr, kr = (load(args.capture, "local_" + name) for name in ("q", "k"))
    ref = (qr.transpose(1, 2).index_select(2, src[:sp]), kr.transpose(1, 2).index_select(2, src[:sp]), kr)
    del qr, kr
    checked(args, "rotary_then_pack", separate, ref)
    checked(args, "rotary_packed", lambda: pack_rope(q, k, rope, src, inv, sp), ref)


def attention(args):
    cfg = sparse.SparseConfig(
        mode="sta",
        sta_tile=(8, 16),
        sta_kernel=(3, 3),
        global_pool=10,
        global_every=5,
        global_keep=0.1,
        global_band=8,
    )
    grid = (9, 90, 160)
    for g in ((1, 3, 7), (3, 20, 34), grid):
        masks = []
        for direct in (0, 1):
            os.environ["SGLANG_WAN21_VSR_GEOMETRY_MASK"] = str(direct)
            torch.cuda.synchronize()
            t = time.monotonic()
            bm = sparse.sta_plan(g, cfg, torch.device("cuda:0"))[2]
            torch.cuda.synchronize()
            masks.append(bm)
            emit(args.output, op="first_sta_table", grid=g, direct=direct, seconds=time.monotonic() - t)
        eq = all(
            torch.equal(getattr(masks[0], key), getattr(masks[1], key))
            for key in ("kv_num_blocks", "kv_indices", "full_kv_num_blocks", "full_kv_indices")
        )
        emit(args.output, op="geometry_mask", grid=g, complete_forward_tables_equal=eq)
        if not eq:
            raise ValueError("geometry mask differs")
    for kind in ("local", "global"):
        q, k, v, ref = (load(args.capture, kind + "_" + key) for key in ("q", "k", "v", "y"))
        fn = sparse.sta_attention if kind == "local" else sparse.global_attention
        key = "VSR_FLEX_" + ("STA" if kind == "local" else "GLOBAL") + "_KERNEL_OPTIONS"
        configs = [
            ("default", "", "0"),
            ("64x64", '{"BLOCK_M":64,"BLOCK_N":64,"num_stages":2}', "0"),
            ("32x64", '{"BLOCK_M":32,"BLOCK_N":64,"num_stages":2}', "0"),
        ]
        if kind == "global":
            configs.append(("compact", "", "1"))
        for label, opts, compact in configs:
            os.environ[key] = opts
            os.environ["SGLANG_WAN21_VSR_COMPACT_MASK"] = compact
            try:
                checked(args, kind + "_" + label, lambda: fn(q, k, v, grid, cfg, batch_opt=True), ref)
            except (RuntimeError, torch._dynamo.exc.BackendCompilerFailed) as exc:
                emit(args.output, op=kind + "_" + label, error=str(exc)[:3000])
        os.environ[key] = ""
        os.environ["SGLANG_WAN21_VSR_COMPACT_MASK"] = "0"
        timeline = []

        def wrap(label, func):
            def timed(*a, **kw):
                t, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                t.record()
                value = func(*a, **kw)
                e.record()
                timeline.append((label, t, e))
                return value

            return timed

        get_flex = sparse._flex
        with ExitStack() as stack:
            stack.enter_context(
                patch.object(sparse, "_flex", lambda *a, **kw: wrap("flex_kernel", get_flex(*a, **kw)))
            )
            for part in ("_restore_token_order", "pool_tokens", "global_block_selection"):
                stack.enter_context(patch.object(sparse, part, wrap(part, getattr(sparse, part))))
            checked(args, kind + "_profile", lambda: fn(q, k, v, grid, cfg, batch_opt=True), ref, repeat=1)
        emit(args.output, op=kind + "_events", ms=[(name, t.elapsed_time(e)) for name, t, e in timeline])
        if kind == "local":
            for bm in (32, 64):
                checked(args, f"local_frame_major_{bm}", lambda: frame_major_sta(q, k, v, bm), ref)
        del q, k, v, ref


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    experiments = {
        "sparse": attention,
        "cross": cross_attention,
        "ffn": ffn,
        "epilogues": epilogues,
        "allocation_ops": allocation_ops,
        "projections": projections,
        "rotary": rotary_pack,
        "four_local": four_local,
        "block": regional_compile,
        "host_int8": host_int8,
    }
    p.add_argument("--ops", nargs="+", choices=list(experiments), default=list(experiments))
    a = p.parse_args()
    with torch.no_grad(), reference_attention():
        for name in a.ops:
            try:
                experiments[name](a)
            except Exception as exc:
                emit(a.output, op=name, error=repr(exc)[:4000])
                import traceback

                traceback.print_exc()
