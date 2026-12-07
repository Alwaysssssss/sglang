"""Replay DiT configurations from frozen R1 latents and check every velocity."""

import argparse
import hashlib
import json
import os
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch

from sglang.multimodal_gen.runtime.wan21_vsr import model as m
from sglang.multimodal_gen.runtime.wan21_vsr import sparse_attn
from sglang.multimodal_gen.runtime.wan21_vsr.control import reference_attention


def sha(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().view(torch.uint8).numpy()).hexdigest()


def delta(x, ref):
    # BF16 hidden states can be larger than a GiB.
    x, ref = x.flatten(), ref.flatten()
    if x.dtype != ref.dtype or x.shape != ref.shape:
        raise ValueError(f"shape or dtype mismatch {x.shape}, {ref.shape}, {x.dtype}, {ref.dtype}")
    changed, max_abs, total = 0, 0.0, 0.0
    for i in range(0, x.numel(), 2**24):
        end = i + 2**24
        a, b = x[i:end], ref[i:end]
        if a.dtype == torch.bfloat16:
            changed += (a.view(torch.int16) != b.view(torch.int16)).sum().item()
        else:
            changed += (a != b).sum().item()
        err = (a.float() - b.float()).abs()
        max_abs = max(max_abs, err.max().item())
        total += err.sum(dtype=torch.float64).item()
    return dict(bitwise_equal=changed == 0, differing=changed, max_abs=max_abs, mae=total / x.numel())


def emit(out, **row):
    line = json.dumps(row)
    print(line, flush=True)
    with out.open("a") as f:
        f.write(line + "\n")


def capture_ops(model, scratch):
    """Capture actual kernels' inputs/outputs once, outside performance samples."""
    handles = []
    seen = set()

    def save(name, tensor):
        if name not in seen:
            torch.save(tensor.detach().to("cpu", copy=True).contiguous().clone(), scratch / f"{name}.pt")
            seen.add(name)

    block = model.blocks[0]

    def before_ffn(mod, args):
        if "ffn_x" not in seen:
            save("ffn_x", args[0])
            torch.save({k: v.cpu() for k, v in mod.state_dict().items()}, scratch / "ffn_weights.pt")

    handles.append(block.ffn.register_forward_pre_hook(before_ffn))
    handles.append(block.ffn.register_forward_hook(lambda mod, args, out: save("ffn_y", out)))
    handles.append(block.attn2.norm_q.register_forward_hook(lambda mod, args, out: save("cross_q", out)))
    handles.append(
        block.attn2.to_out[0].register_forward_pre_hook(lambda mod, args: save("cross_y", args[0]))
    )

    original = sparse_attn.self_attention

    def tapped(q, k, v, cfg, layer, state):
        kind = cfg.layer_kind(layer)
        if kind not in seen:
            for key, tensor in zip("qkv", (q, k, v)):
                save(f"{kind}_{key}", tensor)
        result = original(q, k, v, cfg, layer, state)
        if kind not in seen:
            save(f"{kind}_y", result)
            seen.add(kind)
        return result

    sparse_attn.self_attention = tapped

    def close():
        sparse_attn.self_attention = original
        for h in handles:
            h.remove()

    return close


def capture_projections(model, scratch):
    handles = []

    def attach(name, module, capture_input=False):
        def hook(mod, args, out):
            if capture_input:
                torch.save(args[0].detach().cpu(), scratch / f"{name}_x.pt")
            torch.save({k: v.cpu() for k, v in mod.state_dict().items()}, scratch / f"{name}_weights.pt")
            torch.save(out.detach().cpu(), scratch / f"{name}_y.pt")

        handles.append(module.register_forward_hook(hook))

    attach("patch", model.patch_embedding, True)
    attn = model.blocks[1].attn1
    for name in ("to_q", "to_k", "to_v"):
        attach(name, getattr(attn, name), capture_input=name == "to_q")

    def freeze_block(block, inputs):
        x, ctx, temb, rope = inputs
        torch.save((x.cpu(), ctx.cpu(), temb.cpu(), tuple(t.cpu() for t in rope)), scratch / "block_x.pt")
        torch.save({k: t.cpu() for k, t in block.state_dict().items()}, scratch / "block_weights.pt")

    handles.append(model.blocks[1].register_forward_pre_hook(freeze_block))

    def freeze_output(block, inputs, out):
        torch.save(out.cpu(), scratch / "block_y.pt")

    handles.append(model.blocks[1].register_forward_hook(freeze_output))
    # Capture three successive local blocks in addition to block 1. Each
    # block's output is also the next block's input.
    for i in (2, 3, 4):

        def save_weights(block, inputs, index=i):
            torch.save(
                {k: t.cpu() for k, t in block.state_dict().items()},
                scratch / f"local_block_{index}_weights.pt",
            )

        def save_output(block, inputs, out, index=i):
            torch.save(out.cpu(), scratch / f"local_block_{index}_y.pt")

        handles.append(model.blocks[i].register_forward_pre_hook(save_weights))
        handles.append(model.blocks[i].register_forward_hook(save_output))

    def save_last(block, inputs):
        # Just the final boundary input is needed to inspect post-attention
        # consumer trimming; its output is already constrained by velocity.
        torch.save(inputs[0].cpu(), scratch / "final_block_x.pt")

    handles.append(model.blocks[-1].register_forward_pre_hook(save_last))
    return lambda: [h.remove() for h in handles]


def profile(model):
    events, handles = {}, []

    def hook(name):
        def record(*args):
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            events.setdefault(name, []).append(event)

        return record

    for block in model.blocks:
        # Bracket the existing prefetch pre-hook on the computation stream.
        handles.append(block.register_forward_pre_hook(hook("offload_hook"), prepend=True))
        handles.append(block.register_forward_pre_hook(hook("offload_hook")))
        for name in ("attn1", "attn2", "ffn"):
            module = getattr(block, name)
            handles.append(module.register_forward_pre_hook(hook(name)))
            handles.append(module.register_forward_hook(hook(name)))
    for name in ("patch_embedding", "condition_embedder", "rope"):
        module = getattr(model, name)
        handles.append(module.register_forward_pre_hook(hook(name)))
        handles.append(module.register_forward_hook(hook(name)))

    def finish():
        for h in handles:
            h.remove()
        return {
            name: sum(a.elapsed_time(b) for a, b in zip(seq[::2], seq[1::2]))
            for name, seq in events.items()
        }

    return finish


@torch.no_grad()
def frozen_inputs(engine, trace, video):
    events = {
        (row["name"], row["index"]): row["data"]["sha256"]
        for row in map(json.loads, (trace / "trace.jsonl").read_text().splitlines())
        if isinstance(row["data"], dict) and "sha256" in row["data"]
    }

    def check(name, idx, tensor):
        actual = sha(tensor)
        if actual != events[name, idx]:
            raise ValueError(f"{name}.{idx} differs: {actual} != {events[name, idx]}")

    def load(name, idx):
        return torch.load(trace / f"{name}.{idx:04}.pt", weights_only=True, map_location="cuda:0")

    check("encode_prompt", 0, engine.prompt_embeds)
    reader = m.LQReader(video)
    inputs = {}
    for w in (0, 1):
        start, prefix = 7 * w, 2 * int(w > 0)
        lo, hi = m.latent_frames(start)
        pixels = m.fit_pixels(m.u8_to_bcfhw(reader.get(range(lo, hi)), "cuda"), (1440, 2508), (1440, 2560))
        clip = m.encode_clip_frame(
            engine.image_encoder,
            engine.image_processor,
            pixels[:, :, 0, :, :2508],
            engine.device,
            engine.dtype,
        )
        check("encode_clip_frame", w, clip)
        context = torch.cat(
            (engine.transformer.condition_embedder.image_embedder(clip), engine.projected_text), 1
        )
        lq = torch.cat([load("vae_encode", j) for j in range(start, start + 9)], 2)
        hist = load("bridge_step", 3 * w - 1)[:, :, -2:].to(engine.dtype) if w else None
        y = m.build_condition_latents(hist, lq, prefix)
        mask = m.build_cond_mask(1, 9, prefix, 180, 320, engine.device, engine.dtype)
        for s, (_, _, t) in enumerate(engine.steps):
            idx = 3 * w + s
            z = load("bridge_start", w) if s == 0 else load("bridge_step", idx - 1)
            if prefix:
                z[:, :, :prefix] = y[:, :, :prefix].float()
            x = m.build_model_input(z.to(engine.dtype), mask, y)
            check("build_model_input", idx, x)
            ts = m.per_frame_timestep(t, 1, 9, prefix)
            check("per_frame_timestep", idx, ts)
            inputs[w, s] = (x, ts, context)
    reader.close()
    return inputs, load


@torch.no_grad()
def run(args):
    cfg = m.parse_args(
        [
            "--model_path",
            args.model,
            "--base_transformer",
            args.teacher,
            "--lora_dir",
            args.student + "/lora",
            "--train_args",
            args.student + "/train_args.json",
            "--input",
            str(args.video),
            "--output",
            str(args.output),
        ]
    )
    cfg.res_bucket = "2k"
    cfg.pin_cpu_memory = True
    m.resolve_recipe(cfg)
    engine = m.Engine(cfg, torch.device("cuda:0"))
    inputs, load = frozen_inputs(engine, args.trace, args.video)
    kwargs = (
        {"fixed_text_context": engine.projected_text}
        if os.getenv("SGLANG_WAN21_VSR_WORKER_TEXT_KV") == "1"
        else {}
    )
    if args.capture_extra:
        for (w, s), tensors in inputs.items():
            torch.save(tuple(x.cpu() for x in tensors), args.capture_extra / f"window_{w}_{s}.pt")
    for chunk in args.chunks:
        engine.transformer.set_infer_chunk_tokens(chunk)
        for w in (0, 1):
            cache = {}
            for s in range(args.steps):
                idx = 3 * w + s
                capture = bool(args.capture and chunk == args.chunks[0] and w == s == 0)
                extra = bool(args.capture_extra and chunk == args.chunks[0] and w == s == 0)
                if capture:
                    args.capture.mkdir(exist_ok=True)
                    close = capture_ops(engine.transformer, args.capture)
                if extra:
                    close_extra = capture_projections(engine.transformer, args.capture_extra)
                timed = profile(engine.transformer) if args.profile and w == s == 1 else None
                x, ts, ctx = inputs[w, s]
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                managers = engine.transformer.layerwise_offload_managers
                before_h2d = sum(m.h2d_weight_bytes for m in managers)
                routes = {}
                t0 = time.monotonic()
                try:
                    with ExitStack() as taps:
                        if kwargs:

                            def count_projection(name):
                                def count(mod, inputs, out):
                                    routes[name] = routes.get(name, 0) + 1

                                return count

                            for layer in engine.transformer.blocks:
                                for label, proj in (
                                    ("text_v", layer.attn2.to_v),
                                    ("image_v", layer.attn2.add_v_proj),
                                ):
                                    taps.callback(
                                        proj.register_forward_hook(count_projection(label)).remove
                                    )
                        if os.getenv("SGLANG_WAN21_VSR_PACKED_QKV") == "1":
                            from sglang.multimodal_gen.runtime.wan21_vsr import transformer_wan

                            original = transformer_wan._adjacent_qkv

                            def record_view(tensors):
                                value = original(tensors)
                                if value is not None:
                                    routes["qkv_views"] = routes.get("qkv_views", 0) + 1
                                return value

                            taps.enter_context(patch.object(transformer_wan, "_adjacent_qkv", record_view))
                        if os.getenv("SGLANG_WAN21_VSR_STA_ROPE") == "1":
                            from sglang.multimodal_gen.runtime.wan21_vsr import rotary_kernel

                            pack = rotary_kernel.pack_rope

                            def record_pack(*args, **options):
                                routes["rope_sta"] = routes.get("rope_sta", 0) + 1
                                return pack(*args, **options)

                            taps.enter_context(patch.object(rotary_kernel, "pack_rope", record_pack))
                        out = engine.dit(
                            x,
                            ts,
                            ctx,
                            context_projected=True,
                            cross_kv_cache=cache,
                            return_dict=False,
                            **kwargs,
                        )[0]
                    torch.cuda.synchronize()
                finally:
                    if capture:
                        close()
                    if extra:
                        close_extra()
                elapsed = time.monotonic() - t0
                if capture:
                    torch.save(
                        [v.detach().cpu() for v in cache[engine.transformer.blocks[0]]],
                        args.capture / "cross_kv.pt",
                    )
                    (args.capture / "ready").touch()
                peak = torch.cuda.max_memory_allocated()
                ref = load("velocity", idx)
                metrics = delta(out, ref)
                if kwargs and idx == 0:
                    from sglang.multimodal_gen.runtime.wan21_vsr.transformer_wan import _identical_tail

                    tails = []
                    for block in engine.transformer.blocks:
                        k, v = cache[block][:2]
                        tails.append(_identical_tail(k, v))
                    routes["identical_text_suffixes"] = tails
                emit(
                    args.output,
                    chunk=chunk,
                    window=w,
                    step=s,
                    seconds=elapsed,
                    captured=capture or extra,
                    routes=routes,
                    h2d_bytes=sum(m.h2d_weight_bytes for m in managers) - before_h2d,
                    stage_ms=timed() if timed else {},
                    peak_gib=peak / 2**30,
                    sha256=sha(out),
                    **metrics,
                )
                if not metrics["bitwise_equal"] and not args.allow_difference:
                    raise RuntimeError("Velocity alignment failed")
                del out, ref
            del cache
            for manager in engine.transformer.layerwise_offload_managers:
                manager.release_all()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("trace", "video", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--model", default="/models/wan21")
    p.add_argument("--teacher", default="/models/teacher")
    p.add_argument("--student", default="/models/student")
    p.add_argument("--capture", type=Path)
    p.add_argument("--capture-extra", type=Path)
    p.add_argument("--steps", type=int, default=3, choices=[1, 2, 3])
    p.add_argument("--chunks", nargs="+", type=int, default=[28800, 14400, 43200])
    p.add_argument("--allow-difference", action="store_true")
    p.add_argument("--profile", action="store_true")
    with reference_attention():
        run(p.parse_args())
