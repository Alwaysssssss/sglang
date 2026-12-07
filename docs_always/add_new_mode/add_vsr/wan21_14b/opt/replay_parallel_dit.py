"""Replay two-card FFN tensor parallelism and Ulysses token/head exchanges on captured R1 layer inputs."""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from sglang.multimodal_gen.runtime.wan21_vsr import sparse_attn as sparse
from sglang.multimodal_gen.runtime.wan21_vsr.control import reference_attention
from replay_parallel_decode import synchronize


def load(root, key):
    return torch.load(root / f"{key}.pt", weights_only=True, map_location="cpu", mmap=True)


def compare(out, ref):
    """Compare in row chunks to bound temporary fp32 memory. Includes every element."""
    ref = ref.reshape(-1)
    out = out.contiguous().view(-1)
    if out.shape != ref.shape:
        raise ValueError(f"output shape mismatch {out.shape} vs {ref.shape}")
    total = peak = unequal = 0
    for begin in range(0, out.numel(), 2**20):
        a = out[begin:begin+2**20]
        b = ref[begin:begin+2**20].to(a.device)
        diff = (a.float() - b.float()).abs_()
        total += diff.sum(dtype=torch.float64).item()
        peak = max(peak, diff.max().item())
        unequal += (a.view(torch.int16) != b.view(torch.int16)).sum().item()
    return dict(mean_abs=total / out.numel(), max_abs=peak, unequal=unequal, elements=out.numel())


def measure(args, name, call, ref):
    for rep in range(args.runs):
        synchronize()
        for d in (0, 1):
            torch.cuda.reset_peak_memory_stats(d)
        start = time.monotonic()
        parts = call()
        synchronize()
        seconds = time.monotonic() - start
        peak_bytes = [torch.cuda.max_memory_allocated(d) for d in (0, 1)]
        errors = [compare(out, expected) for out, expected in zip(parts, ref, strict=True)]
        row = dict(op=name, rep=rep, seconds=seconds, errors=errors, peak_bytes=peak_bytes)
        with args.out.open("a") as handle:
            print(json.dumps(row), file=handle)
        print(f"{name} rep={rep} seconds={seconds:.4f} unequal={[d['unequal'] for d in errors]}", flush=True)
        del parts


def ffn_tp(args):
    # Entry and exit use one replica per rank, as required by a TP linear pair.
    x, ref, w = (load(args.capture, key) for key in ("ffn_x", "ffn_y", "ffn_weights"))
    wa, ba = w["net.0.proj.weight"], w["net.0.proj.bias"]
    wb, bb = w["net.2.weight"], w["net.2.bias"]
    shards = [(x.to(d), wa.chunk(2, 0)[d].contiguous().to(d), ba.chunk(2)[d].to(d),
               wb.chunk(2, 1)[d].contiguous().to(d)) for d in (0, 1)]
    bias = bb.to(0, dtype=torch.float32)

    def call():
        partials = []
        for inp, up, up_bias, down in shards:
            mid = F.gelu(F.linear(inp, up, up_bias), approximate="tanh")
            partials.append(F.linear(mid, down))
        reduced = (partials[0].float() + partials[1].to(0).float() + bias).to(x.dtype)
        return reduced, reduced.to(1)

    measure(args, "ffn_tp", call, (ref, ref))


def sp_attention(args, kind):
    grid = (9, 90, 160)
    cfg = sparse.SparseConfig(mode="sta", sta_tile=(8, 16), sta_kernel=(3, 3), global_pool=10,
                              global_every=5, global_keep=.1, global_band=8)
    q, k, v, ref = (load(args.capture, kind + "_" + key) for key in ("q", "k", "v", "y"))
    # Input and output ranks each own a contiguous half of the token sequence.
    source = [[x.chunk(2, 1)[d].contiguous().to(d) for d in (0, 1)] for x in (q, k, v)]
    op = sparse.global_attention if kind == "global" else sparse.sta_attention
    if kind == "global":
        def selected(qh, kh, device):
            with torch.cuda.device(device):
                perm, _ = sparse.band_order(grid, cfg.global_band, torch.device("cuda", device))
                qb, kb = (t.to(device).transpose(1, 2).index_select(2, perm) for t in (qh, kh))
                return sparse.global_block_selection(qb, kb, cfg.global_keep)[1].cpu()
        full = selected(q, k, 0)
        split = torch.cat([selected(q.chunk(2, 2)[d], k.chunk(2, 2)[d], d) for d in (0, 1)], 1)
        changed = int((full != split).sum())
        with args.out.open("a") as handle:
            print(json.dumps(dict(op="sp_global_indices", differing=changed, elements=full.numel())), file=handle)
        if changed:
            raise ValueError(f"head sharding changed {changed} global block indices")

    def call():
        head_shards = []
        for d in (0, 1):
            with torch.cuda.device(d):
                qkv = [torch.cat([s.chunk(2, 2)[d].contiguous().to(d, non_blocking=True) for s in parts], 1)
                       for parts in source]
                head_shards.append(op(*qkv, grid, cfg))
        return [torch.cat([s.chunk(2, 1)[d].contiguous().to(d, non_blocking=True) for s in head_shards], 2)
                for d in (0, 1)]

    measure(args, "sp_" + kind, call, ref.chunk(2, 1))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--ops", nargs="+", choices=("ffn", "local", "global"), default=("ffn", "local", "global"))
    args = p.parse_args()
    if torch.cuda.device_count() != 2 or args.out.exists() or args.runs < 1:
        p.error("exactly two visible GPUs, fresh output file and positive runs required")
    with torch.no_grad(), reference_attention():
        for kind in args.ops:
            if kind == "ffn":
                ffn_tp(args)
            else:
                sp_attention(args, kind)
            for d in (0, 1):
                with torch.cuda.device(d):
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
