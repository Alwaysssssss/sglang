"""Run two-stage DiT and layer-wise two-request scheduling on frozen pre-patch inputs."""

import argparse
import gc
import json
import time
from concurrent.futures import CancelledError, ThreadPoolExecutor
from pathlib import Path
from threading import Event

import torch
from torch import nn

from bench_dit_frozen import delta, sha
from sglang.multimodal_gen.runtime.utils.layerwise_offload import OffloadableDiTMixin
from sglang.multimodal_gen.runtime.wan21_vsr import model as wan
from sglang.multimodal_gen.runtime.wan21_vsr.control import reference_attention


class BlockRequests(nn.Module):
    """A single offload-hook scope spans all requests using this weight set."""
    def __init__(self, block):
        super().__init__()
        self.block = block

    def forward(self, requests):
        for item in requests:
            item[0] = self.block(item[0], item[1], item[2], item[4])
        return requests


class Stage(nn.Module, OffloadableDiTMixin):
    layer_names = ["blocks"]

    def __init__(self, blocks):
        super().__init__()
        self.blocks = nn.ModuleList(BlockRequests(block) for block in blocks)


def split_model(model, cfg, policy):
    split = len(model.blocks) // 2
    stages = [Stage(model.blocks[:split]), Stage(model.blocks[split:])]
    model.blocks = nn.ModuleList()
    model.to(0)
    model.proj_out.to(1)
    model.norm_out.to(1)
    model.scale_shift_table.data = model.scale_shift_table.data.to(1)
    for rank, stage in enumerate(stages):
        with torch.cuda.device(rank):
            if policy == "resident":
                stage.to(rank)
            else:
                stage.configure_layerwise_offload(cfg)
    return stages


def transfer_stage(requests):
    wire_bytes = 0
    for item in requests:
        for i in range(4):  # hidden, context, per-layer modulation, final modulation
            wire_bytes += item[i].nbytes
            item[i] = item[i].to(1, non_blocking=True)
        wire_bytes += sum(t.nbytes for t in item[4])
        item[4] = tuple(t.to(1, non_blocking=True) for t in item[4])
    return wire_bytes


@torch.no_grad()
def first_stage(model, stage, batches):
    with torch.cuda.device(0):
        requests = [list(model.forward_pre(*inputs, context_projected=True)) for inputs in batches]
        # Only this one 2K geometry is used across the frozen requests.
        model._sparse_state.update(grid=requests[0][5][1:4], batch_opt=True)
        for block in stage.blocks:
            block(requests)
        boundary = transfer_stage(requests)
        return requests, boundary


@torch.no_grad()
def last_stage(model, stage, requests, check=None):
    with torch.cuda.device(1):
        for i, block in enumerate(stage.blocks):
            if check is not None:
                check(i)
            block(requests)
        return [model.forward_post(item[0], item[3], item[5]) for item in requests]


def cancel_one(model, stages, batches, pool):
    """Cancel input A on the back stage while input B advances through the front stage."""
    entered, cancelled = Event(), Event()

    def poll(layer):
        if layer == 1:
            entered.set()
            if not cancelled.wait(120):
                raise TimeoutError("second request did not reach the stage boundary")
            raise CancelledError("test request A cancelled")

    requests, wire = first_stage(model, stages[0], [batches[0]])
    victim = pool.submit(last_stage, model, stages[1], requests, poll)
    del requests
    try:
        if not entered.wait(120):
            if victim.done():
                victim.result()
            raise TimeoutError("cancelled request did not reach its first remote block")
        survivor, survivor_wire = first_stage(model, stages[0], [batches[1]])
    finally:
        cancelled.set()
    try:
        victim.result()
    except CancelledError:
        pass
    else:
        raise AssertionError("cancelled request unexpectedly completed")
    del victim
    # The same peer thread and stage managers handle B, then serve A from scratch.
    b = pool.submit(last_stage, model, stages[1], survivor).result()[0].to(0)
    del survivor
    fresh, retry_wire = first_stage(model, stages[0], [batches[0]])
    a = pool.submit(last_stage, model, stages[1], fresh).result()[0].to(0)
    return [a, b], wire + survivor_wire + retry_wire


def idle_bytes(stages):
    # Exclude weights in reusable prefetch slots. Compare live allocated
    # tensors against a clean warmed run, separately from allocator reserves.
    gc.collect()
    for d, stage in enumerate(stages):
        with torch.cuda.device(d):
            for manager in stage.layerwise_offload_managers:
                manager.release_all()
            torch.cuda.synchronize(d)
    return [torch.cuda.memory_allocated(d) for d in (0, 1)]


def execute(model, stages, batches, pool, mode):
    if mode == "cancel":
        return cancel_one(model, stages, batches, pool)
    if mode == "pipelined":
        # One peer thread owns the back half. The caller can launch stage 0
        # of the second request while stage 1 processes the first one.
        pending, nbytes = [], 0
        for batch in batches:
            requests, wire_bytes = first_stage(model, stages[0], [batch])
            pending.append(pool.submit(last_stage, model, stages[1], requests))
            nbytes += wire_bytes
        outs = [job.result()[0] for job in pending]
    else:
        requests, nbytes = first_stage(model, stages[0], batches)
        outs = last_stage(model, stages[1], requests)
    return [out.to(0, non_blocking=True) for out in outs], nbytes


def read_cfg(args):
    cfg = wan.parse_args(["--model_path", args.model, "--base_transformer", args.teacher,
                          "--lora_dir", args.student + "/lora", "--train_args", args.student + "/train_args.json",
                          "--input", "capture.mp4", "--output", "replay.mp4"])
    cfg.res_bucket = "2k"
    cfg.pin_cpu_memory = True
    wan.resolve_recipe(cfg)
    return cfg


@torch.no_grad()
def run(args):
    cfg = read_cfg(args)
    model = wan.load_transformer(cfg, torch.bfloat16, torch.device("cuda:0")).eval()
    model.enable_sparse_attention(wan.SparseConfig.from_args(cfg))
    model.set_infer_chunk_tokens(args.chunk)
    stages = split_model(model, cfg, args.weights)

    def counters():
        return sum(m.h2d_weight_bytes for stage in stages for m in stage.layerwise_offload_managers)

    pairs = [(0, step) for step in args.steps] + [(1, step) for step in args.steps]
    inputs = {key: torch.load(args.capture / "window_{}_{}.pt".format(*key), weights_only=True,
                              map_location="cuda:0") for key in pairs}
    events = {(r["name"], r["index"]): r["data"]["sha256"] for r in
              map(json.loads, (args.trace / "trace.jsonl").read_text().splitlines())
              if isinstance(r["data"], dict) and "sha256" in r["data"]}
    fingerprints = {}
    for (w, s), (x, ts, _) in inputs.items():
        actual = (sha(x), sha(ts))
        expected = (events["build_model_input", 3*w+s], events["per_frame_timestep", 3*w+s])
        if actual != expected:
            raise ValueError(f"Window {w} step {s} input or timestep differs from its frozen trace")
        fingerprints[w, s] = actual

    def replay(keys, mode, rep, pool):
        idle_before = idle_bytes(stages) if mode == "cancel" else None
        batches = [inputs[key] for key in keys]
        if mode == "microbatch":
            # Identical bucket and prefix mode using two replicas of the same frozen input.
            batches = [tuple(torch.cat([items[i] for items in batches], 0) for i in range(3))]
        for d in (0, 1):
            torch.cuda.synchronize(d)
            torch.cuda.reset_peak_memory_stats(d)
        initial = counters()
        started = time.monotonic()
        outs, nbytes = execute(model, stages, batches, pool, mode)
        for d in (0, 1):
            torch.cuda.synchronize(d)
        elapsed = time.monotonic() - started
        peaks = [torch.cuda.max_memory_allocated(d) for d in (0, 1)]
        if mode == "microbatch":
            outs = outs[0].split(1)
        errors = []
        for out, (w, s) in zip(outs, keys, strict=True):
            ref = torch.load(args.trace / f"velocity.{3*w+s:04d}.pt", map_location="cuda:0", weights_only=True)
            errors.append(dict(sha256=sha(out), **delta(out, ref)))
        row = dict(weights=args.weights, mode=mode, repeats=rep, keys=keys, seconds=elapsed, peaks=peaks,
                   input_and_timestep_sha256=[fingerprints[k] for k in keys],
                   boundary_bytes=nbytes, h2d_bytes=counters()-initial, alignment=errors)
        if mode == "cancel":
            del out, outs, ref
            idle_after = idle_bytes(stages)
            row["cancelled_after_remote_blocks"] = 1
            row["idle_allocated_before_bytes"] = idle_before
            row["idle_allocated_after_bytes"] = idle_after
            row["idle_delta_bytes"] = [b - a for a, b in zip(idle_before, idle_after, strict=True)]
        with args.out.open("a") as handle:
            print(json.dumps(row), file=handle)
        print(json.dumps(row), flush=True)
        if mode != "microbatch" and any(not r["bitwise_equal"] for r in errors):
            raise SystemExit("PP velocity differs from the frozen R1 trace")
    with ThreadPoolExecutor(max_workers=1) as pool:
        for rep in range(args.runs):
            for mode in args.modes:
                if mode == "cancel":
                    if fingerprints[0, args.steps[0]][0] == fingerprints[1, args.steps[0]][0]:
                        raise ValueError("requested cancellation inputs must differ")
                    # Establish live post-request memory after compiling both stages.
                    replay([(0, args.steps[0])], "individual", rep, pool)
                if mode == "individual":
                    for key in pairs:
                        replay([key], mode, rep, pool)
                else:
                    for step in args.steps:
                        replay([(0, step), (0 if mode == "microbatch" else 1, step)], mode, rep, pool)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("capture", "out", "trace"):
        p.add_argument("--"+key, required=True, type=Path)
    p.add_argument("--model", default="/models/wan21")
    p.add_argument("--student", default="/models/student")
    p.add_argument("--teacher", default="/models/teacher")
    p.add_argument("--chunk", type=int, default=28800)
    p.add_argument("--weights", required=True, choices=("resident", "offload"))
    p.add_argument("--modes", nargs="+", default=["individual"], choices=("individual", "pipelined", "rotate", "microbatch", "cancel"))
    p.add_argument("--steps", nargs="+", default=[0], choices=(0, 1, 2), type=int)
    p.add_argument("--runs", default=1, type=int)
    a = p.parse_args()
    if a.out.exists() or a.runs < 1 or torch.cuda.device_count() != 2:
        p.error("fresh output path, positive runs and two visible GPUs required")
    with reference_attention():
        run(a)
