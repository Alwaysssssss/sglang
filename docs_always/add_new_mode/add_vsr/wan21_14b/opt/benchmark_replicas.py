"""Dispatch a reproducible mixed queue to two independent Wan21 workers and verify every MP4."""

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import time
from pathlib import Path
from threading import Event, Thread


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def process_tree_pss_kib(root_pid):
    total, pending = 0, [root_pid]
    while pending:
        pid = pending.pop()
        proc = Path("/proc") / str(pid)
        try:
            pending.extend(map(int, (proc / f"task/{pid}/children").read_text().split()))
            values = (proc / "smaps_rollup").read_text().splitlines()
            total += next(int(line.split()[1]) for line in values if line.startswith("Pss:"))
        except (FileNotFoundError, ProcessLookupError):
            continue
    return total


def sample_pss(children, stop, samples):
    """Time-correlated PSS snapshots across both workers and their subprocesses."""
    while not stop.is_set():
        started = time.monotonic()
        kib = [process_tree_pss_kib(child.pid) for child in children]
        samples.append(dict(at=started, finished=time.monotonic(), per_worker_kib=kib, total_kib=sum(kib)))
        stop.wait(5)


def placements(frames, policy):
    work = [0, 0]
    assignments = [[], []]
    for i, n in enumerate(frames):
        rank = i % 2 if policy == "round_robin" else min(range(2), key=work.__getitem__)
        assignments[rank].append((i, n))
        work[rank] += 1 + math.ceil(max(0, n - 33) / 28)
    return assignments


def worker(rank, gpu_id, pipe, args):
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id
    root = args.out / f"replica{rank}"
    root.mkdir()
    if args.holdout_input:
        os.environ["VSR21_TRACE_DIR"] = str(root / "trace")
    from sglang.multimodal_gen.configs.pipeline_configs.wan21_vsr import Wan21VSRPipelineConfig
    from sglang.multimodal_gen.runtime.wan21_vsr.api import Wan21VSR

    config = Wan21VSRPipelineConfig(lora_dir=args.student+"/lora", base_transformer=args.teacher,
                                    train_args=args.student+"/train_args.json",
                                    vae_stream_tiling="decode", vae_cache_offload="cpu")
    launch = time.monotonic()
    with Wan21VSR(args.model, config, str(root), port=31000+rank,
                  master_port=31010+rank, scheduler_port=31020+rank) as engine:
        load_seconds = time.monotonic() - launch
        def restore(name, n, fixture=None):
            path = root / f"{name}.mp4"
            started = time.monotonic()
            if fixture:
                source = args.holdout_input / (fixture["input"] + ".mp4")
                height, width = fixture["generation_size"]
                engine.restore(source, path, request_id=name, max_frames=n,
                               target_size=f"{height}x{width}", seed=fixture["seed"])
            else:
                engine.restore(args.video, path, request_id=name, max_frames=n, target_size="320x576")
            finished = time.monotonic()
            digest = sha256(path)
            expected = sha256(args.reference / (f"{name}.mp4" if fixture else f"frames{n}.mp4"))
            row = dict(rank=rank, case=name, frames=n, started=started, finished=finished,
                       mp4_sha256=digest, expected_sha256=expected, exact=digest == expected)
            sidecar = json.loads(path.with_suffix(".json").read_text())
            row.update(first_write_seconds=sidecar["first_write_seconds"],
                       gpu_peak_bytes=max(w["peak_allocated"] for w in sidecar["resources"]),
                       post_request_tree_pss_kib=process_tree_pss_kib(os.getpid()))
            row["passed"] = row["exact"] and sidecar["frames_written"] == n
            if fixture:
                frozen_rgb = args.reference / "trace" / name / "rgb.bin"
                candidate_rgb = root / "trace" / name / "rgb.bin"
                expected_bytes = n * height * width * 3
                if frozen_rgb.stat().st_size != expected_bytes:
                    raise ValueError(f"Incomplete reference RGB for {name}")
                row.update(input=fixture["input"], seed=fixture["seed"], generation_size=[height, width],
                           preencode_sha256=sha256(candidate_rgb), reference_rgb_sha256=sha256(frozen_rgb))
                row["preencode_exact"] = row["preencode_sha256"] == row["reference_rgb_sha256"]
                if not row["exact"] or not row["preencode_exact"]:
                    from sglang.multimodal_gen.runtime.wan21_vsr.compare import compare_light

                    quality = compare_light(args.reference, root, name)
                    (root / f"{name}-quality.json").write_text(json.dumps(quality))
                    row["passed"] = quality["passed"] and sidecar["frames_written"] == n
            with (root / "results.jsonl").open("a") as handle:
                print(json.dumps(row), file=handle)
            if not row["passed"]:
                raise ValueError(f"{name} failed frozen output alignment")
            return row
        if not args.holdout_input:
            restore(f"warm_{rank}", 33)
        pipe.send(dict(load_seconds=load_seconds, warm_tree_pss_kib=process_tree_pss_kib(os.getpid())))
        for policy in args.policies:
            queue = pipe.recv()
            if args.holdout_input:
                results = [restore(args.fixtures[i]["case"], n, args.fixtures[i]) for i, n in queue]
            else:
                results = [restore(f"{policy}_{i}_{n}", n) for i, n in queue]
            pipe.send(results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "reference"):
        p.add_argument("--"+name, type=Path, required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path)
    source.add_argument("--holdout-input", type=Path,
                        help="Fixture directory from verify_holdout.py; enables RGB taps and cold accuracy checks")
    p.add_argument("--holdout-cases", nargs="+", default=("caption62", "portrait150", "two", "texture33"))
    p.add_argument("--model", default="/models/wan21")
    p.add_argument("--teacher", default="/models/teacher")
    p.add_argument("--student", default="/models/student")
    p.add_argument("--policies", nargs="+", choices=("round_robin", "by_windows"),
                   default=("round_robin", "by_windows"))
    p.add_argument("--frames", type=int, nargs="+", default=(62, 33, 62, 1, 33, 1))
    p.add_argument("--gpu-ids", nargs=2, default=["0", "1"],
                   help="two distinct physical IDs as seen before per-worker CUDA remapping")
    args = p.parse_args()
    if args.out.exists() or len(set(args.gpu_ids)) != 2 or min(args.frames) < 1:
        p.error("fresh result directory, two different GPU ids and positive frame counts required")
    if args.holdout_input:
        if len(args.policies) != 1 or len(set(args.holdout_cases)) != len(args.holdout_cases):
            p.error("holdout alignment expects one queue policy and unique case names per run")
        ready = {r["case"]: r for r in json.loads((args.reference / "quality.json").read_text()) if r["passed"]}
        expected = {name: h for h, name in (line.split() for line in
                    (args.holdout_input / "inputs.sha256").read_text().splitlines())}
        args.fixtures = [ready[k] for k in args.holdout_cases]
        args.frames = [r["frames"] for r in args.fixtures]
        source_hashes = {}
        for fixture in args.fixtures:
            filename = fixture["input"] + ".mp4"
            source_hashes[filename] = sha256(args.holdout_input / filename)
            if source_hashes[filename] != expected[filename] or fixture["sha256"] != sha256(
                args.reference / (fixture["case"] + ".mp4")
            ):
                p.error(f"changed source or frozen media for {fixture['case']}")
    else:
        for n in set(args.frames) | {33}:
            if not (args.reference / f"frames{n}.mp4").is_file():
                p.error(f"missing reference for {n} frames")
        source_hashes = {args.video.name: sha256(args.video)}
    args.out.mkdir()
    (args.out / "source.sha256").write_text("".join(f"{h}  {n}\n" for n, h in source_hashes.items()))
    ctx = mp.get_context("spawn")
    pipes, children = [], []
    try:
        for r in range(2):
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=worker, args=(r, args.gpu_ids[r], child, args))
            proc.start()
            child.close()
            children.append(proc)
            pipes.append(parent)
        ready = [pipe.recv() for pipe in pipes]
        for policy in args.policies:
            assignment = placements(args.frames, policy)
            arrival = time.monotonic()
            for queue, pipe in zip(assignment, pipes, strict=True):
                pipe.send(queue)
            stop, snapshots = Event(), []
            sampler = Thread(target=sample_pss, args=(children, stop, snapshots))
            sampler.start()
            try:
                rows = [r for pipe in pipes for r in pipe.recv()]
            finally:
                stop.set()
                sampler.join()
            (args.out / f"{policy}-pss.json").write_text(json.dumps(snapshots, indent=2) + "\n")
            makespan = max(r["finished"] for r in rows) - arrival
            waits = sorted(r["started"] - arrival for r in rows)
            result = dict(policy=policy, assignments=assignment, arrival=arrival,
                          worker_ready=ready, makespan=makespan,
                          sampled_cluster_peak_pss_kib=max((p["total_kib"] for p in snapshots), default=None),
                          queued_p95_s=waits[math.ceil(.95 * len(waits)) - 1],
                          frames_per_gpu_hour=sum(args.frames) * 3600 / (2 * makespan),
                          frames=sum(args.frames), exact=all(r["exact"] for r in rows),
                          passed=all(r["passed"] for r in rows), trace=bool(args.holdout_input))
            (args.out / f"{policy}.json").write_text(json.dumps(result, indent=2)+"\n")
            print(json.dumps(result), flush=True)
    finally:
        for pipe in pipes:
            pipe.close()
        for child in children:
            child.join(timeout=60)
            if child.is_alive():
                child.terminate()
                child.join()


if __name__ == "__main__":
    main()
