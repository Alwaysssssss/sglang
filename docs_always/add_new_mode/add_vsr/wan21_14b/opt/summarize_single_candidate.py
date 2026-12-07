"""Audit a frozen single-L40S R1 candidate and its warmup plus three hot samples."""

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
from pathlib import Path

CASES = ["warmup", "benchmark_0", "benchmark_1", "benchmark_2"]
PREFIX = "SGLANG_WAN21_VSR_"


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def digest(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
        return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def match(actual, expected, label):
    for key, value in expected.items():
        require(actual.get(key) == value, f"{label}.{key}: expected {value!r}, got {actual.get(key)!r}")


def switches(path):
    env = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            key, value = line.split("=", 1)
            env[key] = value
    return env


def sequence_digest(hashes):
    return hashlib.sha256(b"".join(bytes.fromhex(h) for h in hashes)).hexdigest()


def validate_quality(report, mp4, baseline):
    n = baseline["output"]["frames"]
    match(report, {"reference_mp4_sha256": baseline["output"]["sha256"],
                   "candidate_mp4_sha256": digest(mp4)}, str(mp4))
    require(isinstance(report["structure_exact"], bool), f"Missing media structure verdict for {mp4}")
    boundaries = {}
    for name, group in (("pre_encode", "trace"), ("delivered", "media")):
        frames = report[group]["rgb_frames"]
        require([r["frame"] for r in frames] == list(range(n)), f"Incomplete {name} frames for {mp4}")
        for r in frames:
            require(math.isfinite(r["ssim_rgb"]) and -1 <= r["ssim_rgb"] <= 1
                    and math.isfinite(r["max_error"]) and 0 <= r["max_error"] <= 255,
                    f"Invalid {name} metrics at frame {r['frame']}")
            if name == "pre_encode":
                require(re.fullmatch("[0-9a-f]{64}", r["candidate_sha256"]), "Missing pre-encode fingerprint")
        failed = [r["frame"] for r in frames if r["ssim_rgb"] < .985 or r["max_error"] >= 5]
        boundary = dict(passed=not failed, frames=n, failed_frames=failed,
                        worst_ssim=min(r["ssim_rgb"] for r in frames),
                        worst_max_error=max(r["max_error"] for r in frames))
        match(report[name], boundary, f"{mp4}/{name}")
        boundaries[name] = {k: v for k, v in boundary.items() if k != "failed_frames"}
        boundaries[name].update(failed_count=len(failed), first_failed_frame=failed[0] if failed else None)
    passed = report["structure_exact"] and all(b["passed"] for b in boundaries.values())
    match(report, {"passed": passed}, str(mp4))
    hashes = [r["candidate_sha256"] for r in report["trace"]["rgb_frames"]]
    return dict(passed=passed, structure_exact=report["structure_exact"], **boundaries), hashes


def expected_workload(baseline, env):
    cfg, media, source = baseline["config"], baseline["output"], baseline["input"]
    tail = env.get(PREFIX + "TAIL_REUSE_V2") == "1"
    compiled = "decoder_compile" in env.get(PREFIX + "VAE_EXPERIMENT", "").split(",")
    expected = {k: cfg[k] for k in ("seed", "decode_mode", "tile", "overlap", "generation_size",
                                     "windows", "steps", "grid")}
    expected.update(frames_written=media["frames"], output_size=[media["height"], media["width"]],
                    source_size=[source["height"], source["width"]], output_fps=media["fps"],
                    batch_opt=env.get(PREFIX + "BATCH_OPT") == "1", dit_forwards=cfg["steps"] - int(tail),
                    tail_reuse_v2_requested=tail, tail_reuse_v2_active=tail,
                    compiled_decoder_calls=186 if compiled else 0,
                    clip_early_exit_calls=cfg["windows"] if env.get(PREFIX + "CLIP_EARLY_EXIT") == "1" else 0,
                    output_encoder=cfg["encoder"], output_encoder_preset=env.get("VSR_X264_PRESET", "slow"),
                    stage_transferred_bytes=0, stage_overlap_active=False, dual_tile_active=False)
    return expected


def check_runtime(path, expected, baseline):
    info = read(path)
    match(info, expected, str(path))
    match(info["model_version"], {k: baseline["model"][k] for k in
          ("adapter_sha256", "recipe_sha256", "teacher_config_sha256")}, str(path))
    resources = info["resources"]
    require(len(resources) == expected["windows"] and sum(len(w["step_seconds"]) for w in resources)
            == expected["steps"], f"Incomplete per-window timing for {path}")
    return dict(dit_forwards=info["dit_forwards"], sampler_steps=info["steps"],
                compiled_decoder_calls=info["compiled_decoder_calls"], clip_early_exit_calls=info["clip_early_exit_calls"],
                x264_preset=info["output_encoder_preset"], first_write_seconds=info["first_write_seconds"],
                dit_step_seconds=sum(sum(w["step_seconds"]) for w in resources),
                peak_allocated_bytes=max(w["peak_allocated"] for w in resources),
                max_window_end_reserved_bytes=max(w["reserved"] for w in resources))


def check_hits(path, steps, env):
    rows = lines(path)
    require(len(rows) == steps and len({r["pid"] for r in rows}) == 1, "Invalid number of real DiT forwards or workers")
    selection = env.get(PREFIX + "FP8_FFN_LAYERS", "all")
    layers = set()
    if env.get(PREFIX + "FP8_FFN") == "1":
        layers = set(range(40)) if selection == "all" else set(map(int, selection.split(",")))
    require(layers <= set(range(40)), f"Invalid FP8 layer selection: {selection}")
    selected_norm = env.get(PREFIX + "FUSED_NORM1") == "1"
    counts = dict(fp8_blocks=0, fp8_chunks=0, standard_ffn_chunks=0, fused_norm1=0)
    for i, row in enumerate(rows):
        require(row["step"] == i and len(row["blocks"]) == 40, f"Incomplete DiT forward {i}")
        for layer, block in enumerate(row["blocks"]):
            # The R1 recipe uses 28,800 tokens per full chunk. Its first block sees
            # a transposed patch embedding; the next 39 see contiguous residuals.
            expected_fp8 = layer in layers
            match(block, dict(fp8_chunks=5 if expected_fp8 else 0,
                              standard_ffn_chunks=0 if expected_fp8 else 5,
                              input_contiguous=layer != 0, fused_norm1=selected_norm and layer != 0),
                  f"DiT[{i}].blocks[{layer}]")
            counts["fp8_blocks"] += int(block["fp8_chunks"] > 0)
            for name in ("fp8_chunks", "standard_ffn_chunks", "fused_norm1"):
                counts[name] += block[name]
    return dict(forwards=len(rows), **counts)


def check_identity(out, baseline, reference_dir, single):
    input_sha = digest(out / "input" / baseline["input"]["filename"])
    require(input_sha == baseline["input"]["sha256"], "Frozen input SHA256 mismatch")
    reference_sha = digest(reference_dir / "full.mp4")
    require(reference_sha == baseline["output"]["sha256"], "Frozen reference MP4 SHA256 mismatch")
    require(single["baseline_id"] == baseline["baseline_id"] and single["mp4_exact"]
            and {s["mp4_sha256"] for s in single["candidate_samples"]} == {reference_sha},
            "Single-GPU timing reference used a different frozen output")
    with (out / "device.csv").open() as f:
        devices = list(csv.DictReader(f, skipinitialspace=True))
    require(len(devices) == 1, "Expected one measured GPU")
    gpu, device = devices[0], baseline["device"]
    image = (out / "image-id.txt").read_text().strip()
    observed = dict(uuid=gpu["uuid"], name=gpu["name"], driver=gpu["driver_version"],
                    power_limit_w=float(gpu["power.limit [W]"].split()[0]),
                    memory_mib=int(gpu["memory.total [MiB]"].split()[0]), image_id=image)
    expected = {**device, "image_id": baseline["image_id"]}
    differences = {k: dict(frozen=expected[k], measured=v) for k, v in observed.items() if v != expected[k]}
    return dict(input_sha256=input_sha, reference_mp4_sha256=reference_sha, device=observed,
                environment_differences=differences, single_baseline_gpu_uuid=single["candidate_device"]["uuid"],
                same_gpu_uuid_as_both_baselines=(gpu["uuid"] == device["uuid"] == single["candidate_device"]["uuid"]),
                verified_model_hashes={k: baseline["model"][k] for k in
                    ("adapter_sha256", "recipe_sha256", "teacher_config_sha256")},
                candidate_env_sha256=digest(out / "candidate.env"))


def summarize(out, baseline, single, reference_dir):
    env = switches(out / "candidate.env")
    expected = expected_workload(baseline, env)
    identity = check_identity(out, baseline, reference_dir, single)
    n = baseline["output"]["frames"]
    quality_dir, native = out / "quality", out / "native"
    for folder, cases, trace in ((quality_dir, "full", True), (native, "benchmark", False)):
        match(read(folder / "run.json"), dict(kind="native", cases=cases, decode="decode", trace_enabled=trace,
              x264_preset=expected["output_encoder_preset"]), str(folder))
    qr, = read(quality_dir / "results.json")
    match(qr, {"case": "full", "status": "completed", "expected_failure": False}, str(quality_dir))
    reference_quality = read(quality_dir / "alignment.json")
    quality, first_hashes = validate_quality(reference_quality, quality_dir / "full.mp4", baseline)
    events = lines(quality_dir / "trace/full/trace.jsonl")
    rgb = [r for r in events if r["name"] == "rgb"]
    require([r["index"] for r in rgb] == list(range(n))
            and [r["data"]["sha256"] for r in rgb] == first_hashes, "Quality trace RGB fingerprint mismatch")
    for name in ("velocity", "bridge_step"):
        require([r["index"] for r in events if r["name"] == name] == list(range(expected["steps"])),
                f"Incomplete sampler trace for {name}")
    quality_runtime = check_runtime(quality_dir / "full.json", expected, baseline)
    hits = check_hits(quality_dir / "dit-hits.jsonl", expected["dit_forwards"], env)
    rows = read(native / "results.json")
    require([r["case"] for r in rows] == CASES, "Expected a warmup and three consecutive hot samples")
    checks_file = quality_dir / "light-rgb-checks.jsonl"
    old_checks = lines(checks_file) if checks_file.exists() else []
    samples = []
    for i, row in enumerate(rows):
        name = row["case"]
        match(row, {"status": "completed", "expected_failure": False}, name)
        elapsed = row["elapsed"]
        require(math.isfinite(elapsed) and elapsed > 0, f"Invalid wall time for {name}")
        runtime = check_runtime(native / f"{name}.json", expected, baseline)
        mp4 = native / f"{name}.mp4"
        mp4_sha = digest(mp4)
        require(mp4_sha == row["mp4_sha256"], f"Delivered file differs from the recorded digest for {name}")
        mp4_exact = mp4_sha == reference_quality["candidate_mp4_sha256"]
        report_path = native / f"{name}.alignment.json"
        if report_path.is_file():
            report = read(report_path)
            metrics, hashes = validate_quality(report, mp4, baseline)
            rgb_exact = hashes == first_hashes
            method = report["method"]
            require(method in ("recomputed", "reused_quality_report"), f"Unknown comparison method for {name}")
            match(report, dict(case=name, candidate_pre_encode_exact=rgb_exact, candidate_mp4_exact=mp4_exact), name)
            match(row, dict(candidate_quality_passed=metrics["passed"], pre_encode_frames_verified=n,
                            delivered_frames_verified=n, candidate_alignment_method=method,
                            candidate_alignment_report=report_path.name, candidate_pre_encode_exact=rgb_exact,
                            candidate_mp4_exact=mp4_exact), name)
            if method == "reused_quality_report":
                require(rgb_exact and mp4_exact and metrics == quality, f"Cannot reuse quality result for {name}")
        else:
            require(len(old_checks) == len(CASES) and old_checks[i]["frames"] == n and mp4_exact,
                    f"Missing independent per-frame alignment for {name}")
            match(row, dict(pre_encode_rgb_exact=True, pre_encode_frames_verified=n, mp4_exact=True), name)
            rgb_exact, metrics, method, hashes = True, quality, "verified_identical_boundaries", first_hashes
        samples.append(dict(case=name, seconds=elapsed, mp4_sha256=mp4_sha, pre_encode_matches_candidate=rgb_exact,
                            pre_encode_frame_hashes_sha256=sequence_digest(hashes),
                            mp4_matches_candidate=mp4_exact, method=method, quality=metrics,
                            new_compile_cache_files=len(row.get("new_cache_files", [])), **runtime))
    seconds = [s["seconds"] for s in samples[1:]]
    mean = statistics.mean(seconds)
    benchmark = read(native / "benchmark.json")
    match(benchmark, dict(repeats=3, seconds=seconds, mean_seconds=mean), "native/benchmark.json")
    comparisons = {}
    for name, value in (("swiftvr", baseline["reference"]["hot"]["mean_seconds"]),
                        ("previous_single_gpu", single["candidate_hot_mean_seconds"])):
        require(math.isfinite(value) and value > 0, f"Invalid frozen time for {name}")
        comparisons[name] = dict(baseline_mean_seconds=value, seconds_saved=value - mean, speedup=value / mean,
                                 latency_reduction_percent=100 * (value - mean) / value)
    counter_flags = {"FP8_FFN", "FP8_FFN_LAYERS", "FUSED_NORM1", "TAIL_REUSE_V2", "CLIP_EARLY_EXIT"}
    no_counter = [key for key, value in env.items() if key.startswith(PREFIX) and value not in ("", "0")
                  and key.removeprefix(PREFIX) not in counter_flags | {"VAE_EXPERIMENT"}]
    vae_other = [v for v in env.get(PREFIX + "VAE_EXPERIMENT", "").split(",") if v and v != "decoder_compile"]
    fingerprints = [(s["pre_encode_frame_hashes_sha256"], s["mp4_sha256"]) for s in samples]
    return dict(audit_complete=True, quality_passed=quality["passed"] and all(s["quality"]["passed"] for s in samples),
                repeatable=all(s["pre_encode_matches_candidate"] and s["mp4_matches_candidate"] for s in samples),
                timed_samples_repeatable=len(set(fingerprints)) == 1, hot_samples_repeatable=len(set(fingerprints[1:])) == 1,
                same_benchmark_environment=not identity["environment_differences"] and identity["same_gpu_uuid_as_both_baselines"],
                identity=identity, configured_env=env,
                without_per_call_counters={"switches": sorted(no_counter), "vae_experiments": vae_other},
                quality_run=dict(quality=quality, dit_hits=hits,
                    pre_encode_frame_hashes_sha256=sequence_digest(first_hashes),
                    mp4_sha256=reference_quality["candidate_mp4_sha256"], traced_seconds=qr["elapsed"], **quality_runtime),
                samples=samples, hot=dict(seconds=seconds, mean_seconds=mean, median_seconds=statistics.median(seconds),
                    stdev_seconds=statistics.stdev(seconds), mean_first_write_seconds=statistics.mean(
                        s["first_write_seconds"] for s in samples[1:])), speedups=comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--swiftvr-baseline", type=Path)
    parser.add_argument("--single-baseline", type=Path)
    parser.add_argument("--reference-dir", type=Path)
    args = parser.parse_args()
    out = args.directory.resolve()
    history = out.parent
    if not (history / "dit-batch-r1-5VlGZ7").is_dir():
        for parent in Path(__file__).resolve().parents:
            if (parent / "output_results/vsr_wan21_14b").is_dir():
                history = parent / "output_results/vsr_wan21_14b"
                break
    swiftvr = args.swiftvr_baseline or out / "reference-baseline.json"
    single = args.single_baseline or history / "dit-batch-r1-5VlGZ7/benchmark/comparison.json"
    reference = args.reference_dir or history / "reference-r1-controlled"
    try:
        summary = summarize(out, read(swiftvr), read(single), reference)
        summary["baseline_files"] = {"swiftvr": str(swiftvr), "previous_single_gpu": str(single),
                                     "quality_reference_dir": str(reference)}
    except (OSError, KeyError, ValueError, TypeError, IndexError) as exc:
        summary = {"audit_complete": False, "quality_passed": None, "repeatable": None, "error": str(exc)}
    target = out / "comparison.json"
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(summary, allow_nan=False, indent=2) + "\n")
    temporary.replace(target)
    if not summary["audit_complete"]:
        parser.exit(1, f"Incomplete candidate audit: {summary['error']}\n")
    print(f"{target}: {summary['hot']['mean_seconds']:.2f} s, quality_passed={summary['quality_passed']}, "
          f"repeatable={summary['repeatable']}")


if __name__ == "__main__":
    main()
