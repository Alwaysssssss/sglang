"""Check a native R1 run against the saved SwiftVR measurements and MP4 hash."""

import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compare(out, baseline):
    native = out / "native"
    run = json.loads((native / "run.json").read_text())
    if (run["kind"], run["decode"], run["cases"], run["trace_enabled"]) != (
        "native", "decode", "benchmark", False
    ):
        raise ValueError("Expected an untraced native R1 benchmark")

    records = json.loads((native / "results.json").read_text())
    names = ["warmup"] + [f"benchmark_{i}" for i in range(len(records) - 1)]
    if len(records) < 2 or [r["case"] for r in records] != names:
        raise ValueError("Expected one warmup followed by consecutive hot samples")
    cfg, media = baseline["config"], baseline["output"]
    expected = {k: cfg[k] for k in (
        "seed", "decode_mode", "tile", "overlap", "generation_size", "windows", "steps", "grid"
    )}
    expected.update(frames_written=media["frames"], output_size=[media["height"], media["width"]],
                    output_fps=media["fps"])
    samples = []
    for name, row in zip(names, records):
        if row["status"] != "completed" or not math.isfinite(row["elapsed"]) or row["elapsed"] <= 0:
            raise ValueError(f"Incomplete request or invalid timing for {name}")
        info = json.loads((native / f"{name}.json").read_text())
        mismatches = [k for k, v in expected.items() if info.get(k) != v]
        for k in ("adapter_sha256", "recipe_sha256", "teacher_config_sha256"):
            if info["model_version"].get(k) != baseline["model"][k]:
                mismatches.append(k)
        if mismatches:
            raise ValueError(f"{name} differs from the frozen R1 workload: {', '.join(mismatches)}")
        digest = sha256(native / f"{name}.mp4")
        samples.append(dict(case=name, seconds=row["elapsed"], mp4_sha256=digest,
                            mp4_exact=digest == media["sha256"]))

    with (out / "device.csv").open() as f:
        gpu = next(csv.DictReader(f, skipinitialspace=True))
    device = baseline["device"]
    image_id = (out / "image-id.txt").read_text().strip()
    changed = [key for key, old, new in (
        ("gpu_uuid", device["uuid"], gpu["uuid"]),
        ("gpu_name", device["name"], gpu["name"]),
        ("power_limit_w", device["power_limit_w"], float(gpu["power.limit [W]"].split()[0])),
        ("driver", device["driver"], gpu["driver_version"]),
        ("image_id", baseline["image_id"], image_id),
    ) if old != new]
    seconds = [s["seconds"] for s in samples[1:]]
    mean = statistics.mean(seconds)
    reference = baseline["reference"]["hot"]
    before = reference["mean_seconds"]
    return dict(baseline_id=baseline["baseline_id"], baseline_measured=baseline["measured_date_utc"],
                environment_differences=changed, candidate_device=gpu, candidate_image_id=image_id,
                reference_hot=reference, candidate_samples=samples, candidate_hot_mean_seconds=mean,
                candidate_hot_stdev_seconds=statistics.stdev(seconds) if len(seconds) > 1 else None,
                speedup_vs_frozen=before / mean, seconds_saved=before - mean,
                latency_reduction_percent=100 * (before - mean) / before,
                mp4_exact=all(s["mp4_exact"] for s in samples))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--check-input", action="store_true")
    args = parser.parse_args()
    out = args.directory
    baseline = json.loads((out / "reference-baseline.json").read_text())
    clip = out / "input" / baseline["input"]["filename"]
    if sha256(clip) != baseline["input"]["sha256"]:
        parser.exit(1, f"Frozen R1 input SHA256 mismatch: {clip}\n")
    if args.check_input:
        return
    result = compare(out, baseline)
    (out / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"Frozen SwiftVR {result['reference_hot']['mean_seconds']:.2f} s, "
          f"SGLang {result['candidate_hot_mean_seconds']:.2f} s, "
          f"{result['speedup_vs_frozen']:.3f}x. See {out / 'comparison.json'}")
    if result["environment_differences"]:
        print("Measured environments differ in " + ", ".join(result["environment_differences"]))
    if not result["mp4_exact"]:
        parser.exit(1, "MP4 SHA256 mismatch with the frozen SwiftVR output\n")


if __name__ == "__main__":
    main()
