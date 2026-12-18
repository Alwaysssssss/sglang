# SPDX-License-Identifier: Apache-2.0
"""Compare FaceSwap batch/bench jobs with recorded single-GPU runs on CPU.

python3 benchmark/faceswap/summarize_parallel.py outputs/faceswap/parallel-* \
    --out outputs/faceswap/comparison --quality

An input may be an output root, a bench-* report, a job directory or metrics.json.
The optional decoded quality check requires NumPy, ffmpeg and ffprobe.
"""

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from datetime import datetime
from functools import lru_cache
from pathlib import Path

if __package__:
    from . import quality
else:
    import quality

REPO = Path(__file__).resolve().parents[2]
DOCS = REPO / "docs_always/add_new_mode/add_faceswap"
# Keep one named BF16 run per operating point. Filtering on profile alone would
# also pick up quantization experiments and repeated-video cache hits.
PROFILES = {
    "cli": "cli",
    "exact": "exact",
    "full": "full",
    "isolated_ffn": "full",
    "eb03a677": "legacy",
    "d37710e0": "legacy",
    "c4a53d42": "fast",
    "1bc6d3eb": "fast",
    "e0db7a27": "fast",
    "speed-fast": "fast",
    "fast-long": "fast",
}
EVENT = re.compile(
    r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+).*?\[Profile\].*?_Log "
    r"(Prepare DiT|Offload DiT|RUN pipeline) cost ([.\d]+) seconds"
)
STAGES = ("dit", "h3", "e2e")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(None)
def log_times(path):
    """Recover denoising without VAE or saving, both inside 'Run DiT cost'."""
    times = []
    if not path.is_file():
        return times
    start = dit = None
    with path.open(encoding="utf-8", errors="replace") as log:
        for line in log:
            if not (match := EVENT.match(line)):
                continue
            stamp, stage, cost = match.groups()
            end, seconds = datetime.fromisoformat(stamp), float(cost)
            if stage == "Prepare DiT":
                start, dit = end, None
            elif stage == "Offload DiT" and start:
                dit = (end - start).total_seconds() - seconds
            elif stage == "RUN pipeline":
                if dit and 0 < dit <= seconds:
                    times.append((seconds, dit))
                start = dit = None
    return times


def find_dit(path, h3):
    # Worker pipeline_s includes a little bookkeeping outside the log timer.
    # Do not pick an arbitrary repeat if two wall times are indistinguishable.
    matches = [dit for t, dit in log_times(path) if abs(t - h3) < 0.1]
    return matches[0] if len(matches) == 1 else None


def history(root):
    refs = defaultdict(dict)
    with (DOCS / "H3_BENCHMARKS.csv").open(encoding="utf-8-sig") as stream:
        for item in csv.DictReader(stream):
            name = PROFILES.get(item["code"])
            if not name:
                continue
            h3 = float(item["h3_s"])
            job = (root / item["video"]).parent
            log = (
                root / item["log_source"]
                if item["log_source"]
                else job.parent / "serve.log"
            )
            refs[int(item["frames"])][name] = {
                "job": job,
                "context": item["context"],
                "forwards": int(item["forwards"]),
                "dit_s": find_dit(log, h3),
                "h3_s": h3,
                "e2e_s": float(item["net_s"]),
            }
    for item in read_json(DOCS / "H3_VAE_RESULTS.json")["full"]:
        if item["variant"] == "both" and item["no_cache"]:
            refs[item["frames"]]["full_no_cache"] = {
                "job": root / item["request"],
                "context": "预加载，无缓存，VAE 编解码融合，追踪",
                "forwards": item["model_evaluations"],
                "dit_s": item["profile"]["dit_s"],
                "h3_s": item["pipeline_s"],
                "e2e_s": item["total_excluding_load_s"],
            }
    return refs


def jobs(paths):
    found = set()
    for path in paths:
        path = path.resolve()
        if not path.exists():
            raise FileNotFoundError(path)
        if path.name.startswith("bench-") and (path / "summary.json").is_file():
            for report in path.glob("*f-*.json"):
                item = read_json(report)
                if item.get("id"):
                    found.add(path.parent / item["id"] / "metrics.json")
        elif path.is_dir():
            found.update(path.rglob("metrics.json"))
        elif path.name == "metrics.json":
            found.add(path)
        else:
            raise ValueError(f"Expected a directory or metrics.json, got {path}")
    if not found:
        raise ValueError("No metrics.json found")
    return sorted(found)


def match_case(job, metrics, refs):
    if "cli" not in refs:
        return "no_reference"
    cli = refs["cli"]["job"]
    meta = cli / "meta.json"
    ref = read_json(meta) if meta.is_file() else {}
    # The published frame_lengths baselines use this canvas and seed. Keep
    # timing comparisons usable in checkouts without the large media archive.
    settings = ref.get("headswap", {})
    if metrics["size"] != settings.get("size", [576, 1024]):
        return "different_canvas"
    if metrics["seed"] != settings.get("seed", 42):
        return "different_seed"
    if not (job / "meta.json").is_file():
        return "shape_seed_only"
    actual = read_json(job / "meta.json")
    for key in ("video", "head_ref_image"):
        src = Path(actual[key])
        if src.parent.parent.name != cli.name:
            return "different_case"
        if ref and src.parts[-3:] != Path(ref[key]).parts[-3:]:
            return "different_input"
    return "case_shape_seed"


def summarize(path, refs, out, check_quality):
    metrics = read_json(path)
    job = path.parent
    denoise = metrics.get("denoise") or {}
    parallel = denoise.get("parallel") or {}
    options = metrics.get("execution") or {}
    launch = metrics.get("launch")
    startup = {}
    if launch and Path(launch).name == launch and launch.startswith("launch-"):
        info = job.parent / launch / "startup.json"
        if info.is_file():
            startup = read_json(info)
    # Older parallel workers did not record the flag in execution_stats.
    # Only a cache-enabled preloaded runner builds the schedule and silence.
    no_cache = options.get("no_cache")
    if no_cache is None and parallel and startup and not metrics.get("reference"):
        no_cache = "schedule_steps" not in startup and "silence_frames" not in startup
    h3 = metrics["pipeline_s"]
    net = metrics["total_s"] - metrics["load_models_s"]
    if not 0 < h3 <= net:
        raise ValueError(f"Invalid H3 or end-to-end timing in {path}")
    frames = metrics["num_frames"]
    baselines = refs.get(frames, {})
    match = match_case(job, metrics, baselines)
    if match not in ("case_shape_seed", "shape_seed_only"):
        baselines = {}
    # Prefer the same outer boundary for single- and multi-GPU jobs. A
    # first request can include one-time initialization outside denoise().
    dit = None
    if not parallel:
        for base in baselines.values():
            if base["job"] == job:
                dit = base["dit_s"]
                break
    if dit is None:
        for log in (job.parent / "serve.log", job.parent.with_suffix(".log")):
            if (dit := find_dit(log, h3)) is not None:
                break
    if dit is None:
        dit = parallel.get("dit_s")
    tp, sp = parallel.get("tp", 1), parallel.get("sp", 1)
    peaks = parallel.get("peak_gib", [metrics.get("peak_allocated_gib")])
    if parallel and (not dit or not 0 < dit <= h3 or len(peaks) != tp * sp):
        raise ValueError(f"Inconsistent DiT timing or per-rank peaks in {path}")
    height, width = metrics["size"]
    profile = "reference" if metrics.get("reference") else "legacy"
    row = {
        "source": str(path),
        "frames": frames,
        "canvas": f"{width}×{height}",
        "seed": metrics["seed"],
        "match": match,
        "profile": denoise.get("profile", options.get("denoise_profile", profile)),
        "tp": tp,
        "sp": sp,
        "sp_algorithm": parallel.get("algorithm", "ulysses") if sp > 1 else None,
        "sp_transport": parallel.get("transport", "torch") if sp > 1 else None,
        "gpus": tp * sp,
        "rows": parallel.get("rows", denoise.get("rows")),
        "shard_rows": parallel.get("shard_rows"),
        "resident_blocks": parallel.get(
            "resident_blocks", denoise.get("resident_blocks")
        ),
        "staging_s": parallel.get("staging_s"),
        "steps": denoise.get("scheduler_steps"),
        "forwards": denoise.get("model_evaluations"),
        "no_cache": no_cache,
        "startup_s": startup.get("total_s"),
        "head_precompute_s": startup.get("head_s"),
        "trace": options.get("trace_latents", False),
        "cold": metrics.get("cold"),
        "head_hit": metrics.get("description_hit"),
        "guide_hit": metrics.get("guide_vae_hit"),
        "peak_gib": json.dumps(peaks),
        "rank0_job_peak_gib": metrics.get("peak_allocated_gib"),
        "total_s": metrics["total_s"],
        "load_s": metrics["load_models_s"],
        "prepare_s": metrics.get("prepare_s"),
        "post_s": metrics.get("post_s"),
        "dit_s": dit,
        "h3_s": h3,
        "e2e_s": net,
        "quality": "not_checked",
    }
    comparisons = []
    for name, base in baselines.items():
        for key, value in base.items():
            row[f"{name}_{key}"] = value
        ratios = []
        for key in STAGES:
            before, after = base[key + "_s"], row[key + "_s"]
            ratio = before / after if before and after else None
            row[f"{name}_{key}_speedup"] = ratio
            ratios.append(ratio)
        comparisons.append((name, base, ratios))
    if check_quality:
        if not baselines:
            row["quality"] = "no_reference"
        else:
            report = quality.compare(baselines["cli"]["job"], job)
            target = out / f"quality-{job.parent.name}-{job.name}.json"
            target.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            row.update(
                quality="pass" if report["passed"] else "fail",
                strict_passed=report["strict_passed"],
                quality_report=str(target),
                errors=" | ".join(report["errors"]),
                **report["summary"],
            )
    return row, comparisons


def fmt(value, digits=2, suffix=""):
    return "—" if value is None else f"{float(value):.{digits}f}{suffix}"


def write_summary(out, results):
    fields = dict.fromkeys(k for row, _ in results for k in row)
    with (out / "summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(row for row, _ in results)
    times = [
        "# FaceSwap 单请求耗时",
        "",
        "端到端仅扣除任务内模型加载，包含准备、H3 和后处理。多卡显存列出 DiT 结束时记录的各卡分配峰值，单卡取整次请求的分配峰值，单位为 GiB。",
        "画质按原版 CLI 成片验收。未检查和缺少同输入基准均不代表通过。",
        "",
        "| 序号 | 帧 | 宽×高 | 配置 | TP/SP | 前向 | 各卡峰值 | DiT 秒 | H3 秒 | 端到端秒 | 画质 | Y SSIM | Y PSNR dB |",
        "|---|---:|---|---|---|---:|---|---:|---:|---:|---|---:|---:|",
    ]
    comparisons = [
        "",
        "## 相对历史单卡的加速比",
        "",
        (
            "加速比为同帧数基准秒数除以本次秒数。历史 DiT 用准备结束至卸载开始的日志时间差，"
            "日志缺失或无法唯一匹配时留空。预热状态、前向数或精度不同会影响对比。"
        ),
        "",
        "| 序号 | 基准 | 输入状态 | 前向 | DiT 秒 | H3 秒 | 端到端秒 | DiT 加速比 | H3 加速比 | 端到端加速比 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    sources = ["", "## 数据来源", ""]
    for index, (row, comps) in enumerate(results, start=1):
        peaks = ", ".join(map(fmt, json.loads(row["peak_gib"])))
        config = row["profile"] + (" --no-cache" if row["no_cache"] else "")
        if row["sp_transport"]:
            config += f" ({row['sp_algorithm']}, {row['sp_transport']})"
        times.append(
            f"| {index} | {row['frames']} | {row['canvas']} | {config} | "
            f"{row['tp']}/{row['sp']} | {row['forwards'] or '—'} | {peaks} | "
            f"{fmt(row['dit_s'])} | {fmt(row['h3_s'])} | {fmt(row['e2e_s'])} | "
            f"{row['quality']} | {fmt(row.get('y_ssim'), 6)} | {fmt(row.get('y_psnr_db'))} |"
        )
        sources.append(f"{index}. {row['source']} （{row['match']}）")
        for name, base, ratios in comps:
            values = [fmt(base[k + "_s"]) for k in STAGES]
            values.extend(fmt(v, suffix="×") for v in ratios)
            comparisons.append(
                f"| {index} | {name} | {base['context']} | {base['forwards']} | "
                + " | ".join(values)
                + " |"
            )
    (out / "summary.md").write_text(
        "\n".join(times + comparisons + sources) + "\n", encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--baseline-root", type=Path, default=REPO / "outputs/faceswap")
    parser.add_argument("--quality", action="store_true", help="Run quality.py on CPU")
    args = parser.parse_args()
    if (args.out / "summary.json").exists():
        parser.error("Use a separate --out directory to preserve the bench report")
    args.out.mkdir(parents=True, exist_ok=True)
    refs = history(args.baseline_root.resolve())
    results = []
    failed = False
    for path in jobs(args.paths):
        try:
            row, comps = summarize(path, refs, args.out, args.quality)
        except (OSError, ValueError, KeyError, ImportError) as error:
            print(f"{path}: {error}", file=sys.stderr)
            failed = True
            continue
        results.append((row, comps))
        failed |= args.quality and row["quality"] != "pass"
        print(path.parent.name, row["frames"], row["match"], row["quality"], flush=True)
    if results:
        write_summary(args.out, results)
        print(args.out / "summary.md")
    return int(failed or not results)


if __name__ == "__main__":
    raise SystemExit(main())
