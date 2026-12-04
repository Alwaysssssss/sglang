"""Portable Markdown/JSON reports; metadata-only operations need no ML packages."""

from __future__ import annotations

import os
from pathlib import Path

from profile_v1 import TASKS
from suite_config import read, write
from common import expected_frames


def sam2_report(root, record):
    import xml.etree.ElementTree as ET

    suite = ET.parse(root / "results.xml").getroot().find("testsuite")
    lines = [
        "# SAM2 兼容接口评测",
        "",
        f"镜像 `{record['image_id']}`，GPU {record['docker']['gpu']}。",
        f"共 {suite.get('tests')} 个用例，失败 {suite.get('failures')}，"
        f"错误 {suite.get('errors')}，跳过 {suite.get('skipped')}。",
        "",
        "图片耗时取同步请求时长。视频耗时从提交开始，到首次查询到终态为止。"
        "中位数仅使用正式测量。",
        "",
        "| 用例 | 预热次数 | 正式次数 | HTTP 中位数（秒） |",
        "|---|---:|---:|---:|",
    ]
    for path in sorted((root / "runs").glob("*/timing.json")):
        timing = read(path)
        lines.append(
            f"| `{path.parent.name}` | {timing['warmup']} | "
            f"{len(timing['http_seconds'])} | {timing['median_http_seconds']:.3f} |"
        )
    lines += [
        "",
        "[逐项测试结果](results.xml) · [请求耗时和原始产物](runs/) · "
        "[测试日志](measure.log) · [服务日志](service.log)",
    ]
    (root / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def relocated(path, root, aliases=()):
    path = Path(path)
    if not path.is_absolute():
        return Path(root) / path
    if path.exists():
        return path
    for old, new in sorted(aliases, key=lambda pair: len(str(pair[0])), reverse=True):
        try:
            return Path(new) / path.relative_to(old)
        except ValueError:
            continue
    return path


def load_runs(root, aliases=()):
    """Read standard suites, prior plan outputs, or one explicit case run."""
    root = Path(root).resolve()
    if root.is_file():
        progress_path, root = root, root.parent
    else:
        progress_path = next(
            (
                p
                for p in (root / "progress.json", root / "measured/progress.json")
                if p.is_file()
            ),
            None,
        )
    if (root / "manifest.json").is_file():
        manifest = read(root / "manifest.json")
        progress = {"completed": {manifest["case_id"]: str(root)}, "failed": {}}
    elif progress_path is not None:
        progress = read(progress_path)
    else:
        raise ValueError(f"No suite/progress/manifest found: {root}")
    entries = {}
    failures = dict(progress.get("failed", {}))
    for cid, relative in progress.get("completed", {}).items():
        run = relocated(relative, root, aliases)
        try:
            manifest, summary, case = (
                read(run / name)
                for name in ("manifest.json", "summary.json", "case.json")
            )
            if (
                manifest.get("status") != "completed"
                or summary.get("status") != "completed"
                or manifest["case_id"] != cid
            ):
                raise ValueError("The run is not a completed measured case")
            entries[cid] = {
                "run": run,
                "manifest": manifest,
                "summary": summary,
                "case": case,
            }
        except (OSError, ValueError, KeyError) as error:
            failures[cid] = {"error": str(error)}
    return entries, {"root": root, "progress": progress, "failed": failures}


def metric(summary, name):
    item = summary.get(name)
    return item.get("median") if isinstance(item, dict) else None


def number(value, multiplier=1, digits=3):
    return "—" if value is None else f"{value * multiplier:.{digits}f}"


def k_range(summary):
    counts = summary.get("objects_per_frame") or {}
    low, high = counts.get("min"), counts.get("max")
    return "—" if low is None else str(low) if low == high else f"{low}–{high}"


def sorted_entries(entries):
    order = {name: i for i, name in enumerate(TASKS)}
    return sorted(
        entries.items(),
        key=lambda item: (
            order.get(item[1]["summary"].get("task"), 99),
            item[1]["summary"].get("media", ""),
            item[1]["summary"].get("sample", item[0]),
        ),
    )


def report(root, output=None, aliases=()):
    entries, info = load_runs(root, aliases)
    root = info["root"]
    output = Path(output or root / "report")
    output.mkdir(parents=True, exist_ok=True)
    index_path = output / "render_index.json"
    renders = read(index_path) if index_path.exists() else {}
    suite = read(root / "suite.json") if (root / "suite.json").is_file() else {}
    rows = {}
    for cid, entry in sorted_entries(entries):
        item, manifest = entry["summary"], entry["manifest"]
        frames = len(expected_frames(entry["case"]))
        runtime = metric(item, "runtime_seconds")
        artifact_name = manifest.get("artifacts", {}).get("rle") or manifest.get(
            "artifacts", {}
        ).get("npz")
        raw = (
            os.path.relpath(entry["run"] / artifact_name, output)
            if artifact_name
            else None
        )
        rows[cid] = {
            "case_id": cid,
            "task": item.get("task", cid),
            "sample": item.get("sample", Path(entry["case"].get("asset", cid)).stem),
            "media": item["media"],
            "target": item.get("target"),
            "repeats": item["repeats"],
            "warmup_requests": item.get("warmup_requests"),
            "runtime_seconds": item.get("runtime_seconds"),
            "http_completion_seconds": item.get("client_completion_observed_seconds"),
            "direct_completion_seconds": item.get("direct_completion_seconds"),
            "first_frame_ready_seconds": item.get("first_frame_ready_seconds"),
            "stage_seconds": item.get("stage_seconds"),
            "frame_write_seconds": item.get("frame_write_seconds"),
            "cuda_memory": item.get("cuda_memory"),
            "peak_allocated_increment_bytes": item.get(
                "peak_allocated_increment_bytes"
            ),
            "frames": frames,
            "runtime_frames_per_second": (
                frames / runtime if runtime and item["media"] == "video" else None
            ),
            "objects_per_frame": item.get("objects_per_frame"),
            "run": os.path.relpath(entry["run"], output),
            "rle": renders.get(cid, {}).get("rle", raw),
            "visualization": renders.get(cid, {}).get("visualization"),
        }
    result = {
        "schema_version": 1,
        "kind": "sam3_evaluation_report",
        "label": suite.get("label"),
        "status": suite.get("status", info["progress"].get("status")),
        "completed_cases": len(rows),
        "selected_cases": len(
            suite.get(
                "case_ids", info["progress"].get("identity", {}).get("case_ids", rows)
            )
        ),
        "failed": info["failed"],
        "results": rows,
    }
    if entries:
        first = next(iter(entries.values()))
        measurement = first["run"] / "repeat_001/measurement.json"
        metrics = (
            (read(measurement).get("benchmark_metrics") or {})
            if measurement.is_file()
            else {}
        )
        result["environment"] = metrics.get("environment", {})
        result["runtime_config"] = metrics.get("runtime_config", {})
        result["model_events"] = (metrics.get("owner_status") or {}).get("events", [])
    write(output / "results.json", result)
    lines = [
        "# SAM3 评测结果",
        "",
        f"标签：`{suite.get('label', '历史记录')}`；已完成 **{len(rows)}/{result['selected_cases']}** 项，失败 **{len(info['failed'])}** 项；状态：`{result['status']}`。",
        "",
        "下表为预热后中位数，RLE编码/写出计入耗时。模型初始化、启动预热及逐例预热单独记录。",
        "",
    ]
    env = result.get("environment") or {}
    if env:
        lines += [
            f"环境：{env.get('gpu_name')}；Torch {env.get('torch_version')} / CUDA {env.get('cuda_version')}。",
            "",
        ]
    settings = result.get("runtime_config") or {}
    if settings:
        lines += [
            f"模型配置：compile={settings.get('compile')}，threads={settings.get('threads')}，seed={settings.get('seed')}。",
            "",
        ]

    def pivot(title, media, getter):
        selected = [row for row in rows.values() if row["media"] == media]
        if not selected:
            return
        samples = list(dict.fromkeys(row["sample"] for row in selected))
        tasks = list(dict.fromkeys(row["task"] for row in selected))
        lines.extend(
            [
                "## " + title,
                "",
                "| 任务 | " + " | ".join(samples) + " |",
                "|---|" + "---:|" * len(samples),
            ]
        )
        for task in tasks:
            cells = []
            for sample in samples:
                item = next(
                    (
                        r
                        for r in selected
                        if r["task"] == task and r["sample"] == sample
                    ),
                    None,
                )
                cells.append(getter(item) if item else "—")
            lines.append("| " + " | ".join([TASKS.get(task, task), *cells]) + " |")
        lines.append("")

    pivot(
        "图片推理＋RLE耗时（ms）",
        "image",
        lambda row: number(metric(row, "runtime_seconds"), 1000, 1),
    )
    pivot(
        "视频推理＋RLE耗时（s）",
        "video",
        lambda row: number(metric(row, "runtime_seconds")),
    )
    pivot(
        "视频峰值显存（GiB，PyTorch allocated）",
        "video",
        lambda row: number(
            (row.get("cuda_memory") or {}).get("peak_allocated_bytes"), 1 / 2**30, 2
        ),
    )
    pivot("视频输出对象数范围", "video", k_range)
    empty = [
        cid
        for cid, row in rows.items()
        if (row.get("objects_per_frame") or {}).get("max") == 0
    ]
    if empty:
        lines += [
            "全程空输出："
            + "、".join(f"`{cid}`" for cid in empty)
            + "。原始结果保留。",
            "",
        ]
    lines += ["## 输出入口", "", "| 用例 | 原始输出 | 可视化 |", "|---|---|---|"]
    for cid, row in rows.items():
        raw = f"[RLE]({row['rle']})" if row["rle"] else "—"
        visual = (
            f"[{'MP4' if row['media']=='video' else 'PNG'}]({row['visualization']})"
            if row["visualization"]
            else "未生成"
        )
        lines.append(f"| {cid} | {raw} | {visual} |")
    lines += [
        "",
        "[逐项完整指标](DETAILS.md) · [机器可读JSON](results.json)。",
        "",
        "可视化直接渲染第一次正式推理保存的原始mask与ID，生成位于计时外。显存包含该worker已常驻的模型。",
        "",
    ]
    if info["failed"]:
        lines += ["## 未完成或失败用例", ""]
        for cid, error in info["failed"].items():
            lines.append(
                f"- `{cid}`：{error.get('error', error) if isinstance(error, dict) else error}"
            )
    if suite.get("error"):
        lines += ["", "本轮执行信息：`" + str(suite["error"]) + "`", ""]
    (output / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    detail = [
        "# 逐项完整指标",
        "",
        "| 用例 | 重复 | runtime(s) | HTTP完成(s) | 直接调用(s) | 首帧(s) | 传播(s) | RLE写出(s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cid, row in rows.items():
        propagation = (row.get("stage_seconds") or {}).get("propagate") or {}
        detail.append(
            f"| {cid} | {row['repeats']} | {number(metric(row,'runtime_seconds'))} | {number(metric(row,'http_completion_seconds'))} | {number(metric(row,'direct_completion_seconds'))} | {number(metric(row,'first_frame_ready_seconds'))} | {number(propagation.get('median'))} | {number(metric(row,'frame_write_seconds'))} |"
        )
    detail += [
        "",
        "runtime从任务准备到RLE写出完成；HTTP完成含状态轮询与会话清理。传播时间已包含RLE写出，不重复相加。重复次数范围及各阶段原始值保存在JSON和各用例measurement.json。",
        "",
    ]
    detail += [
        "## 帧率与显存",
        "",
        "| 用例 | 帧数 | runtime FPS | peak allocated(GiB) | peak reserved(GiB) | allocated增量(GiB) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for cid, row in rows.items():
        memory = row.get("cuda_memory") or {}
        detail.append(
            f"| {cid} | {row['frames']} | {number(row['runtime_frames_per_second'])} | {number(memory.get('peak_allocated_bytes'),1/2**30)} | {number(memory.get('peak_reserved_bytes'),1/2**30)} | {number(row['peak_allocated_increment_bytes'],1/2**30)} |"
        )
    (output / "DETAILS.md").write_text("\n".join(detail), encoding="utf-8")
    return result


def compare_reports(reference, candidate, output, aliases=(), mask_requested=False):
    ref, ref_info = load_runs(reference, aliases)
    cand, cand_info = load_runs(candidate, aliases)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rows = {}
    for cid in sorted(ref.keys() & cand.keys()):
        a, b = ref[cid], cand[cid]
        signatures = []
        for entry in (a, b):
            m = entry["manifest"]
            signatures.append(
                (
                    m.get("case_sha256"),
                    (m.get("input") or {}).get("sha256"),
                    (m.get("checkpoint") or {}).get("sha256"),
                )
            )
        same = all(signatures[0]) and signatures[0] == signatures[1]
        before, after = metric(a["summary"], "runtime_seconds"), metric(
            b["summary"], "runtime_seconds"
        )
        rows[cid] = {
            "comparable": same,
            "reference_runtime_seconds": before,
            "candidate_runtime_seconds": after,
            "runtime_change_percent": (
                (after / before - 1) * 100
                if same and before and after is not None
                else None
            ),
            "reference_objects": k_range(a["summary"]),
            "candidate_objects": k_range(b["summary"]),
            "reference_peak_allocated_bytes": (
                a["summary"].get("cuda_memory") or {}
            ).get("peak_allocated_bytes"),
            "candidate_peak_allocated_bytes": (
                b["summary"].get("cuda_memory") or {}
            ).get("peak_allocated_bytes"),
        }
    if not rows:
        raise ValueError("No common completed case IDs to compare")
    result = {
        "schema_version": 1,
        "kind": "sam3_evaluation_comparison",
        "results": rows,
        "reference_only": sorted(ref.keys() - cand.keys()),
        "candidate_only": sorted(cand.keys() - ref.keys()),
        "reference_failed": ref_info["failed"],
        "candidate_failed": cand_info["failed"],
        "mask_check_requested": mask_requested,
    }
    masks = (
        read(output / "mask_comparison.json")
        if (output / "mask_comparison.json").is_file()
        else {}
    )
    write(output / "comparison.json", result)
    lines = [
        "# SAM3 评测对比",
        "",
        "变化为candidate相对reference的runtime中位数变化，负值表示candidate耗时更短。素材、权重和请求身份不同的用例标为不可比。",
        "",
        "| 用例 | reference(s) | candidate(s) | 变化 | 对象数 原/新 | 显存GiB 原/新 | mask检查 |",
        "|---|---:|---:|---:|---|---:|---|",
    ]
    for cid, item in rows.items():
        delta = (
            number(item["runtime_change_percent"], 1, 1) + "%"
            if item["runtime_change_percent"] is not None
            else "不可比"
        )
        mask = masks.get(cid)
        status = (
            ("未完成" if mask_requested else "未请求")
            if mask is None
            else "一致" if mask.get("passed") else "有差异/错误"
        )
        link = f"[{status}](mask_details/{cid}.json)" if mask else status
        lines.append(
            f"| {cid} | {number(item['reference_runtime_seconds'])} | {number(item['candidate_runtime_seconds'])} | {delta} | {item['reference_objects']} / {item['candidate_objects']} | {number(item['reference_peak_allocated_bytes'],1/2**30,2)} / {number(item['candidate_peak_allocated_bytes'],1/2**30,2)} | {link} |"
        )
    lines += [
        "",
        "对象数变化直接列出；原始空输出保留在各自评测记录中。mask检查仅在显式指定--check-masks时执行，默认比较mask、ID顺序、框和分数的完全一致性。",
        "",
        "[完整JSON](comparison.json)。",
        "",
    ]
    (output / "README.md").write_text("\n".join(lines), encoding="utf-8")
    return result
