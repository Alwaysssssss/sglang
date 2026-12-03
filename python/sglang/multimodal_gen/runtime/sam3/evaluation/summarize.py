"""Summarize explicit existing runs by task, then sample; never runs inference."""

import argparse
from pathlib import Path

if __package__:
    from .common import read_json
    from .profile_v1 import TASKS
else:
    from common import read_json
    from profile_v1 import TASKS


def number(value, scale=1):
    return "-" if value is None else f"{value / scale:.3f}"


def summarize_runs(runs, output):
    rows = [(Path(run), read_json(Path(run) / "summary.json")) for run in runs]
    order = {task: index for index, task in enumerate(TASKS)}
    rows.sort(
        key=lambda row: (
            order.get(row[1].get("task"), 99),
            row[1].get("media", ""),
            row[1].get("sample", row[1]["case_id"]),
        )
    )
    lines = [
        "# SAM3 infra 性能基线",
        "",
        "按任务、样本分别列出预热后的中位数。RLE 编码/写出计入耗时；可视化在计时外生成。",
        "",
        "| 任务 | 样本 | 版本标签 | 格式 | 重复 | 端到端(s) | 首帧就绪(s) | 传播(s) | FPS | 峰值allocated(GiB) | 分配增量(GiB) | 对象数范围 |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for run, item in rows:
        if item.get("status") != "completed":
            raise ValueError(f"Not a completed performance run: {run}")

        def median(name):
            return number((item.get(name) or {}).get("median"))

        memory = item.get("cuda_memory") or {}
        task = item.get("task", item["case_id"])
        sample = item.get("sample", item["case_id"])
        counts = item.get("objects_per_frame") or {}
        propagation = (
            number(
                ((item.get("stage_seconds") or {}).get("propagate") or {}).get("median")
            )
            if item["media"] == "video"
            else "-"
        )
        lines.append(
            f"| {TASKS.get(task, task)} | {sample} | {item.get('server_label', '-')} | {','.join(item['outputs'])} | {item['repeats']} | "
            f"{median('client_completion_observed_seconds')} | {median('first_frame_ready_seconds')} | "
            f"{propagation} | {median('client_frames_per_second') if item['media'] == 'video' else '-'} | "
            f"{number(memory.get('peak_allocated_bytes'), 2**30)} | "
            f"{number(item.get('peak_allocated_increment_bytes'), 2**30)} | {counts.get('min','-')}–{counts.get('max','-')} |"
        )
    lines += [
        "",
        "端到端含客户端状态轮询；首帧为 worker 内部结果就绪时间。传播时间含 RLE 写出，写出耗时是其子项。",
        "",
        "## 用例记录",
        "",
    ]
    for run, item in rows:
        lines.append(f"- `{item['case_id']}`: `{run.resolve()}`")
        for warning in item.get("warnings", []):
            lines.append(f"  - {warning}")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True, nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(summarize_runs(args.runs, args.output))


if __name__ == "__main__":
    main()
