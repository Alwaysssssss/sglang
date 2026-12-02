"""Summarize explicit existing run directories; this command never runs inference."""

import argparse
from pathlib import Path

if __package__:
    from .common import read_json
else:
    from common import read_json


def number(value, scale=1):
    return "-" if value is None else f"{value / scale:.3f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True, nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    lines = [
        "# SAM3 benchmark summary",
        "",
        "Serial HTTP requests; NPZ only. Times are warmed medians in seconds.",
        "Client completion includes status polling. First frame and runtime start at worker runtime creation.",
        "",
        "| Case | Label | Repeats | Completion (s) | First frame (s) | Runtime (s) | FPS | Peak allocated (GiB) | Peak reserved (GiB) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for run in args.runs:
        item = read_json(run / "summary.json")
        if item.get("status") != "completed":
            raise ValueError(f"Run is incomplete: {run}")

        def median(name):
            return number((item.get(name) or {}).get("median"))

        memory = item.get("cuda_memory") or {}
        label = item["server_label"].replace("|", "\\|")
        lines.append(
            f"| {item['case_id']} | {label} | {item['repeats']} | "
            f"{median('client_completion_observed_seconds')} | {median('first_frame_ready_seconds')} | "
            f"{median('runtime_seconds')} | {median('client_frames_per_second')} | "
            f"{number(memory.get('peak_allocated_bytes'), 2**30)} | "
            f"{number(memory.get('peak_reserved_bytes'), 2**30)} |"
        )
    lines += ["", "## Run details", ""]
    for run in args.runs:
        item = read_json(run / "summary.json")
        lines.append(f"- `{item['case_id']}`: `{run.resolve()}`")
        for warning in item.get("warnings", []):
            lines.append(f"  - {warning}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
