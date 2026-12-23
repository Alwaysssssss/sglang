# SPDX-License-Identifier: Apache-2.0
"""Regenerate cli/PIPELINE_BASE.csv from the measured 29-forward service runs.

Each timing is for one request on one replica. Capacity assumes independent,
continuously busy replicas with no contention. Break-even slowdown is the
per-request latency increase those replicas can tolerate before matching
one instance using all available GPUs. Neither estimate is a concurrency test.
"""

import csv
from pathlib import Path

CLI = Path(__file__).resolve().parents[2] / "docs_always/add_new_mode/add_faceswap/cli"
CONFIGS = {1: ("A3", "torch"), 2: ("C3", "torch"), 4: ("D1", "torch"), 8: ("E1", "p2p")}
STAGES = (
    "prepare_s",
    "input_encoder_s",
    "dit_s",
    "vae_decoder_s",
    "save_output_s",
    "post_s",
)
ENCODER = (
    "text_encoder_s",
    "overlap_guide_decode_vae_s",
    "overlap_parallel_s",
    "reference_and_cleanup_s",
)


def measured(rows):
    runs = {}
    for row in rows:
        if row["scope"] != "main" or row["scenario"] != "main":
            continue
        cards = int(row["cards"])
        if CONFIGS.get(cards) != (row["group"], row["transport"]):
            continue
        key = int(row["frames"]), cards
        if (
            key in runs
            or row["profile"] != "exact"
            or row["status"] != "pass"
            or row["evals"] != "29"
            or row["updates"] != "29"
            or row["algorithm"] != "ulysses"
        ):
            raise ValueError(f"Duplicate or ineligible baseline for {key}")
        timing = {k: float(row[k]) for k in ("net_s", *STAGES, *ENCODER)}
        timing["unattributed_s"] = timing["net_s"] - sum(timing[k] for k in STAGES)
        # Text and guide run concurrently inside overlap_parallel_s.
        timing["encoder_other_s"] = (
            timing["input_encoder_s"]
            - timing["overlap_parallel_s"]
            - timing["reference_and_cleanup_s"]
        )
        if not all(v >= 0 for v in timing.values()) or timing["net_s"] <= 0:
            raise ValueError(f"Inconsistent stage timings for {key}")
        runs[key] = timing
    return runs


def deployment_rows(runs):
    for frames in (90, 362):
        for total in (2, 4, 8):
            single = runs[frames, total]["net_s"]
            for width, (group, transport) in CONFIGS.items():
                if width > total:
                    continue
                replicas = total // width
                timing = runs[frames, width]
                latency = timing["net_s"]
                yield {
                    "frames": frames,
                    "total_gpus": total,
                    "replicas": replicas,
                    "gpus_per_replica": width,
                    "group": group,
                    "transport": transport,
                    **{k: f"{v:.6f}" for k, v in timing.items()},
                    "est_jobs_per_hour": f"{3600 * replicas / latency:.4f}",
                    "est_break_even_slowdown_pct": f"{100 * (replicas * single / latency - 1):.2f}",
                }


if __name__ == "__main__":
    with (CLI / "RESULTS.csv").open(encoding="utf-8-sig", newline="") as src:
        rows = list(deployment_rows(measured(csv.DictReader(src))))
    with (CLI / "PIPELINE_BASE.csv").open("w", encoding="utf-8", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
