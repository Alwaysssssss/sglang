# SPDX-License-Identifier: Apache-2.0
"""Regression test for transforms and request construction. No neural inference."""

import filecmp
import json
import shutil
import tempfile
from pathlib import Path
from unittest.mock import patch

import bench
import parity
from runtime.faceswap.pipeline import write_json


def replay(engine, case, input_dir=None):
    """Reuse saved Qwen output and H3 video. Never report this as a model run."""
    import batch_headswap_infer as original
    import torch

    out = engine.output_root
    ref = input_dir or engine.data_root / case / "output"

    data = bench.inspect_case(engine.data_root, case)
    request = engine.request(dict(data, seed=42))
    config = ref / "_work/config.json"
    if not config.is_file():
        config = ref / "config.json"
    if config.is_file() and engine.config != json.loads(config.read_text()):
        raise ValueError("Deployment differs from the saved recipe")
    description = (ref / "inputs/face_details.txt").read_text(encoding="utf-8")

    class RecordedRunner:
        conditioner_hit = False
        guide_rgb_transfer_bytes = None

        def __init__(self):
            self.encoder_stats = {"enabled": False, "replay": True}

        def prepare_request(self, actual):
            row = json.loads((job.out / "manifest.jsonl").read_text())
            argv = [
                "--model_cls", "minimax_h3", "--model-variant", "ref2av",
                "--task", "ref2av", "--model_path", str(engine.model),
                "--config_json", str(job.out / "config.json"),
                *original.request_argv(row, request.seed),
            ]  # fmt: skip
            _, expected = original.build_cli_inputs(
                original.build_parser().parse_args(argv)
            )
            if expected != actual:
                raise AssertionError("Input differs from the original H3 CLI")
            return actual

        def set_progress_callback(self, callback):
            pass

        def run_request(self, inputs):
            shutil.copyfile(ref / "headswap_24fps.mp4", inputs["save_result_path"])

        def close(self):
            pass

    with (
        tempfile.TemporaryDirectory(dir=out) as tmp,
        patch.object(engine, "output_root", Path(tmp)),
        patch.object(engine, "_describe", return_value=description),
        patch.object(engine, "runner", RecordedRunner()),
        patch.object(torch.cuda, "reset_peak_memory_stats"),
        patch.object(torch.cuda, "synchronize"),
        patch.object(torch.cuda, "max_memory_allocated", return_value=0),
    ):
        job = engine.prepare(request, "replay")
        engine.infer(job, lambda _: None)
        metrics = engine.post(job)
        result = parity.compare(ref, job.out)
        # Never include the stubbed inference or simulated end-to-end time.
        result["media"] = {
            key: metrics[key]
            for key in ("prepare_s", "post_s", "post_breakdown")
            if key in metrics
        }
        if input_dir is not None:
            # A saved job from this deployment also lets us check the exact
            # container bytes and the preview, beyond decoded pixel parity.
            result["byte_equal"] = {
                name: filecmp.cmp(ref / name, job.out / name, shallow=False)
                for name in (*parity.ARTIFACTS, "head.png", "preview.jpg")
            }
            result["passed"] &= all(result["byte_equal"].values())
    result.update(case=case, mode="recorded_qwen_and_h3")
    report = tempfile.mkdtemp(prefix="replay-", dir=out)
    write_json(Path(report) / "parity.json", result)
    print(f"{case} replay passed={result['passed']} report={report}", flush=True)
    return result["passed"]
