"""Run the original SAM3 deploy tasks in a separate CPU/FP32 reference process."""

import argparse
import json
import os
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
from sam3_alignment import asset_path


class CpuPlacement(torch.overrides.TorchFunctionMode):
    """Translate explicit CUDA allocation and BF16 transport casts in upstream inference.

    CPU runs both sides in FP32. Attention, mask prediction, memory propagation,
    prompt handling, preprocessing and output conversion still run upstream.
    """

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = dict(kwargs or {})
        if func in (torch.Tensor.cuda, torch.Tensor.pin_memory):
            return args[0]
        if str(kwargs.get("device", "")).startswith("cuda"):
            kwargs["device"] = "cpu"
        if func is torch.Tensor.to:
            args = tuple(
                "cpu"
                if isinstance(v, (str, torch.device)) and str(v).startswith("cuda")
                else torch.float32
                if v is torch.bfloat16
                else v
                for v in args
            )
            if kwargs.get("dtype") is torch.bfloat16:
                kwargs["dtype"] = torch.float32
        return func(*args, **kwargs)


def main():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument(
        "--assets", type=Path, help="Media and prompt masks (default: ORIGINAL/assets)"
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--cases",
        type=Path,
        required=True,
        help="Reference folders containing case.json",
    )
    parser.add_argument("--case", action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    sys.path.insert(0, str(options.original.resolve()))
    from deploy.runtime import RuntimeConfig, RuntimeOwner
    from deploy.tasks import run_case
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model.sam3_video_predictor import Sam3VideoPredictor
    from sam3.model_builder import build_sam3_image_model
    from sam3.perflib import connected_components as cc

    torch.set_num_threads(8)
    torch.manual_seed(0)
    cases = [
        json.loads((options.cases / name / "case.json").read_text())
        for name in options.case
    ]
    with ExitStack() as stack:
        stack.enter_context(CpuPlacement())
        # The upstream TorchCodec CPU loader reads the CUDA index before deciding
        # which decoder to use. The decoder itself runs on CPU with offload enabled.
        stack.enter_context(patch.object(torch.cuda, "current_device", return_value=0))
        # Upstream's CPU component-labeling loop stacks an empty list on frames
        # without detections. Bypass it only for the unique empty-input result.
        label_components = cc.connected_components_cpu

        def cpu_components(values):
            if not values.numel():
                return torch.zeros_like(values, dtype=torch.int64), torch.zeros_like(
                    values, dtype=torch.int64
                )
            return label_components(values)

        stack.enter_context(
            patch.object(cc, "connected_components_cpu", cpu_components)
        )
        owner = RuntimeOwner(RuntimeConfig(checkpoint=options.checkpoint))
        stack.callback(owner.close)
        owner._torch = torch
        owner.synchronize = lambda: None
        if any(
            c["suite"].startswith("image") or c["suite"] == "video_instance"
            for c in cases
        ):
            owner.image_model = build_sam3_image_model(
                checkpoint_path=str(options.checkpoint),
                load_from_HF=False,
                device="cpu",
                enable_inst_interactivity=True,
            )
            owner.image_processor = Sam3Processor(owner.image_model, device="cpu")
        if any(c["suite"].startswith("video") for c in cases):
            owner.video_predictor = Sam3VideoPredictor(
                checkpoint_path=str(options.checkpoint),
                async_loading_frames=True,
                video_loader_type="torchcodec",
            )
        assets = options.assets or options.original / "assets"
        for case in cases:
            case["input"] = str(asset_path(case["input"], assets).resolve())
            for obj in case.get("objects", []):
                if "mask_path" in obj:
                    obj["mask_path"] = str(
                        asset_path(obj["mask_path"], assets).resolve()
                    )
            report = run_case(owner, case, options.output, overlay=False)
            print(case["name"], report["status"], flush=True)
            if report["status"] != "passed":
                raise RuntimeError(report["checks"])


if __name__ == "__main__":
    main()
