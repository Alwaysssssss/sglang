"""Exercise SAM3 HTTP contracts and compare object-aligned outputs with original deploy NPZs."""

import argparse
import io
import json
import os
import time
from contextlib import ExitStack, asynccontextmanager
from pathlib import Path
from uuid import uuid4
from zipfile import ZipFile

import numpy as np


def asset_path(path, assets):
    source = Path(path)
    # The reference records absolute paths from the machine which produced them.
    if "assets" in source.parts:
        index = max(i for i, part in enumerate(source.parts) if part == "assets")
        return assets.joinpath(*source.parts[index + 1 :])
    return assets / source


def case_request(case, summary, assets):
    media, mode = case["suite"].split("_")
    source = asset_path(case["input"], assets)
    if media == "image":
        w, h = summary["image_size"]
    else:
        w, h = summary["video"]["width"], summary["video"]["height"]
    body = {
        "mode": mode,
        media + "Path": str(source.resolve()),
        "outputs": ["npz", "rle"],
    }
    if media == "video":
        body.update(taskId=uuid4().hex, scenes=[[0, summary["frames_returned"]]])
    if mode == "concept":
        body["prompt"] = dict(case["prompt"])
        body["prompt"]["boxes"] = [
            dict(item, box=[v * d for v, d in zip(item["box"], (w, h, w, h))])
            for item in case["prompt"].get("boxes", [])
        ]
        if "threshold" in case:
            body["threshold"] = case["threshold"]
    else:
        body["objects"] = []
        if "multimask" in case:
            body["multimask"] = case["multimask"]
        for item in case["objects"]:
            obj = dict(item)
            if "points" in obj:
                obj["points"] = [[x * w, y * h] for x, y in obj["points"]]
            if "box" in obj:
                obj["box"] = [v * d for v, d in zip(obj["box"], (w, h, w, h))]
            if "mask_path" in obj:
                obj["mask_path"] = str(asset_path(obj["mask_path"], assets).resolve())
            body["objects"].append(obj)
    return media, body


def compare(expected, actual):
    for data in (expected, actual):
        ids = data["ids"]
        if ids.ndim != 1 or len(np.unique(ids)) != len(ids):
            raise ValueError("Object IDs must be a vector of unique IDs")
        if data["scores"].shape != (len(ids),) or data["boxes_xyxy_pixels"].shape != (
            len(ids),
            4,
        ):
            raise ValueError("Each object ID must have one score and one XYXY box")
        if data["masks"].ndim != 3 or data["masks"].shape[0] != len(ids):
            raise ValueError("Each object ID must have one two-dimensional mask")
    indices = [np.argsort(data["ids"]) for data in (expected, actual)]
    a, b = indices
    if not np.array_equal(expected["ids"][a], actual["ids"][b]):
        raise ValueError(f"Object IDs differ: {expected['ids']} vs {actual['ids']}")
    masks, other = expected["masks"][a], actual["masks"][b]
    if masks.shape != other.shape:
        raise ValueError(f"Mask dimensions differ: {masks.shape} vs {other.shape}")
    union = (masks | other).sum(axis=(1, 2))
    intersection = (masks & other).sum(axis=(1, 2))
    iou = np.divide(intersection, union, out=np.ones(len(union)), where=union != 0)
    return {
        "objects": len(a),
        "min_iou": float(iou.min(initial=1)),
        "different_pixels": int((masks != other).sum()),
        "max_box_delta_px": float(
            abs(expected["boxes_xyxy_pixels"][a] - actual["boxes_xyxy_pixels"][b]).max(
                initial=0
            )
        ),
        "max_score_delta": float(
            abs(expected["scores"][a] - actual["scores"][b]).max(initial=0)
        ),
    }


def compare_artifacts(folder, result):
    files = result["artifacts"]
    if (folder / "masks.npz").is_file():
        with np.load(folder / "masks.npz") as expected, np.load(files["npz"]) as actual:
            return [compare(expected, actual)]
    frames = sorted((folder / "frames").glob("*.npz"))
    with ZipFile(files["npz"]) as archive:
        if (
            set(archive.namelist()) != {f"{int(p.stem):08d}.npz" for p in frames}
            or not frames
        ):
            raise ValueError("Absolute frame indices differ")
        rows = []
        for frame in frames:
            with (
                np.load(frame) as expected,
                np.load(
                    io.BytesIO(archive.read(f"{int(frame.stem):08d}.npz"))
                ) as actual,
            ):
                rows.append(compare(expected, actual))
        return rows


def run(client, folder, assets):
    case = json.loads((folder / "case.json").read_text())
    summary = json.loads((folder / "summary.json").read_text())
    media, body = case_request(case, summary, assets)
    response = client.post(f"/{media}Mask", json=body)
    response.raise_for_status()
    result = response.json()
    if media == "video":
        if result["code"] != 0:
            raise RuntimeError(result)
        while True:
            response = client.get(f"/videoMask/{body['taskId']}")
            response.raise_for_status()
            result = response.json()
            if result["status"] == "succeeded":
                break
            if result["status"] != "running":
                raise RuntimeError(result)
            time.sleep(0.5)
    return compare_artifacts(folder, result)


def cpu_test_client(checkpoint, output, suites):
    """In-process fixture for CPU alignment when a GPU server is unavailable."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from sglang.multimodal_gen.runtime.sam3.api import create_router
    from sglang.multimodal_gen.runtime.sam3.inference import run_job
    from sglang.multimodal_gen.runtime.sam3.runtime import RuntimeConfig, RuntimeOwner

    owner = RuntimeOwner(RuntimeConfig(checkpoint=checkpoint, device="cpu"))

    @asynccontextmanager
    async def lifespan(app):
        try:
            owner.initialize(suites)
            yield
        finally:
            owner.close()

    async def submit(job):
        return run_job(owner, job)

    app = FastAPI(lifespan=lifespan)
    app.include_router(create_router(submit, output))
    return TestClient(app)


def main():
    import httpx

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--url", help="Running SGLang SAM3 server with a shared output filesystem"
    )
    mode.add_argument(
        "--cpu-checkpoint",
        type=Path,
        help="Run an in-process CPU comparison through the SAM3 router",
    )
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", action="append")
    parser.add_argument("--min-iou", type=float, default=1.0)
    parser.add_argument("--max-box-delta", type=float, default=0.0)
    parser.add_argument("--max-score-delta", type=float, default=0.0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    folders = sorted(p.parent for p in args.reference.glob("*/case.json"))
    if args.case:
        folders = [p for p in folders if p.name in args.case]
        if set(args.case) != {p.name for p in folders}:
            parser.error("Reference case missing")
    if not folders:
        parser.error("No reference cases found")
    with ExitStack() as stack:
        if args.url:
            client = stack.enter_context(
                httpx.Client(base_url=args.url, timeout=3600.0)
            )
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = ""

            suites = {
                json.loads((p / "case.json").read_text())["suite"] for p in folders
            }
            client = stack.enter_context(
                cpu_test_client(args.cpu_checkpoint, args.output, suites)
            )
        report = {}
        for folder in folders:
            rows = run(client, folder, args.assets)
            metrics = {
                "frames": len(rows),
                "object_observations": sum(r["objects"] for r in rows),
                "min_iou": min(r["min_iou"] for r in rows),
                "different_pixels": sum(r["different_pixels"] for r in rows),
                "max_box_delta_px": max(r["max_box_delta_px"] for r in rows),
                "max_score_delta": max(r["max_score_delta"] for r in rows),
            }
            metrics["passed"] = (
                metrics["min_iou"] >= args.min_iou
                and metrics["max_box_delta_px"] <= args.max_box_delta
                and metrics["max_score_delta"] <= args.max_score_delta
            )
            report[folder.name] = metrics
            print(folder.name, metrics, flush=True)
            (args.output / "alignment.json").write_text(json.dumps(report, indent=2))
    return int(any(not r["passed"] for r in report.values()))


if __name__ == "__main__":
    raise SystemExit(main())
