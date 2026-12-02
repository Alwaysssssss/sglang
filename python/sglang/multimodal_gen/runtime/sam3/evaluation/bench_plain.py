"""Direct SAM3 runs with the same NPZ-only protocol as the HTTP benchmark.

The origin branch imports its model and Owner from the preserved checkout.
It deliberately does not import SGLang, including SGLang's output helpers.
"""

from __future__ import annotations

import copy
import importlib
import importlib.machinery
import io
import os
import sys
import time
import types
from contextlib import closing, contextmanager
from pathlib import Path
from zipfile import ZipFile

SUITES = {"image_concept", "image_instance", "video_concept", "video_instance"}


def _origin_modules(original_root):
    root = Path(original_root).resolve(strict=True)
    source = root / "deploy"
    if not (source / "runtime.py").is_file():
        raise FileNotFoundError(source / "runtime.py")
    loaded = sys.modules.get("sam3")
    if loaded is not None:
        location = Path(loaded.__file__).resolve()
        if not location.is_relative_to(root):
            raise RuntimeError(f"Another top-level sam3 package is loaded: {location}")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    name = "_sam3_benchmark_origin_deploy"
    if name in sys.modules:
        existing = Path(next(iter(sys.modules[name].__path__))).resolve()
        if existing != source:
            raise RuntimeError(
                "Origin deploy alias already belongs to another checkout"
            )
    else:
        package = types.ModuleType(name)
        package.__path__ = [str(source)]
        package.__package__ = name
        package.__spec__ = importlib.machinery.ModuleSpec(
            name, loader=None, is_package=True
        )
        sys.modules[name] = package
    return (
        importlib.import_module(name + ".runtime"),
        importlib.import_module(name + ".video_ops"),
    )


def create_owner(edition, original_root, checkpoint):
    """Initialize and warm both resident models once, outside task timing."""
    if edition == "origin":
        runtime, video_ops = _origin_modules(original_root)
        owner = runtime.RuntimeOwner(
            runtime.RuntimeConfig(
                checkpoint=Path(checkpoint), compile=False, threads=8, seed=0
            )
        )
        owner._benchmark_video_ops = video_ops
        owner._benchmark_origin_root = str(Path(original_root).resolve())
    elif edition == "current":
        os.environ["SGLANG_SAM3_BENCHMARK_METRICS"] = "1"
        from sglang.multimodal_gen.runtime.sam3.runtime import (
            RuntimeConfig,
            RuntimeOwner,
        )

        owner = RuntimeOwner(
            RuntimeConfig(
                checkpoint=Path(checkpoint),
                device="cuda",
                compile=False,
                threads=8,
                seed=0,
            )
        )
    else:
        raise ValueError("edition must be origin or current")
    owner.initialize(SUITES)
    owner.warm_up(SUITES)
    return owner


def source_identity(owner, edition):
    """Record the loaded code locations rather than the invoking directory."""
    record = {
        "edition": edition,
        "owner_module": owner.__class__.__module__,
        "owner_source": sys.modules[owner.__class__.__module__].__file__,
        "predictor_class": owner.video_predictor.__class__.__module__
        + "."
        + owner.video_predictor.__class__.__name__,
    }
    if edition == "origin":
        record["sam3_source"] = sys.modules["sam3"].__file__
        record["origin_root"] = owner._benchmark_origin_root
        record["sglang_imported"] = "sglang" in sys.modules
    return record


@contextmanager
def _measure_native_next(predictor, counter):
    original = predictor.handle_stream_request

    def measured(request):
        iterator = iter(original(request))
        try:
            while True:
                started = time.perf_counter()
                try:
                    item = next(iterator)
                except StopIteration:
                    counter["native_next_seconds"] += time.perf_counter() - started
                    return
                counter["native_next_seconds"] += time.perf_counter() - started
                counter["native_yields"] += 1
                yield item
        finally:
            close = getattr(iterator, "close", None)
            if close is not None:
                close()

    predictor.handle_stream_request = measured
    try:
        yield
    finally:
        predictor.handle_stream_request = original


def _arrays(result, height, width):
    import numpy as np

    masks = np.asarray(result["masks"], dtype=bool)
    ids = np.asarray(result["ids"])
    boxes = np.asarray(result["boxes"])
    scores = np.asarray(result["scores"])
    if masks.shape != (len(ids), height, width):
        raise ValueError("Unexpected mask dimensions")
    if ids.ndim != 1 or len(np.unique(ids)) != len(ids):
        raise ValueError("Unexpected object IDs")
    if boxes.shape != (len(ids), 4) or scores.shape != (len(ids),):
        raise ValueError("Unexpected boxes or score dimensions")
    if not np.isfinite(boxes).all() or not np.isfinite(scores).all():
        raise ValueError("Non-finite model output")
    return dict(masks=masks, ids=ids, boxes_xyxy_pixels=boxes, scores=scores)


def _save_npz(destination, result, height, width):
    import numpy as np

    np.savez_compressed(destination, **_arrays(result, height, width))


def _normalized(request, width, height):
    prompt = copy.deepcopy(request.get("prompt"))
    objects = copy.deepcopy(request.get("objects", []))
    scale = [width, height, width, height]
    if prompt:
        for item in prompt.get("boxes", []):
            item["box"] = [value / size for value, size in zip(item["box"], scale)]
    for obj in objects:
        if obj.pop("frame", 0) != 0:
            raise ValueError(
                "The origin comparison supports initial frame-zero prompts only"
            )
        if obj.get("box") is not None:
            obj["box"] = [value / size for value, size in zip(obj["box"], scale)]
        obj["points"] = [[x / width, y / height] for x, y in obj.get("points", [])]
    return prompt, objects


def _origin_run(owner, case, source, request, out, started):
    """Keep old Owner/seed/stream code; replace only legacy visualization exports."""
    from PIL import Image

    stages = {}
    frame_write = 0.0
    first_frame = None
    if case["media"] == "image":
        tick = time.perf_counter()
        with Image.open(source) as opened:
            image = opened.convert("RGB")
        width, height = image.size
        prompt, objects = _normalized(request, width, height)
        stages["prepare"] = time.perf_counter() - tick
        tick = time.perf_counter()
        prediction = (
            owner.image_concept(image, prompt, request.get("threshold", 0.5))
            if request["mode"] == "concept"
            else owner.image_instances(image, objects, request.get("multimask", False))
        )
        stages["encode_and_segment"] = time.perf_counter() - tick
        tick = time.perf_counter()
        artifact = out / "masks.npz"
        _save_npz(artifact, prediction, height, width)
        objects_output = [
            {"id": int(oid), "bbox": box.tolist(), "score": float(score)}
            for oid, box, score in zip(
                prediction["ids"], prediction["boxes"], prediction["scores"]
            )
        ]
        result = {
            "size": [height, width],
            "objects": objects_output,
            "artifacts": {"npz": str(artifact)},
        }
        stages["export"] = time.perf_counter() - tick
        core = time.perf_counter() - started
        return (
            result,
            dict(
                runtime_seconds=core,
                first_frame_ready_seconds=None,
                frame_write_seconds=0.0,
                frames_written=0,
                stage_seconds=stages,
                video_loader=None,
            ),
            artifact,
        )

    ops = owner._benchmark_video_ops
    tick = time.perf_counter()
    info = ops.probe_video(str(source))
    prompt, objects = _normalized(request, info["width"], info["height"])
    stages["prepare"] = time.perf_counter() - tick
    tick = time.perf_counter()
    with owner.video_session(str(source)) as sid:
        native = ops.session_info(owner, sid)
        info.update(native)
        scenes = request.get("scenes") or [[0, native["num_frames"]]]
        if len(scenes) != 1 or scenes[0][0] != 0:
            raise ValueError(
                "The origin comparison supports a single scene beginning at zero"
            )
        target = scenes[0][1]
        if not 0 < target <= native["num_frames"]:
            raise ValueError("Requested frames outside the video")
        state = owner.video_predictor._get_session(sid)["state"]
        cache = getattr(state.get("input_batch"), "img_batch", None)
        loader = {
            "video_loader_type": owner.video_predictor.video_loader_type,
            "async_loading_frames": owner.video_predictor.async_loading_frames,
            "frame_cache_class": type(cache).__name__,
        }
        stages["encode"] = time.perf_counter() - tick
        tick = time.perf_counter()
        if request["mode"] == "concept":
            ops.seed_concept(owner, sid, prompt, request.get("threshold", 0.5))
        else:
            ops.seed_instances(
                owner, sid, str(source), objects, request.get("multimask", False)
            )
        stages["segment"] = time.perf_counter() - tick
        tick = time.perf_counter()
        artifact = out / "frames.zip"
        count = 0
        with closing(
            owner.video_predictor.handle_stream_request(
                ops.stream_request(
                    sid,
                    "video_" + request["mode"],
                    target,
                    request.get("threshold", 0.5),
                )
            )
        ) as stream, ZipFile(artifact, "w") as archive:
            for item in stream:
                frame = int(item["frame_index"])
                if frame != count:
                    raise ValueError("Unexpected native output frame order")
                prediction = ops.normalize_video_output(
                    item["outputs"], info["width"], info["height"]
                )
                if first_frame is None:
                    first_frame = time.perf_counter() - started
                writing = time.perf_counter()
                data = io.BytesIO()
                _save_npz(data, prediction, info["height"], info["width"])
                archive.writestr(f"{frame:08d}.npz", data.getvalue())
                frame_write += time.perf_counter() - writing
                count += 1
        if count != target:
            raise ValueError("Native predictor returned an incomplete video")
        stages["propagate"] = time.perf_counter() - tick
        result = {
            "size": [info["height"], info["width"]],
            "frames": count,
            "artifacts": {"npz": str(artifact)},
        }
        core = time.perf_counter() - started
    return (
        result,
        dict(
            runtime_seconds=core,
            first_frame_ready_seconds=first_frame,
            frame_write_seconds=frame_write,
            frames_written=count,
            stage_seconds=stages,
            video_loader=loader,
        ),
        artifact,
    )


def run_one(owner, edition, case, assets, out):
    """Return (response, measurement, artifact), leaving JSON/validation to the driver.

    wall_seconds includes session cleanup. runtime_seconds stops after NPZ export
    and excludes cleanup. native_next_seconds excludes normalization and writing.
    No new synchronization is inserted inside the per-frame loop.
    """
    import torch

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any((out / name).exists() for name in ("masks.npz", "frames.zip")):
        raise FileExistsError("Output artifact already exists")
    source = (Path(assets) / case["asset"]).resolve(strict=True)
    request = copy.deepcopy(case["request"])
    if request.get("outputs") != ["npz"]:
        raise ValueError("The comparison protocol requires NPZ-only output")
    request[case["media"] + "Path"] = str(source)
    for obj in request.get("objects", []):
        if "mask_path" in obj:
            obj["mask_path"] = str(
                (Path(assets) / obj["mask_path"]).resolve(strict=True)
            )
    counter = {"native_next_seconds": 0.0, "native_yields": 0}
    with owner.locked(), _measure_native_next(owner.video_predictor, counter):
        owner.synchronize()
        torch.cuda.reset_peak_memory_stats(0)
        before = {
            "allocated_before_bytes": int(torch.cuda.memory_allocated(0)),
            "reserved_before_bytes": int(torch.cuda.memory_reserved(0)),
        }
        started = time.perf_counter()
        if edition == "origin":
            result, metrics, artifact = _origin_run(
                owner, case, source, request, out, started
            )
        elif edition == "current":
            from sglang.multimodal_gen.runtime.sam3.inference import run_job

            # Imports happen only on the current branch and before its first
            # untimed case warmup; create_owner already imports this package.
            result = run_job(
                owner,
                {
                    "media": case["media"],
                    "legacy": False,
                    "source": str(source),
                    "body": request,
                    "out": str(out),
                },
            )
            metrics = result["benchmark_metrics"]
            artifact = Path(result["artifacts"]["npz"])
        else:
            raise ValueError("edition must be origin or current")
        owner.synchronize()
        wall = time.perf_counter() - started
        memory = {
            **before,
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(0)),
            "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(0)),
            "allocated_after_cleanup_bytes": int(torch.cuda.memory_allocated(0)),
            "reserved_after_cleanup_bytes": int(torch.cuda.memory_reserved(0)),
        }
    measurement = {
        "wall_seconds": wall,
        "wall_includes_session_cleanup": True,
        "runtime_seconds": metrics["runtime_seconds"],
        "first_frame_ready_seconds": metrics["first_frame_ready_seconds"],
        "frame_write_seconds": metrics["frame_write_seconds"],
        "stage_seconds": metrics["stage_seconds"],
        "video_loader": metrics["video_loader"],
        "cuda_memory": memory,
        **counter,
    }
    return result, measurement, artifact
