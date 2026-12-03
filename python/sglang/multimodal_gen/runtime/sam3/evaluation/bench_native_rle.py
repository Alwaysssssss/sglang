"""Run an explicit RLE case/plan against the preserved native SAM3 checkout.

The native model and RuntimeOwner come only from sam3_origin. Pure RLE writers
and host-clock metrics are shared with the service benchmark by loading those
files under a private package name, without importing SGLang. Model startup is
outside request timing. Every video gets a fresh native session.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.machinery
import sys
import time
import types
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path
from uuid import uuid4

import common
from bench_plain import _normalized, create_owner, source_identity
from plain_runner import environment, source as source_record
from runner import summarize


def output_modules():
    """Share serialization, not the service's model or session implementation."""
    name = "_sam3_native_benchmark_io"
    package = types.ModuleType(name)
    package.__path__ = [str(Path(__file__).resolve().parents[1])]
    package.__package__ = name
    package.__spec__ = importlib.machinery.ModuleSpec(
        name, loader=None, is_package=True
    )
    sys.modules[name] = package
    return (
        importlib.import_module(name + ".outputs"),
        importlib.import_module(name + ".benchmark_metrics"),
    )


@contextmanager
def stage(metrics, name):
    started = time.perf_counter()
    try:
        yield
    finally:
        metrics.stage_seconds[name] = time.perf_counter() - started


def run_native(owner, case, source, directory, modules):
    """Native inference + identical RLE serialization; no overlay in timing.

    runtime_seconds stops after RLE export, before session/image-state cleanup,
    matching the service worker's benchmark_metrics.runtime_seconds. The separate
    direct_completion_seconds includes cleanup and has no HTTP component.
    """
    from PIL import Image

    output, clocks = modules
    config = owner.config
    # Native RuntimeConfig has no `device` field. Supply it only to the metrics
    # recorder; leave the native Owner and its configuration unchanged.
    recorder_owner = types.SimpleNamespace(
        _torch=owner._torch,
        video_predictor=owner.video_predictor,
        status=owner.status,
        config=types.SimpleNamespace(
            checkpoint=config.checkpoint,
            device="cuda",
            compile=config.compile,
            threads=config.threads,
            seed=config.seed,
            offload_video_to_cpu=config.offload_video_to_cpu,
        ),
    )
    video = case["media"] == "video"
    request = case["request"]
    directory.mkdir(parents=True, exist_ok=False)
    artifacts = directory / "artifacts"
    artifacts.mkdir()
    common.write_json(directory / "request.json", request)
    with owner.locked():
        started = time.perf_counter()
        metrics = clocks.RequestBenchmark(recorder_owner)
        run = types.SimpleNamespace(video=video)
        with ExitStack() as stack:
            with stage(metrics, "prepare"):
                if video:
                    ops = owner._benchmark_video_ops
                    info = ops.probe_video(str(source))
                else:
                    with Image.open(source) as opened:
                        image = opened.convert("RGB")
                    info = {"width": image.width, "height": image.height}
                prompt, objects = _normalized(request, info["width"], info["height"])
            if not video:
                tick = time.perf_counter()
                prediction = (
                    owner.image_concept(image, prompt, request.get("threshold", 0.5))
                    if request["mode"] == "concept"
                    else owner.image_instances(
                        image, objects, request.get("multimask", False)
                    )
                )
                total = time.perf_counter() - tick
                encode = prediction["timings"]["image_encode_seconds"]
                metrics.stage_seconds.update(encode=encode, segment=total - encode)
                with stage(metrics, "export"):
                    result = output.image_output(
                        image, prediction, ["rle"], artifacts, False
                    )
            else:
                with stage(metrics, "encode"):
                    run.sid = stack.enter_context(owner.video_session(str(source)))
                    info.update(ops.session_info(owner, run.sid))
                    scenes = request.get("scenes") or [[0, info["num_frames"]]]
                    if len(scenes) != 1 or scenes[0][0] != 0:
                        raise ValueError(
                            "Native v1 supports one scene beginning at frame zero"
                        )
                    target = scenes[0][1]
                    if not 0 < target <= info["num_frames"]:
                        raise ValueError("Requested video interval is out of bounds")
                with stage(metrics, "segment"):
                    if request["mode"] == "concept":
                        ops.seed_concept(
                            owner, run.sid, prompt, request.get("threshold", 0.5)
                        )
                    else:
                        ops.seed_instances(
                            owner,
                            run.sid,
                            str(source),
                            objects,
                            request.get("multimask", False),
                        )
                with stage(metrics, "propagate"):
                    options = ops.stream_request(
                        run.sid,
                        "video_" + request["mode"],
                        target,
                        request.get("threshold", 0.5),
                    )
                    with closing(
                        owner.video_predictor.handle_stream_request(options)
                    ) as stream, output.VideoOutput(
                        artifacts, ["rle"], str(source), info, False
                    ) as sink:
                        for item in stream:
                            frame = int(item["frame_index"])
                            if frame != sink.count:
                                raise RuntimeError(
                                    "Native output frame order differs from the requested interval"
                                )
                            prediction = ops.normalize_video_output(
                                item["outputs"], info["width"], info["height"]
                            )
                            metrics.write_frame(sink, frame, prediction)
                        if sink.count != target:
                            raise RuntimeError(
                                "Native video propagation returned an incomplete interval"
                            )
                with stage(metrics, "export"):
                    result = {
                        "artifacts": sink.files,
                        "frames": sink.count,
                        "size": [info["height"], info["width"]],
                    }
            # Same recorder and timer boundary as the service worker. No extra
            # per-frame CUDA synchronize or model changes are introduced here.
            measured = metrics.finish(run)
        direct = time.perf_counter() - started
    result["benchmark_metrics"] = measured
    common.write_json(directory / "response.json", result)
    if video:
        artifact = Path(result["artifacts"]["masks"])
    else:
        artifact = artifacts / "image_rle.json"
        common.write_json(artifact, {k: result[k] for k in ("size", "objects")})
    # Comparison outputs remain unchanged, including empty/partial detections.
    # Validate protocol structure and frame/instance identity, not mask quality.
    structure_case = {
        **case,
        "prompt_audit": None,
        "expect_nonempty_initial_masks": False,
    }
    validation = common.inspect_artifact(artifact, structure_case)
    record = {
        "direct_completion_seconds": direct,
        "frames": validation["frames"],
        "direct_frames_per_second": validation["frames"] / direct,
        "benchmark_metrics": measured,
        "validation": validation,
        "completed_at": common.utc_now(),
    }
    common.write_json(directory / "measurement.json", record)
    return record, artifact


def build_summary(case, manifest, measurements):
    # Reuse the established statistics schema, then name the direct wall clock
    # explicitly; it must never be presented as an HTTP completion time.
    rows = [
        {
            **row,
            "client_completion_observed_seconds": row["direct_completion_seconds"],
            "client_frames_per_second": row["direct_frames_per_second"],
        }
        for row in measurements
    ]
    summary = summarize({**case, "prompt_audit": None}, manifest, rows, [])
    summary["edition"] = "origin"
    summary["direct_completion_seconds"] = summary.pop(
        "client_completion_observed_seconds"
    )
    summary["direct_frames_per_second"] = summary.pop("client_frames_per_second")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", type=Path, default=Path(__file__).with_name("cases_v1.json")
    )
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--case")
    selection.add_argument("--plan", type=Path)
    parser.add_argument(
        "--origin-root", type=Path, default=Path("/data/cheze/sam3_origin")
    )
    parser.add_argument("--repo-root", type=Path, default=common.default_repo())
    parser.add_argument("--assets-root", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--path-map", action="append", default=[])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.plan:
        plan = common.read_json(args.plan)
        args.manifest = (args.plan.resolve().parent / plan["manifest"]).resolve(
            strict=True
        )
        ids = plan["case_ids"]
    else:
        ids = [args.case]
    cases = common.load_cases(args.manifest)
    if not ids or len(ids) != len(set(ids)) or not set(ids) <= cases.keys():
        parser.error("Select distinct existing case IDs")
    maps = common.parse_path_maps(args.path_map)
    assets = args.assets_root or args.repo_root / "resources/sam3/assets"
    checkpoint = (
        args.checkpoint or args.repo_root / "resources/sam3/checkpoints/sam3.pt"
    )
    if args.dry_run:
        print(common.read_json(args.manifest)["profile"], len(ids), "explicit cases")
        for cid in ids:
            case = cases[cid]
            media = assets / case["asset"]
            common.check_media(
                common.inspect_media(media, case["media"]), case["expected_input"]
            )
            print(
                cid,
                "10 repeats" if case["media"] == "image" else "3 repeats",
                case["request"],
            )
        if "torch" in sys.modules or "sglang" in sys.modules:
            raise RuntimeError("Dry run unexpectedly imported model frameworks")
        return 0

    def public_record(path):
        record = common.file_record(path)
        return {
            **record,
            "runtime_path": record["path"],
            "path": str(common.server_to_client(path, maps)),
        }

    checkpoint_record = public_record(checkpoint)
    origin_source = source_record(args.origin_root, "origin")
    identity = {
        "manifest_sha256": common.sha256(args.manifest),
        "case_ids": ids,
        "checkpoint_sha256": checkpoint_record["sha256"],
        "native_tree_sha256": origin_source["original_tree_sha256"],
        "driver_sha256": common.sha256(__file__),
    }
    progress_path = args.output / "progress.json"
    if args.resume:
        progress = common.read_json(progress_path)
        if progress["identity"] != identity:
            raise ValueError(
                "Inputs, native source or driver changed; use a new output directory"
            )
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        progress = {
            "identity": identity,
            "status": "initializing",
            "completed": {},
            "started_at": common.utc_now(),
        }
    common.write_json(progress_path, progress)
    owner = None
    try:
        owner = create_owner("origin", args.origin_root, checkpoint)
        loaded = source_identity(owner, "origin")
        if loaded["sglang_imported"]:
            raise RuntimeError("The native process unexpectedly imported SGLang")
        modules = output_modules()
        runtime_environment = environment()
        progress.update(
            status="running",
            source_identity=loaded,
            environment=runtime_environment,
            owner_status=owner.status(),
        )
        common.write_json(progress_path, progress)
        for index, cid in enumerate(ids, 1):
            if cid in progress["completed"]:
                continue
            case = cases[cid]
            source = (assets / case["asset"]).resolve(strict=True)
            metadata = common.inspect_media(source, case["media"])
            common.check_media(metadata, case["expected_input"])
            run = args.output / "runs" / (cid + "_" + uuid4().hex[:6])
            run.mkdir(parents=True, exist_ok=False)
            progress.update(
                current_case=cid, current_index=index, updated_at=common.utc_now()
            )
            common.write_json(progress_path, progress)
            repeats = 10 if case["media"] == "image" else 3
            manifest = {
                "schema_version": 1,
                "status": "running",
                "case_id": cid,
                "task": case["task"],
                "sample": case["sample"],
                "profile": case["profile"],
                "mode": "native_direct",
                "edition": "origin",
                "server_label": "origin_v1",
                "case_sha256": common.case_fingerprint(case),
                "created_at": common.utc_now(),
                "outputs": ["rle"],
                "repeat": repeats,
                "warmup_requests": 1,
                "input": {**public_record(source), "metadata": metadata},
                "checkpoint": checkpoint_record,
                "source": origin_source,
                "source_identity": loaded,
                "actual_environment": runtime_environment,
                "owner_status": owner.status(),
                "artifacts": {},
                "output_validation": "RLE structure, frames and initialized IDs; no manual mask review",
                "path_maps": [{"server": str(s), "client": str(c)} for s, c in maps],
            }
            common.write_json(run / "case.json", case)
            common.write_json(run / "manifest.json", manifest)
            print(f"PLAN origin {index}/{len(ids)} {cid}", flush=True)
            measurements = []
            try:
                for attempt in range(repeats + 1):
                    name = "warmup_001" if attempt == 0 else f"repeat_{attempt:03d}"
                    row, artifact = run_native(owner, case, source, run / name, modules)
                    if attempt:
                        measurements.append(row)
                        if attempt == 1:
                            manifest["artifacts"]["rle"] = artifact.relative_to(
                                run
                            ).as_posix()
                            manifest["artifact_sha256"] = common.sha256(artifact)
                    print(
                        f"{'Warmup' if attempt == 0 else 'Measured'} {attempt}: runtime {row['benchmark_metrics']['runtime_seconds']:.4f} s; direct {row['direct_completion_seconds']:.4f} s",
                        flush=True,
                    )
                summary = build_summary(case, manifest, measurements)
                manifest.update(status="completed", completed_at=common.utc_now())
                common.write_json(run / "summary.json", summary)
                common.write_json(run / "manifest.json", manifest)
            except BaseException as error:
                manifest.update(
                    status="failed", error=str(error), failed_at=common.utc_now()
                )
                common.write_json(run / "manifest.json", manifest)
                raise
            progress["completed"][cid] = str(common.server_to_client(run, maps))
            common.write_json(progress_path, progress)
        progress.update(
            status="completed", current_case=None, completed_at=common.utc_now()
        )
    except BaseException as error:
        progress.update(status="failed", error=str(error), failed_at=common.utc_now())
        raise
    finally:
        common.write_json(progress_path, progress)
        if owner is not None:
            owner.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
