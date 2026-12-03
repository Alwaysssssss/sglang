"""CPU client/post-processing inside Docker; models live only in the service."""

from __future__ import annotations

import argparse
import shutil
import tempfile
import traceback
from pathlib import Path

from common import sha256, utc_now
from suite_config import read, write


def measure(root):
    import runner

    profile, suite = read(root / "profile.json"), read(root / "suite.json")
    protocol = profile["protocol"]
    path = root / "progress.json"
    progress = (
        read(path)
        if path.exists()
        else {
            "schema_version": 1,
            "kind": "sam3_eval_progress",
            "completed": {},
            "failed": {},
        }
    )
    # A restart skips only completed, intact case artifacts. Failed/incomplete
    # attempts remain on disk; runner gives each new attempt a distinct folder.
    for cid, relative in progress["completed"].items():
        run = root / relative
        manifest = read(run / "manifest.json")
        if manifest["status"] != "completed" or manifest["case_id"] != cid:
            raise ValueError(f"Invalid completed case for resume: {cid}")
        if sha256(run / manifest["artifacts"]["rle"]) != manifest["artifact_sha256"]:
            raise ValueError(f"Saved artifact changed: {cid}")
    progress.update(status="running", updated_at=utc_now())
    write(path, progress)
    try:
        for index, cid in enumerate(suite["case_ids"], 1):
            if cid in progress["completed"]:
                continue
            case = suite["cases"][cid]
            repeats = protocol[
                "image_repeats" if case["media"] == "image" else "video_repeats"
            ]
            progress.update(current_case=cid, current_index=index, updated_at=utc_now())
            write(path, progress)
            print(f"CASE {index}/{len(suite['case_ids'])} {cid}", flush=True)
            argv = [
                "--manifest",
                str(root / "cases.json"),
                "--case",
                cid,
                "--repo-root",
                "/work",
                "--assets-root",
                "/inputs",
                "--checkpoint",
                "/checkpoints/sam3.pt",
                "--output-root",
                str(root / "runs"),
                "--label",
                suite["label"],
                "--url",
                f"http://127.0.0.1:{profile['docker']['port']}",
                "--repeat",
                str(repeats),
                "--warmup",
                str(protocol["warmup"]),
                "--timeout",
                str(protocol["timeout"]),
                "--poll-interval",
                str(protocol["poll_interval"]),
                "--validation",
                protocol["validation"],
                "--keep-artifacts",
                protocol["keep_artifacts"],
                "--execution-record",
                str(root / "execution.json"),
                "--require-metrics",
            ]
            try:
                run = runner.main(argv=argv)
            except Exception as error:
                progress["failed"][cid] = {
                    "error": str(error),
                    "traceback": traceback.format_exc(),
                    "at": utc_now(),
                }
                write(path, progress)
                print(f"FAILED {cid}: {error}", flush=True)
                if protocol["fail_fast"]:
                    raise
                continue
            progress["failed"].pop(cid, None)
            progress["completed"][cid] = str(run.relative_to(root))
            write(path, progress)
        progress.update(
            status="completed_with_failures" if progress["failed"] else "completed",
            current_case=None,
            finished_at=utc_now(),
        )
    except BaseException as error:
        progress.update(status="failed", error=str(error), finished_at=utc_now())
        raise
    finally:
        write(path, progress)
    return int(bool(progress["failed"]))


def render(root):
    from render_outputs import render_run
    from suite_report import load_runs

    report = root / "report"
    directory = report / "previews"
    directory.mkdir(parents=True, exist_ok=True)
    raw_directory = report / "rle"
    raw_directory.mkdir(exist_ok=True)
    index_file = report / "render_index.json"
    index = read(index_file) if index_file.exists() else {}
    entries, _ = load_runs(root)
    state_path = root / "render_progress.json"
    state = {"status": "running", "completed": []}
    write(state_path, state)
    try:
        for number, (cid, entry) in enumerate(entries.items(), 1):
            state["current_case"] = cid
            write(state_path, state)
            run, manifest = entry["run"], entry["manifest"]
            artifact = run / manifest["artifacts"]["rle"]
            digest = manifest["artifact_sha256"]
            previous = index.get(cid, {})
            if (
                previous.get("artifact_sha256") == digest
                and (report / previous.get("visualization", "__absent__")).is_file()
            ):
                state["completed"].append(cid)
                continue
            target = directory / cid
            if target.exists():
                target = directory / (cid + "_" + digest[:12])
            if target.exists():
                raise FileExistsError(f"Unindexed preview already exists: {target}")
            source = Path(manifest["input"]["path"])
            if not source.is_file():
                source = Path("/inputs") / entry["case"]["asset"]
                if sha256(source) != manifest["input"]["sha256"]:
                    raise ValueError(f"Source media differs for {cid}")
            print(f"RENDER {number}/{len(entries)} {cid}", flush=True)
            # Publish a complete render directory atomically. A failed encoder
            # never leaves an apparently finished MP4 for a later report run.
            with tempfile.TemporaryDirectory(
                prefix=".render_", dir=directory
            ) as temporary:
                child = Path(temporary) / "output"
                file = render_run(run, child, source)
                filename = file.name
                child.rename(target)
            raw = raw_directory / (cid + ".json")
            if raw.exists() and sha256(raw) != digest:
                raw = raw_directory / (cid + "_" + digest[:12] + ".json")
            if not raw.exists():
                shutil.copy2(artifact, raw)
            index[cid] = {
                "artifact_sha256": digest,
                "visualization": (target / filename).relative_to(report).as_posix(),
                "rle": raw.relative_to(report).as_posix(),
            }
            write(index_file, index)
            state["completed"].append(cid)
        state.update(status="completed", current_case=None, finished_at=utc_now())
    except BaseException as error:
        state.update(status="failed", error=str(error), finished_at=utc_now())
        raise
    finally:
        write(state_path, state)
    return 0


def check_masks(reference, candidate, output, aliases):
    from compare import compare_paths
    from suite_report import load_runs

    ref, _ = load_runs(reference, aliases)
    cand, _ = load_runs(candidate, aliases)
    output.mkdir(parents=True, exist_ok=True)
    reports = {}
    for cid in sorted(ref.keys() & cand.keys()):
        print(f"COMPARE MASKS {cid}", flush=True)
        reports[cid] = compare_paths(ref[cid]["run"], cand[cid]["run"])
        write(output / "mask_details" / (cid + ".json"), reports[cid])
    write(output / "mask_comparison.json", reports)
    return int(not reports or any(not row["passed"] for row in reports.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["measure", "render", "compare-masks"])
    parser.add_argument("--root", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--alias", action="append", default=[])
    args = parser.parse_args()
    if args.action == "compare-masks":
        aliases = [tuple(value.split("=", 1)) for value in args.alias]
        return check_masks(args.reference, args.candidate, args.output, aliases)
    if args.root is None:
        parser.error("--root is required for measure/render")
    return measure(args.root) if args.action == "measure" else render(args.root)


if __name__ == "__main__":
    raise SystemExit(main())
