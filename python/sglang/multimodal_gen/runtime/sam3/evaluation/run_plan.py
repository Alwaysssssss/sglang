"""Run an explicitly supplied case list serially; no default plan or run-all flag."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__:
    from . import runner
    from .common import load_cases, read_json, sha256, utc_now, write_json
    from .summarize import summarize_runs
else:
    import runner
    from common import load_cases, read_json, sha256, utc_now, write_json
    from summarize import summarize_runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--phase", required=True, choices=["preflight", "measure"])
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    args, forwarded = parser.parse_known_args()
    forbidden = {
        "--case",
        "--task",
        "--sample",
        "--manifest",
        "--output-root",
        "--preflight-only",
    }
    if any(value.split("=")[0] in forbidden for value in forwarded):
        parser.error(
            "Case selection and output directories come from the explicit plan"
        )
    plan = read_json(args.plan)
    manifest = (args.plan.resolve().parent / plan["manifest"]).resolve(strict=True)
    available = load_cases(manifest)
    ids = plan["case_ids"]
    if not ids or len(ids) != len(set(ids)) or not set(ids) <= set(available):
        raise ValueError("Plan must list distinct known case IDs")
    identity = {
        "plan_sha256": sha256(args.plan),
        "manifest_sha256": sha256(manifest),
        "phase": args.phase,
        "case_ids": ids,
    }
    progress_path = args.output / "progress.json"
    if args.resume:
        progress = read_json(progress_path)
        if progress["identity"] != identity:
            raise ValueError(
                "Plan, prompts or phase changed; use a new output directory"
            )
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        progress = {
            "identity": identity,
            "status": "running",
            "started_at": utc_now(),
            "completed": {},
            "failed": {},
        }
    expected_status = "preflight_passed" if args.phase == "preflight" else "completed"
    for case_id, path in progress["completed"].items():
        saved = read_json(Path(path) / "manifest.json")
        if saved.get("status") != expected_status or saved.get("case_id") != case_id:
            raise ValueError("A saved completed case no longer matches this plan")
    progress["status"] = "running"
    write_json(progress_path, progress)
    try:
        for index, case_id in enumerate(ids, 1):
            if case_id in progress["completed"]:
                continue
            progress.update(
                current_case=case_id, current_index=index, updated_at=utc_now()
            )
            write_json(progress_path, progress)
            print(f"PLAN {args.phase} {index}/{len(ids)} {case_id}", flush=True)
            argv = [
                "--manifest",
                str(manifest),
                "--case",
                case_id,
                "--output-root",
                str(args.output / "runs"),
                *forwarded,
            ]
            if args.phase == "preflight":
                argv.append("--preflight-only")
            try:
                run = runner.main(argv=argv)
            except ValueError as error:
                if args.phase != "preflight":
                    raise
                # Keep mask-quality failures as explicit audit evidence.
                # Transport/service errors still stop, and measured runs never
                # continue past a failed case.
                progress.setdefault("failed", {})[case_id] = {
                    "error": str(error),
                    "at": utc_now(),
                }
                write_json(progress_path, progress)
                print(f"PREFLIGHT FAILED {case_id}: {error}", flush=True)
                continue
            progress.setdefault("failed", {}).pop(case_id, None)
            progress["completed"][case_id] = str(run.resolve())
            write_json(progress_path, progress)
        progress.update(
            status="preflight_failed" if progress.get("failed") else "completed",
            completed_at=utc_now(),
            current_case=None,
        )
        if args.phase == "measure":
            summarize_runs(progress["completed"].values(), args.output / "SUMMARY.md")
    except BaseException as error:
        progress.update(status="failed", error=str(error), failed_at=utc_now())
        raise
    finally:
        write_json(progress_path, progress)
    return 1 if progress.get("failed") else 0


if __name__ == "__main__":
    raise SystemExit(main())
