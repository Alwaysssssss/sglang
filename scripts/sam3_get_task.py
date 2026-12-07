#!/usr/bin/env python3
"""Inspect SAM3 execution records, using only Python's standard library."""

import argparse
import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--db",
        type=Path,
        default=os.getenv("SGLANG_SAM3_DB_PATH")
        or Path(os.getenv("SGLANG_SAM3_OUTPUT_DIR", "outputs/sam3"))
        / ".state/tasks.sqlite3",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run-id")
    group.add_argument("--task-id")
    group.add_argument(
        "--all", action="store_true", help="List every accepted run in submission order"
    )
    parser.add_argument(
        "--requests-only",
        action="store_true",
        help="Print only the stored request parameters as JSONL",
    )
    parser.add_argument(
        "--history", action="store_true", help="Show every run for the task ID"
    )
    args = parser.parse_args()
    if args.history and args.task_id is None:
        parser.error("--history requires --task-id")
    columns = "request_json" if args.requests_only else "*"
    query = f"SELECT {columns} FROM tasks"
    params = ()
    if args.all:
        query += " ORDER BY seq"
    elif args.run_id is not None:
        query += " WHERE run_id=?"
        params = (args.run_id,)
    else:
        query += " WHERE task_id=? ORDER BY seq DESC"
        params = (args.task_id,)
        if not args.history:
            query += " LIMIT 1"
    try:
        with closing(
            sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True)
        ) as db:
            db.row_factory = sqlite3.Row
            found = False
            for row in db.execute(query, params):
                found = True
                if args.requests_only:
                    print(row["request_json"])
                    continue
                record = dict(row)
                for field in ("request_json", "result_json"):
                    if record[field] is not None:
                        record[field] = json.loads(record[field])
                print(json.dumps(record, ensure_ascii=False))
            if not found and not args.all:
                parser.exit(1, "Unknown SAM3 task or run ID\n")
    except (sqlite3.Error, ValueError) as error:
        parser.exit(1, f"Cannot read SAM3 task database: {error}\n")


if __name__ == "__main__":
    main()
