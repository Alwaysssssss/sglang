# SPDX-License-Identifier: Apache-2.0
"""Persistent FaceSwap tasks with a single owner and optional pipeline stages."""

import fcntl
import json
import os
import sqlite3
import threading
import time
from contextlib import closing, contextmanager
from pathlib import Path
from urllib.parse import urlsplit

ACTIVE = ("dispatching", "running", "cancelling")
STATUSES = (*ACTIVE, "completed", "failed", "cancelled", "queued")
_TASK_COLUMNS = (
    "task_id, variant, backend_url, status, created_at, started_at, submitted_at,"
    " completed_at, backend_response, error"
)


class BusyTaskError(ValueError):
    pass


class DuplicateTaskError(ValueError):
    pass


def stored_request(request, job_id):
    """Save the validated effective request. Never persist credentials or signed queries."""
    data = request.model_dump(mode="json")
    data["task_id"] = job_id
    if config := data.get("minio_config"):
        config["access_key"] = config["secret_key"] = "***"
    for field in ("video_url", "head_image_url", "callback_url"):
        value = data.get(field)
        if value and urlsplit(value).scheme in ("https", "http", "s3"):
            data[field] = urlsplit(value)._replace(query="", fragment="").geturl()
    return data


def _encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


class QueueStore:
    """Short transactions protect admission. A process lock distinguishes a crash
    from another server that is still executing a task on the same database.
    """

    def __init__(self, path: Path, *, pipelined=False):
        self.path = path
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            os.fchmod(fd, 0o600)
        finally:
            os.close(fd)
        self._owner = None
        self.pipelined = pipelined
        self._owned = set()
        self._guard = threading.Lock()
        with closing(self._connect()) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS tasks (
                    task_id TEXT PRIMARY KEY,
                    variant TEXT NOT NULL,
                    backend_url TEXT NOT NULL,
                    request_json TEXT NOT NULL,
                    status TEXT NOT NULL CHECK(status IN (
                        'queued','dispatching','running','cancelling',
                        'completed','failed','cancelled'
                    )),
                    created_at REAL NOT NULL,
                    started_at REAL,
                    submitted_at REAL,
                    completed_at REAL,
                    backend_response TEXT,
                    error TEXT
                );
                CREATE INDEX IF NOT EXISTS tasks_fifo ON tasks(status, created_at);
                CREATE INDEX IF NOT EXISTS tasks_created ON tasks(created_at);
                CREATE UNIQUE INDEX IF NOT EXISTS tasks_one_active ON tasks ((1))
                    WHERE status IN ('dispatching','running','cancelling');
            """)
        with self._transaction() as db:
            owner = self._try_lock()
            if owner is not None:
                with owner:
                    self._recover(db)

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA synchronous=FULL")
        return db

    @contextmanager
    def _transaction(self, *, write=True):
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db

    def _try_lock(self):
        fd = os.open(
            str(self.path) + ".lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600
        )
        owner = os.fdopen(fd, "rb+")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            owner.close()
            return None
        except OSError:
            owner.close()
            raise
        return owner

    @staticmethod
    def _recover(db):
        # The model runs in this instance. An orphan cannot be resumed safely.
        for row in db.execute(
            "SELECT task_id, backend_response FROM tasks "
            "WHERE status IN ('dispatching','running','cancelling','queued')"
        ).fetchall():
            now = time.time()
            reason = "Service interrupted before task completion."
            job = json.loads(row["backend_response"] or "{}")
            job.update(
                id=row["task_id"],
                status="failed",
                completed_at=int(now),
                error={"message": reason},
                url=None,
                file_path=None,
            )
            if job.get("callback_status") == "pending":
                job["callback_status"] = "failed"
            db.execute(
                "UPDATE tasks SET status='failed',completed_at=?,error=?,backend_response=? WHERE task_id=?",
                (now, reason, _encode(job), row["task_id"]),
            )

    def admit(self, job, request, backend_url):
        # A service may finish an upload while admitting the next download.
        # Keep the process lock until the last outstanding task has finished.
        with self._guard:
            self._admit(job, request, backend_url)

    def _admit(self, job, request, backend_url):
        task_id = job["id"]
        now = time.time()
        owner = None
        try:
            with self._transaction() as db:
                if db.execute(
                    "SELECT 1 FROM tasks WHERE task_id=?", (task_id,)
                ).fetchone():
                    raise DuplicateTaskError("taskId already exists")
                if self._owner is None:
                    owner = self._try_lock()
                    if owner is None:
                        raise BusyTaskError("A task is running.")
                    self._recover(db)
                    # Upgrade existing single-slot histories only when the
                    # first pipelined owner has exclusive access. All legacy
                    # writers use the default input slot and stay serialized.
                    if (
                        self.pipelined
                        and not db.execute(
                            "SELECT 1 FROM pragma_table_info('tasks') WHERE name='stage'"
                        ).fetchone()
                    ):
                        db.execute(
                            "ALTER TABLE tasks ADD COLUMN stage TEXT NOT NULL DEFAULT 'input'"
                        )
                        db.execute("DROP INDEX tasks_one_active")
                        db.execute(
                            "CREATE UNIQUE INDEX tasks_one_active ON tasks (stage) "
                            "WHERE status IN ('dispatching','running','cancelling')"
                        )
                elif (
                    not self.pipelined
                    or db.execute(
                        "SELECT 1 FROM tasks WHERE stage='input' AND "
                        "status IN ('dispatching','running','cancelling')"
                    ).fetchone()
                ):
                    raise BusyTaskError("A task is running.")
                db.execute(
                    """INSERT INTO tasks
                    (task_id,variant,backend_url,request_json,status,created_at,started_at,backend_response)
                    VALUES (?,'faceswap',?,?,'dispatching',?,?,?)""",
                    (
                        task_id,
                        backend_url,
                        _encode(stored_request(request, task_id)),
                        now,
                        now,
                        _encode(job),
                    ),
                )
            if owner is not None:
                self._owner = owner
            self._owned.add(task_id)
        except BaseException:
            if owner is not None:
                owner.close()
            raise

    def running(self, task_id, job):
        with self._transaction() as db:
            stage = "stage='model', " if self.pipelined else ""
            result = db.execute(
                f"UPDATE tasks SET {stage}status='running', submitted_at=?, backend_response=? "
                "WHERE task_id=? AND status='dispatching'",
                (time.time(), _encode(job), task_id),
            )
            return result.rowcount == 1

    def delivering(self, task_id):
        with self._transaction() as db:
            return bool(
                db.execute(
                    "UPDATE tasks SET stage='delivery' WHERE task_id=? "
                    "AND stage='model' AND status='running'",
                    (task_id,),
                ).rowcount
            )

    def sync(self, task_id, job=None):
        """Refresh changed progress and pick up cancellation from another frontend."""
        with self._transaction(write=job is not None) as db:
            if job is not None:
                db.execute(
                    "UPDATE tasks SET backend_response=? WHERE task_id=? AND status IN ('dispatching','running')",
                    (_encode(job), task_id),
                )
            row = db.execute(
                "SELECT status FROM tasks WHERE task_id=?", (task_id,)
            ).fetchone()
            return row["status"] == "cancelling"

    def cancel(self, task_id):
        with self._transaction() as db:
            return bool(
                db.execute(
                    "UPDATE tasks SET status='cancelling' WHERE task_id=? "
                    "AND status IN ('dispatching','running','cancelling')",
                    (task_id,),
                ).rowcount
            )

    def finish(self, job, *, previous=None, deadline=None):
        """Commit the outcome and return the exact response for the frontend."""
        with self._guard:
            return self._finish(job, previous, deadline)

    def _finish(self, job, previous, deadline):
        try:
            with self._transaction() as db:
                # DELETE can win on another frontend after the last heartbeat.
                # BEGIN IMMEDIATE orders cancellation and completion, including
                # time spent waiting for the writer lock.
                row = db.execute(
                    "SELECT status, backend_response FROM tasks WHERE task_id=?",
                    (job["id"],),
                ).fetchone()
                cancelled = row["status"] == "cancelling"
                expired = deadline is not None and time.monotonic() >= deadline
                if job["status"] == "completed" and (cancelled or expired):
                    # Build from the pre-delivery response, so no URL, output
                    # key, local path or successful progress can leak through.
                    reason = "Request cancelled." if cancelled else "Request timed out."
                    job = {
                        **(previous or json.loads(row["backend_response"])),
                        "status": "failed",
                        "error": {"message": reason},
                        "completed_at": int(time.time()),
                    }
                if cancelled:
                    job = {**job, "cancel_requested": True}
                db.execute(
                    "UPDATE tasks SET status=?,completed_at=?,backend_response=?,error=? WHERE task_id=?",
                    (
                        job["status"],
                        time.time(),
                        _encode(job),
                        (job.get("error") or {}).get("message"),
                        job["id"],
                    ),
                )
            return job
        finally:
            self._owned.discard(job["id"])
            if not self._owned and self._owner is not None:
                self._owner.close()
                self._owner = None

    def callback(self, task_id, status):
        with self._transaction() as db:
            row = db.execute(
                "SELECT backend_response FROM tasks WHERE task_id=?", (task_id,)
            ).fetchone()
            job = json.loads(row["backend_response"])
            job["callback_status"] = status
            db.execute(
                "UPDATE tasks SET backend_response=? WHERE task_id=?",
                (_encode(job), task_id),
            )

    @staticmethod
    def _response(row):
        job = json.loads(row["backend_response"])
        if row["status"] == "cancelling":
            job["cancel_requested"] = True
        return job

    def get(self, task_id):
        with closing(self._connect()) as db:
            row = db.execute(
                "SELECT status, backend_response FROM tasks WHERE task_id=?", (task_id,)
            ).fetchone()
            return self._response(row) if row else None

    @staticmethod
    def _counts(db):
        counts = dict.fromkeys(STATUSES, 0)
        counts.update(db.execute("SELECT status, COUNT(*) FROM tasks GROUP BY status"))
        return counts

    def counts(self):
        with closing(self._connect()) as db:
            return self._counts(db)

    def snapshot(self, status=None, limit=100):
        # Match /admin/queue: oldest first, global counts, no request_json.
        sql = "SELECT " + _TASK_COLUMNS + " FROM tasks"
        params = []
        if status is not None:
            sql += " WHERE status=?"
            params.append(status)
        sql += " ORDER BY created_at, rowid LIMIT ?"
        params.append(max(1, min(limit, 1000)))
        with self._transaction(write=False) as db:
            tasks = [
                {**row, "backend_response": self._response(row)}
                for row in db.execute(sql, params)
            ]
            return {"counts": self._counts(db), "tasks": tasks}

    def list_page(self, after=None, limit=20, order="desc"):
        """OpenAI video list uses a cursor and newest-first order by default."""
        asc = order == "asc"
        direction = "ASC" if asc else "DESC"
        sql = "SELECT status, backend_response FROM tasks"
        params = []
        if after is not None:
            op = ">" if asc else "<"
            sql += f" WHERE (created_at, rowid) {op} (SELECT created_at, rowid FROM tasks WHERE task_id=?)"
            params.append(after)
        sql += f" ORDER BY created_at {direction}, rowid {direction} LIMIT ?"
        params.append(limit + 1)
        with closing(self._connect()) as db:
            rows = db.execute(sql, params).fetchall()
        jobs = [self._response(row) for row in rows[:limit]]
        return {
            "data": jobs,
            "first_id": jobs[0]["id"] if jobs else None,
            "last_id": jobs[-1]["id"] if jobs else None,
            "has_more": len(rows) > limit,
        }
