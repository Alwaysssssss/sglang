"""Local execution history for one SAM3 HTTP instance."""

import fcntl
import hashlib
import json
import os
import shutil
import sqlite3
import time
from contextlib import closing, contextmanager
from pathlib import Path
from urllib.parse import urlsplit

SCHEMA = """
CREATE TABLE tasks (
    seq INTEGER PRIMARY KEY,
    run_id TEXT NOT NULL UNIQUE,
    task_id TEXT,
    media TEXT NOT NULL CHECK (media IN ('image','video')),
    protocol TEXT NOT NULL CHECK (protocol IN ('legacy','sam3')),
    mode TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('running','cancelling','succeeded','failed','cancelled')),
    progress INTEGER NOT NULL DEFAULT 0 CHECK (progress BETWEEN 0 AND 100),
    reason TEXT,
    request_json TEXT NOT NULL,
    result_json TEXT,
    work_dir TEXT NOT NULL,
    slot_held INTEGER NOT NULL CHECK (slot_held IN (0,1) AND (media='video' OR slot_held=0)),
    created_at REAL NOT NULL,
    started_at REAL NOT NULL,
    finished_at REAL,
    updated_at REAL NOT NULL,
    callback_status TEXT NOT NULL,
    callback_attempted_at REAL,
    callback_error TEXT
);
CREATE INDEX tasks_history ON tasks(task_id, seq DESC);
CREATE UNIQUE INDEX one_video ON tasks(slot_held) WHERE slot_held=1 AND media='video';
PRAGMA user_version=1;
"""

STATE_FIELDS = "run_id, task_id, work_dir, status, progress, reason, result_json"


class VideoBusy(Exception):
    pass


class DuplicateTask(Exception):
    pass


def request_snapshot(value, key=""):
    if key in ("imageBase64", "counts"):
        encoded = (value if isinstance(value, str) else json.dumps(value)).encode()
        return {
            "encoded_bytes": len(encoded),
            "sha256": hashlib.sha256(encoded).hexdigest(),
        }
    if key == "minioConfig":
        return {"supplied": True}
    if isinstance(value, dict):
        # Legacy input items accept arbitrary extra keys. Keep the RLE contract.
        if key == "input":
            value = {k: value[k] for k in ("frame", "size", "counts") if k in value}
        return {k: request_snapshot(v, k) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [request_snapshot(v, key) for v in value]
    if isinstance(value, str) and key.endswith(("Url", "Path", "_path")):
        # Drop query strings, fragments and userinfo, including malformed URLs.
        path = value.partition("?")[0].partition("#")[0]
        if "://" in path:
            try:
                url = urlsplit(path)
                return url._replace(netloc=url.netloc.rsplit("@", 1)[-1]).geturl()
            except ValueError:
                return "[invalid URL]"
        return path
    return value


def public_state(row):
    state = {
        "taskId": row["task_id"],
        "status": row["status"],
        "progress": row["progress"],
    }
    if row["reason"]:
        state["reason"] = row["reason"]
    if row["result_json"]:
        state.update(json.loads(row["result_json"]))
    return state


class Sam3TaskStore:
    def __init__(self, path):
        self.path = Path(path).resolve()

    @contextmanager
    def connection(self, *, write=False):
        with closing(
            sqlite3.connect(self.path, timeout=10, isolation_level=None)
        ) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA synchronous=FULL")
            if write:
                db.execute("BEGIN IMMEDIATE")
            with db:
                yield db

    @contextmanager
    def owner(self, work_root):
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        lock_path = str(self.path) + ".lock"
        with os.fdopen(
            os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600), "r+b"
        ) as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError(
                    f"SAM3 database already in use: {self.path}"
                ) from error
            os.close(os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600))
            with self.connection() as db:
                version = db.execute("PRAGMA user_version").fetchone()[0]
                if version not in (0, 1):
                    raise RuntimeError(f"Unsupported SAM3 database version {version}")
                if (
                    version == 0
                    and db.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
                ):
                    raise RuntimeError("Expected an empty SAM3 database")
                if db.execute("PRAGMA journal_mode=WAL").fetchone()[0] != "wal":
                    raise RuntimeError("SAM3 database requires WAL support")
                if version == 0:
                    db.executescript("BEGIN IMMEDIATE;\n" + SCHEMA + "COMMIT;")
                # Keep the WAL open across short-lived request connections.
                self._recover(Path(work_root).resolve())
                yield self

    def _recover(self, work_root):
        with self.connection() as db:
            interrupted = db.execute(
                "SELECT run_id, work_dir FROM tasks WHERE status IN ('running','cancelling')"
            ).fetchall()
        for row in interrupted:
            out = Path(row["work_dir"])
            if out.parent != work_root or out.name != row["run_id"] or out.is_symlink():
                raise RuntimeError(f"Unexpected SAM3 recovery directory: {out}")
            if not out.exists():
                continue
            # A scheduler surviving an HTTP-only crash must finish using these
            # files before we recover the slot. Queued workers need the same file.
            (out / "cancel").touch()
            try:
                lock = (out / "worker.lock").open("r+b")
            except FileNotFoundError:
                pass
            else:
                with lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    lock.write(b"cancelled")
                    lock.flush()
            shutil.rmtree(out)
        now = time.time()
        with self.connection(write=True) as db:
            db.execute(
                """UPDATE tasks SET status=CASE status WHEN 'cancelling' THEN 'cancelled' ELSE 'failed' END,
                   reason=CASE status WHEN 'cancelling' THEN 'Task cancelled' ELSE 'Service restarted during execution' END,
                   finished_at=?, updated_at=?, progress=100 WHERE status IN ('running','cancelling')""",
                (now, now),
            )
            db.execute(
                """UPDATE tasks SET slot_held=0, updated_at=?,
                   callback_status=CASE callback_status WHEN 'sending' THEN 'unknown'
                   WHEN 'pending' THEN 'not_sent' ELSE callback_status END WHERE slot_held=1""",
                (now,),
            )

    def admit(self, out, media, body, legacy, callback=False):
        request = json.dumps(request_snapshot(body), ensure_ascii=False)
        video = media == "video"
        task_id = body.get("taskId")
        with self.connection(write=True) as db:
            if video:
                if db.execute(
                    "SELECT 1 FROM tasks WHERE media='video' AND slot_held=1"
                ).fetchone():
                    raise VideoBusy
                if (
                    not legacy
                    and db.execute(
                        "SELECT 1 FROM tasks WHERE task_id=? LIMIT 1", (task_id,)
                    ).fetchone()
                ):
                    raise DuplicateTask
            now = time.time()
            db.execute(
                """INSERT INTO tasks (run_id,task_id,media,protocol,mode,status,request_json,
                   work_dir,slot_held,created_at,started_at,updated_at,callback_status)
                   VALUES (?,?,?,?,?,'running',?,?,?,?,?,?,?)""",
                (
                    out.name,
                    task_id,
                    media,
                    "legacy" if legacy else "sam3",
                    body.get("mode", "instance"),
                    request,
                    str(out),
                    int(video),
                    now,
                    now,
                    now,
                    "pending" if callback else "not_configured",
                ),
            )

    def latest(self, task_id, *, cancel=False):
        with self.connection(write=cancel) as db:
            row = db.execute(
                f"SELECT {STATE_FIELDS} FROM tasks WHERE task_id=? AND media='video' ORDER BY seq DESC LIMIT 1",
                (task_id,),
            ).fetchone()
            if row is None:
                raise KeyError(task_id)
            if cancel and row["status"] == "running":
                db.execute(
                    "UPDATE tasks SET status='cancelling', updated_at=? WHERE run_id=?",
                    (time.time(), row["run_id"]),
                )
                return {**row, "status": "cancelling"}
            return row

    def progress(self, run_id, progress):
        with self.connection() as db:
            db.execute(
                """UPDATE tasks SET progress=?, updated_at=? WHERE run_id=? AND status='running'
                   AND progress < ? AND ? BETWEEN 1 AND 99""",
                (progress, time.time(), run_id, progress, progress),
            )
            return db.execute(
                f"SELECT {STATE_FIELDS} FROM tasks WHERE run_id=?", (run_id,)
            ).fetchone()

    def finish(self, run_id, result=None, reason=None):
        now = time.time()
        with self.connection(write=True) as db:
            db.execute(
                """UPDATE tasks SET
                   status=CASE WHEN status='cancelling' THEN 'cancelled' ELSE ? END,
                   reason=CASE WHEN status='cancelling' THEN 'Task cancelled' ELSE ? END,
                   result_json=CASE WHEN status='cancelling' THEN NULL ELSE ? END,
                   progress=100, finished_at=?, updated_at=?,
                   slot_held=CASE WHEN callback_status='not_configured' THEN 0 ELSE slot_held END
                   WHERE run_id=? AND status IN ('running','cancelling')""",
                (
                    "failed" if reason is not None else "succeeded",
                    reason,
                    json.dumps(result) if result is not None else None,
                    now,
                    now,
                    run_id,
                ),
            )
            return db.execute(
                f"SELECT {STATE_FIELDS} FROM tasks WHERE run_id=?", (run_id,)
            ).fetchone()

    def sending(self, run_id):
        now = time.time()
        with self.connection() as db:
            db.execute(
                "UPDATE tasks SET callback_status='sending', callback_attempted_at=?, updated_at=? WHERE run_id=?",
                (now, now, run_id),
            )

    def delivered(self, run_id, error):
        with self.connection() as db:
            db.execute(
                "UPDATE tasks SET callback_status=?, callback_error=?, slot_held=0, updated_at=? WHERE run_id=?",
                ("failed" if error else "sent", error, time.time(), run_id),
            )
