"""Cancellation-aware pipe operations without changing FFmpeg media arguments."""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
import os
import select
import subprocess
import json
import time


@contextmanager
def reference_attention():
    # SGLang's CUDA platform disables cuDNN SDPA globally. The reference uses
    # PyTorch's default enabled backend set, including during CLIP/T5 loading.
    import torch

    previous = torch.backends.cuda.cudnn_sdp_enabled()
    torch.backends.cuda.enable_cudnn_sdp(True)
    try:
        yield
    finally:
        torch.backends.cuda.enable_cudnn_sdp(previous)


_check = ContextVar("wan21_request_check", default=lambda: None)


@contextmanager
def request_control(check):
    token = _check.set(check)
    try:
        yield
    finally:
        _check.reset(token)


def read_pipe(pipe, count):
    while True:
        _check.get()()
        if select.select([pipe], [], [], 0.2)[0]:
            return os.read(pipe.fileno(), count)


def write_pipe(pipe, data):
    """Write one contiguous frame to the encoder's nonblocking pipe."""
    view = memoryview(data).cast("B")
    fd = pipe.fileno()
    check = _check.get()
    next_check = 0.0
    while view:
        # A frame can span hundreds of partial writes. Poll the cancel file at
        # frame boundaries and during long writes, including a stalled encoder.
        now = time.monotonic()
        if now >= next_check:
            check()
            next_check = now + 0.2
        try:
            written = os.write(fd, view)
        except BlockingIOError:
            select.select([], [fd], [], max(0.0, next_check - time.monotonic()))
        else:
            view = view[written:]


def wait_process(proc):
    try:
        while True:
            _check.get()()
            try:
                return proc.wait(timeout=0.2)
            except subprocess.TimeoutExpired:
                pass
    except BaseException:
        proc.kill()
        proc.wait()
        raise


def run_process(cmd):
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    try:
        while True:
            _check.get()()
            try:
                stdout, stderr = proc.communicate(timeout=0.2)
                return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)
            except subprocess.TimeoutExpired:
                pass
    except BaseException:
        proc.kill()
        proc.communicate()
        raise


def probe(path):
    # Opaque downloads can be probed once to choose the container and again
    # during Prepare. Reuse successful metadata only while file identity matches.
    if os.getenv("SGLANG_WAN21_VSR_MEDIA_OPT") == "1":
        stat = os.stat(path)
        return json.loads(_cached_probe(str(path), stat.st_dev, stat.st_ino,
                                        stat.st_size, stat.st_ctime_ns, stat.st_mtime_ns))
    return json.loads(_probe(path))


@lru_cache(maxsize=8)
def _cached_probe(path, device, inode, size, ctime, mtime):
    return _probe(path)


def _probe(path):
    result = run_process(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_format",
            "-show_streams",
            "-of",
            "json",
            str(path),
        ]
    )
    if result.returncode:
        raise RuntimeError(f"ffprobe failed: {result.stderr}")
    return result.stdout
