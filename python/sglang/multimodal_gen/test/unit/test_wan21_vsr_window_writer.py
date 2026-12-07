import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from types import SimpleNamespace

import pytest

from sglang.multimodal_gen.runtime.wan21_vsr.control import write_pipe
from sglang.multimodal_gen.runtime.wan21_vsr.window_writer import WindowWriter


def test_one_window_in_flight_preserves_frame_order_and_timestamps():
    entered = threading.Event()
    release = threading.Event()
    second_submit = threading.Event()
    written = []

    def write(frame):
        if frame == 1:
            entered.set()
            assert release.wait(5)
        written.append(frame)

    output = WindowWriter(SimpleNamespace(write=write), lambda: None)

    def submit_next():
        second_submit.set()
        output.submit([3, 4])

    try:
        output.submit([1, 2])
        assert entered.wait(5)
        assert output.first_write_at is None
        with ThreadPoolExecutor(max_workers=1) as caller:
            following = caller.submit(submit_next)
            try:
                assert second_submit.wait(5)
                with pytest.raises(FutureTimeout):
                    following.result(timeout=0.1)
                released_at = time.monotonic()
            finally:
                release.set()
            following.result(timeout=5)
        output.wait()
        assert written == [1, 2, 3, 4]
        assert released_at <= output.first_write_at <= output.completed_at <= time.monotonic()
    finally:
        release.set()
        output.shutdown()


def test_encoder_failure_reaches_caller_before_next_window():
    attempted = []

    def write(frame):
        attempted.append(frame)
        if frame == 2:
            raise BrokenPipeError("encoder stopped")

    output = WindowWriter(SimpleNamespace(write=write), lambda: None)
    try:
        output.submit([1, 2, 3])
        with pytest.raises(BrokenPipeError, match="encoder stopped"):
            output.submit([4])
        assert attempted == [1, 2]
    finally:
        output.shutdown()


@pytest.mark.parametrize("cancel_request", [False, True], ids=["abort", "request-cancel"])
def test_blocked_window_writer_releases_its_worker(cancel_request):
    entered = threading.Event()
    cancelled = threading.Event()
    rfd, wfd = os.pipe()
    read_end = os.fdopen(rfd, "rb")
    with os.fdopen(wfd, "wb", buffering=0) as pipe:
        os.set_blocking(wfd, False)
        data = bytes(65536)
        with pytest.raises(BlockingIOError):
            while True:
                os.write(wfd, data)

        def check():
            if cancelled.is_set():
                raise TimeoutError("request cancelled")

        def write(frame):
            entered.set()
            write_pipe(pipe, frame)

        output = WindowWriter(SimpleNamespace(write=write), check)
        with ThreadPoolExecutor(max_workers=1) as caller:
            try:
                output.submit([data])
                assert entered.wait(5)
                if cancel_request:
                    cancelled.set()
                    future = caller.submit(output.wait)
                    with pytest.raises(TimeoutError, match="request cancelled"):
                        future.result(timeout=3)
                else:
                    caller.submit(output.shutdown).result(timeout=3)
            finally:
                # A broken pipe also unblocks the worker if the assertion failed.
                read_end.close()
                output.shutdown()


def test_synchronous_writer_keeps_trace_events_on_the_request_thread():
    request_thread = threading.get_ident()
    events = []

    def write(frame):
        assert threading.get_ident() == request_thread
        events.append(("rgb", frame))

    output = WindowWriter(SimpleNamespace(write=write), lambda: None, threaded=False)
    try:
        output.submit([1, 2])
        events.append(("next_window", None))
        output.submit([3])
        output.wait()
        assert events == [("rgb", 1), ("rgb", 2), ("next_window", None), ("rgb", 3)]
    finally:
        output.shutdown()


def test_cuda_slots_preserve_rgb_order_under_backpressure():
    import torch

    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    entered, release = threading.Event(), threading.Event()
    seen = []

    def write(frame):
        if not seen:
            entered.set()
            assert release.wait(5)
        seen.append(int(frame[0, 0, 0]))

    output = WindowWriter(SimpleNamespace(write=write), lambda: None)
    frames = torch.arange(19, dtype=torch.uint8, device="cuda")[:, None, None, None].expand(-1, 2, 2, 3)
    try:
        with ThreadPoolExecutor(max_workers=1) as producer:
            first = producer.submit(output.submit_cuda, frames[:14])
            try:
                assert entered.wait(5)
                with pytest.raises(FutureTimeout):
                    first.result(timeout=0.1)
            finally:
                release.set()
            first.result(timeout=5)
        output.submit_cuda(frames[14:])
        output.wait()
        assert seen == list(range(19))
    finally:
        release.set()
        output.shutdown()
