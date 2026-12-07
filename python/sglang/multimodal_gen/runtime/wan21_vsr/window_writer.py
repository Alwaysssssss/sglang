"""Hand off one window of CPU RGB frames while the next input is prepared."""

from concurrent.futures import CancelledError, ThreadPoolExecutor
from threading import Event
from time import monotonic

from .control import request_control


class WindowWriter:
    def __init__(self, writer, check, *, threaded=True):
        self.writer = writer
        self.check = check
        self._stop = Event()
        self._pool = ThreadPoolExecutor(max_workers=1) if threaded else None
        self._pending = None
        self.first_write_at = None
        self.completed_at = None

    def _check(self):
        if self._stop.is_set():
            raise CancelledError("Wan21 VSR window writer stopped")
        self.check()

    def _write(self, frames):
        # ContextVars are thread-local. The FFmpeg pipe must also see the
        # request deadline and the shutdown signal while waiting to write.
        with request_control(self._check):
            for frame in frames:
                self._check()
                self.writer.write(frame)
                if self.first_write_at is None:
                    self.first_write_at = monotonic()
            self.completed_at = monotonic()

    def submit(self, frames):
        self.wait()
        if self._pool is None:
            self._write(frames)
        else:
            self._pending = self._pool.submit(self._write, frames)

    def submit_cuda(self, frames):
        """Alternate two pinned RGB slots. A slot is reusable after its writer returns."""
        import torch

        if self._pool is None:
            self._write(frames.cpu().numpy())
            return
        if not hasattr(self, "_slots"):
            self._slots = [torch.empty((4, *frames.shape[1:]), dtype=frames.dtype,
                                       pin_memory=True) for _ in range(2)]
            self._consumers = [None, None]
            self._copy_stream = torch.cuda.Stream(device=frames.device)
        self._copy_stream.wait_stream(torch.cuda.current_stream(frames.device))
        frames.record_stream(self._copy_stream)

        def write_ready(slot, event):
            event.synchronize()
            self._write(slot.numpy())

        for i, chunk in enumerate(frames.split(4)):
            index = i % len(self._slots)
            if self._consumers[index] is not None:
                self._consumers[index].result()
            target = self._slots[index][:len(chunk)]
            with torch.cuda.stream(self._copy_stream):
                target.copy_(chunk, non_blocking=True)
                ready = self._copy_stream.record_event()
            self._consumers[index] = self._pool.submit(write_ready, target, ready)

    def wait(self):
        for consumer in getattr(self, "_consumers", ()):
            if consumer is not None:
                consumer.result()
        if self._pending is not None:
            self._pending.result()
            self._pending = None

    def shutdown(self):
        self._stop.set()
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
