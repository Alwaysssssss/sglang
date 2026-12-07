"""Depth-one FFmpeg read and H2D lookahead for the continuous encoder."""

from concurrent.futures import CancelledError, ThreadPoolExecutor
from threading import Event

import torch

from .control import request_control
from .model import reflect_index
from .sr_cond import latent_frames


class GroupReader:
    def __init__(self, reader, device, check):
        self.reader = reader
        self.device = device
        self.check = check
        self.stop = Event()
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.stream = torch.cuda.Stream(device=device)
        self.pending = None
        self.slot = None
        self.ready = None

    def _check(self):
        if self.stop.is_set():
            raise CancelledError("Stopped input prefetch")
        self.check()

    def _read(self, group):
        lo, hi = latent_frames(group)
        indices = [reflect_index(i, self.reader.num_frames) for i in range(lo, hi)]
        with request_control(self._check), torch.cuda.device(self.device), torch.cuda.stream(self.stream):
            self._check()
            source = self.reader.get(indices)
            if self.ready is not None:
                self.ready.synchronize()
            if self.slot is None or len(self.slot) < len(source):
                self.slot = torch.empty_like(source, device="cpu", pin_memory=True)
            host = self.slot[:len(source)]
            host.copy_(source)
            frames = host.to(self.device, non_blocking=True)
            self.ready = self.stream.record_event()
            return frames, self.ready

    def take(self, group, last):
        if self.pending is None:
            self.pending = self.pool.submit(self._read, group)
        frames, ready = self.pending.result()
        self.pending = self.pool.submit(self._read, group + 1) if group < last else None
        consumer = torch.cuda.current_stream(self.device)
        consumer.wait_event(ready)
        frames.record_stream(consumer)
        return frames

    def close(self):
        self.stop.set()
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.pending = None
