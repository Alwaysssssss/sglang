# SPDX-License-Identifier: Apache-2.0
"""One persistent, isolated Python interpreter per model rank."""

import os
import signal
import subprocess
import sys
import time
from multiprocessing import Pipe
from multiprocessing.connection import wait
from pathlib import Path

from . import DMD_MODELS


class EraseInputError(ValueError):
    """Rank zero rejected an input before starting any collectives."""


class EraseGroup:
    def __init__(self, cfg, weights):
        self.cfg = cfg
        self.weights = weights
        self.ranks = {}

    def start(self):
        if self.ranks and all(p.poll() is None for p in self.ranks.values()):
            return
        self.close()
        cfg = self.cfg
        # SGLang masks the scheduler to a single device. The launcher records
        # the pre-mask container ordinals for the NCCL group.
        devices = os.environ.get(
            "ERASE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES")
        )
        devices = (
            devices.split(",") if devices else list(map(str, range(cfg.world_size)))
        )
        if len(set(devices)) != cfg.world_size or len(devices) != cfg.world_size:
            raise ValueError("Expected one distinct visible device for each erase rank")
        python = cfg.model_python
        module_path = str(Path(__file__).resolve().parents[1])
        if cfg.model_version in DMD_MODELS:
            # Reuse the controller's PyTorch without importing its Transformers
            # version in the rank or downgrading the server's dependencies.
            python = sys.executable
            module_path += os.pathsep + "/sglang/dmd_deps"
        try:
            for rank, device in enumerate(devices):
                env = dict(
                    os.environ,
                    PYTHONPATH=module_path,
                    ERASE_CONFIG_DIR=cfg.config_dir,
                    CUDA_VISIBLE_DEVICES=device,
                    RANK=str(rank),
                    LOCAL_RANK="0",
                    WORLD_SIZE=str(cfg.world_size),
                    MASTER_ADDR="127.0.0.1",
                    MASTER_PORT=str(cfg.master_port),
                )
                if cfg.model_version in DMD_MODELS:
                    env.setdefault("PYTORCH_ALLOC_CONF", "backend:cudaMallocAsync")
                parent, child = Pipe()
                with child:
                    command = [
                        python,
                        "-u",
                        "-sP",
                        "-m",
                        "erase.worker",
                        str(child.fileno()),
                        cfg.model_version,
                        self.weights,
                        str(cfg.steps),
                        str(cfg.service_seed),
                    ]
                    self.ranks[parent] = subprocess.Popen(
                        command,
                        env=env,
                        pass_fds=(child.fileno(),),
                        start_new_session=True,
                    )
            self._receive(set(self.ranks), deadline=time.monotonic() + 900)
        except BaseException:
            self.close()
            raise

    def _receive(self, pending, *, deadline=None, check=None, report=None):
        result = None
        while pending:
            if check:
                check()
            if deadline and time.monotonic() >= deadline:
                raise TimeoutError("Erase model group timed out")
            for pipe in wait(pending, timeout=0.25):
                try:
                    kind, data = pipe.recv()
                except (EOFError, ConnectionError) as exc:
                    rank = list(self.ranks).index(pipe)
                    raise RuntimeError(f"Lost connection to erase rank {rank}") from exc
                if kind == "progress":
                    if report:
                        report(data)
                    continue
                if kind == "error":
                    raise RuntimeError(data)
                if kind == "input_error":
                    raise EraseInputError(data)
                pending.remove(pipe)
                if data is not None:
                    result = data
        return result

    def dispatch(self, operation, inputs, **kwargs):
        self.start()
        pipes = list(self.ranks)
        if operation == "prepare":
            pipes = pipes[:1]
        try:
            for pipe in pipes:
                pipe.send((operation, inputs))
            return self._receive(set(pipes), **kwargs)
        except EraseInputError:
            # A bad mask or failed caption doesn't invalidate the loaded model.
            raise
        except BaseException:
            # A peer can be blocked in an NCCL collective. Recreate the whole
            # group on the next request, including after cancellation.
            self.close()
            raise

    def close(self):
        ranks, self.ranks = self.ranks, {}
        for pipe, proc in ranks.items():
            pipe.close()
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        for proc in ranks.values():
            proc.wait()
