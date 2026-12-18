# SPDX-License-Identifier: Apache-2.0
"""Keep the original model interpreter in the SGLang worker's container.

The L40S image ships Torch 2.5 and FlashAttention 2.7. The scheduler uses
newer Torch APIs. A private socketpair transports JSON stage commands and
progress only. Weights, caches, tensors and the media codecs stay together.
"""

import json
import os
import socket
import subprocess
import sys
import traceback
from argparse import Namespace
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from .pipeline import Request

ENGINE_PYTHON = "SGLANG_FACESWAP_ENGINE_PYTHON"
ENGINE_DEVICES = "SGLANG_FACESWAP_ENGINE_CUDA_VISIBLE_DEVICES"
_PATHS = (
    "faceswap_root",
    "model_path",
    "qwen_path",
    "lora",
    "data_root",
    "output_root",
)


def model_env():
    env = os.environ.copy()
    # CUDA visibility must be set before the fresh interpreter imports torch.
    # The parent still sees one device, regardless of the DiT parallel degree.
    if devices := env.pop(ENGINE_DEVICES, None):
        env["CUDA_VISIBLE_DEVICES"] = devices
    for name in (
        ENGINE_PYTHON,
        "PYTHONHOME",
        "RANK",
        "LOCAL_RANK",
        "WORLD_SIZE",
        "MASTER_ADDR",
        "MASTER_PORT",
        "SGLANG_CLOUD_STORAGE_TYPE",
        "SGLANG_S3_ACCESS_KEY_ID",
        "SGLANG_S3_SECRET_ACCESS_KEY",
    ):
        env.pop(name, None)
    # Keep the interpreter's own site-packages. The release image provides
    # lightx2v, headswap and the ABI-matched FlashAttention extension.
    env["PYTHONPATH"] = os.pathsep.join(
        [str(Path(__file__).resolve().parents[2]), "/app", "/app/headswap"]
    )
    return env


@dataclass
class ImageJob:
    out: Path
    metrics: dict


def _send(stream, **message):
    stream.write(json.dumps(message).encode() + b"\n")
    stream.flush()


class ImageEngine:
    def __init__(self, args):
        self.data_root = args.data_root.resolve(strict=True)
        self.output_root = args.output_root.resolve()
        self.deployment = {name: str(getattr(args, name)) for name in _PATHS}
        self.deployment["reference"] = args.reference
        self.reference = args.reference
        self.execution = getattr(args, "execution", {})
        self.deployment.update(
            preload=getattr(args, "preload", False),
            adaln=getattr(args, "adaln", True),
            precompute_head=getattr(args, "precompute_head", None),
            execution=self.execution,
        )
        self.process = None
        self._start()

    def _start(self):
        parent, child = socket.socketpair()
        with parent, child:
            fd = child.fileno()
            self.process = subprocess.Popen(
                [
                    os.environ[ENGINE_PYTHON],
                    "-Bu",
                    "-m",
                    "runtime.faceswap.image_worker",
                    str(fd),
                ],
                pass_fds=(fd,),
                env=model_env(),
            )
            self.stream = parent.makefile("rwb")
        self._call("init", deployment=self.deployment)

    def _call(self, stage, report=None, **payload):
        try:
            _send(self.stream, stage=stage, **payload)
            for line in self.stream:
                message = json.loads(line)
                if "error" in message:
                    raise RuntimeError(message["error"])
                if "progress" in message:
                    report(message["progress"])
                else:
                    return message["result"]
            raise RuntimeError(f"FaceSwap image worker exited during {stage}")
        except BaseException:
            # Cancellation during denoising must never leave a response or a
            # partially filled offload buffer for the next request.
            self.close()
            raise

    def request(self, payload):
        return Request.parse(
            payload,
            self.data_root,
            self.output_root,
            execution=self.execution,
            reference=self.reference,
        )

    def prepare(self, request, job_id):
        if self.process is None or self.process.poll() is not None:
            self.close()
            self._start()
        self._call(
            "prepare",
            job_id=job_id,
            inputs=request.inputs(self.data_root, self.output_root),
        )
        return ImageJob(self.output_root / job_id, {})

    def infer(self, job, report):
        self._call("infer", job_id=job.out.name, report=report)

    def post(self, job):
        job.metrics.update(self._call("post", job_id=job.out.name))
        return job.metrics

    def close(self):
        process, self.process = self.process, None
        if process is None:
            return
        self.stream.close()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def _serve(stream):
    from .cli import build_pipeline

    engine = job = None
    try:
        for line in stream:
            msg = json.loads(line)
            stage = msg["stage"]
            result = None
            if stage == "init":
                config = msg["deployment"]
                for name in _PATHS:
                    config[name] = Path(config[name])
                engine = build_pipeline(Namespace(**config))
                import torch

                from .runner import FaceSwapRunner

                print(
                    "FaceSwap model worker",
                    sys.executable,
                    torch.__version__,
                    FaceSwapRunner.__name__,
                )
            elif stage == "prepare":
                job = engine.prepare(engine.request(msg["inputs"]), msg["job_id"])
            elif job is None or job.out.name != msg["job_id"]:
                raise ValueError("FaceSwap worker job mismatch")
            elif stage == "infer":
                engine.infer(job, lambda p: _send(stream, progress=p))
            elif stage == "post":
                result = engine.post(job)
                job = None
            else:
                raise ValueError("Unknown FaceSwap stage")
            _send(stream, result=result)
    except (BrokenPipeError, ConnectionResetError):
        # The controller closes the socket to cancel an in-flight model call.
        return
    except (Exception, SystemExit) as exc:  # noqa: BLE001 - relay worker errors over the socket
        traceback.print_exc()
        _send(stream, error=f"{type(exc).__name__}: {exc}")
    finally:
        if engine is not None:
            engine.close()


if __name__ == "__main__":
    # The final flush can observe the same cancellation as the writer.
    with (
        socket.socket(fileno=int(sys.argv[1])) as sock,
        suppress(BrokenPipeError, ConnectionResetError),
        sock.makefile("rwb") as io,
    ):
        _serve(io)
