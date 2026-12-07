"""Bounded, opt-in alignment taps, also usable with the unchanged source module.

Raw RGB is streamed to disk. Tensor fingerprints never retain GPU tensors.
Set VSR21_TRACE_DIR before constructing the model; leave unset for performance.
"""

import functools
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch


class Trace:
    def __init__(self, directory):
        self.root = self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.counts = {}
        self.dump_names = set(os.environ.get("VSR21_TRACE_TENSORS", "").split(","))
        self.dump_remaining = int(os.environ.get("VSR21_TRACE_MAX_BYTES", str(1024**3)))

    def begin_request(self, name, prompt):
        import re

        if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", name):
            name = hashlib.sha256(name.encode()).hexdigest()[:24]
        self.directory = self.root / name
        self.directory.mkdir(parents=True, exist_ok=False)
        self.counts = {}
        self.emit("encode_prompt", prompt)

    def emit(self, name, value):
        index = self.counts.get(name, 0)
        self.counts[name] = index + 1
        if name == "vae_decode" and index == 0:
            backend = dict(
                torch=torch.__version__,
                cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(),
                cudnn_benchmark=torch.backends.cudnn.benchmark,
                cudnn_deterministic=torch.backends.cudnn.deterministic,
                cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
                matmul_precision=torch.get_float32_matmul_precision(),
                matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                sdpa={
                    key: getattr(torch.backends.cuda, key + "_sdp_enabled")()
                    for key in ("flash", "math", "mem_efficient", "cudnn")
                },
                default_dtype=str(torch.get_default_dtype()),
                inference_mode=torch.is_inference_mode_enabled(),
                grad_enabled=torch.is_grad_enabled(),
                autocast=torch.is_autocast_enabled("cuda"),
                numpy_madvise_hugepage=os.environ.get("NUMPY_MADVISE_HUGEPAGE"),
            )
            (self.directory / "backend.json").write_text(
                json.dumps(backend, indent=2) + "\n"
            )
        if torch.is_tensor(value):
            tensor = value.detach().contiguous().cpu()
            raw = tensor.view(torch.uint8).numpy().tobytes()
            data = dict(
                shape=list(tensor.shape),
                dtype=str(tensor.dtype),
                sha256=hashlib.sha256(raw).hexdigest(),
                finite=bool(torch.isfinite(tensor).all()),
            )
            if (name in self.dump_names or "all" in self.dump_names) and len(
                raw
            ) <= self.dump_remaining:
                torch.save(tensor, self.directory / f"{name}.{index:04d}.pt")
                self.dump_remaining -= len(raw)
            if name == "vae_decode" and "vae_decode_first" in self.dump_names:
                sample = tensor[:, :, :5]
                size = sample.numel() * sample.element_size()
                if size <= self.dump_remaining:
                    # Clone so serialization does not include the entire window's storage.
                    torch.save(
                        sample.clone(),
                        self.directory / f"{name}.{index:04d}.first5.pt",
                    )
                    self.dump_remaining -= size
        elif isinstance(value, np.ndarray):
            data = dict(
                shape=list(value.shape),
                dtype=str(value.dtype),
                sha256=hashlib.sha256(value.tobytes()).hexdigest(),
            )
            if name == "rgb":
                with (self.directory / "rgb.bin").open("ab") as f:
                    f.write(value.tobytes())
        else:
            data = value
        with (self.directory / "trace.jsonl").open("a") as f:
            f.write(json.dumps(dict(name=name, index=index, data=data)) + "\n")


def install(module, directory=None):
    directory = directory or os.environ.get("VSR21_TRACE_DIR")
    if not directory:
        capture = os.environ.get("VSR21_BENCHMARK_CAPTURE_DIR")
        if capture:
            class CaptureWriter(module.VideoWriterFfmpeg):
                def __init__(self, *args, **kwargs):
                    self.capture_dir = (Path(capture) / "active").resolve(strict=True)
                    self.rgb_file = self.capture_dir / "rgb.bin"
                    self.rgb_file.touch(exist_ok=False)
                    super().__init__(*args, **kwargs)

                def write(self, frame):
                    if frame.dtype != np.uint8 or frame.shape != (self.height, self.width, 3):
                        raise ValueError("Candidate timing capture requires HWC RGB24")
                    super().write(frame)
                    with self.rgb_file.open("ab") as stream:
                        stream.write(memoryview(np.ascontiguousarray(frame)))

                def close(self):
                    if self._proc is None:
                        return
                    super().close()
                    (self.capture_dir / "closed.json").write_text(json.dumps({
                        "frames": self.frames_written, "shape": [self.height, self.width, 3]
                    }))

            module.VideoWriterFfmpeg = CaptureWriter
            return None
        quality = os.environ.get("VSR21_BENCHMARK_RGB_QUALITY")
        if quality:
            report = Path(quality)
            data = json.loads(report.read_text())
            expected = [row["candidate_sha256"] for row in data["trace"]["rgb_frames"]]

            class CheckedWriter(module.VideoWriterFfmpeg):
                def write(self, frame):
                    index = self.frames_written
                    actual = hashlib.sha256(np.ascontiguousarray(frame)).hexdigest()
                    if index >= len(expected) or expected[index] != actual:
                        raise ValueError(f"Pre-encode RGB differs from approved light result at frame {index}")
                    super().write(frame)

                def close(self):
                    if self._proc is None:
                        return
                    super().close()
                    if self.frames_written != len(expected):
                        raise ValueError(f"Pre-encode RGB frame count differs: {self.frames_written}")
                    with (report.parent / "light-rgb-checks.jsonl").open("a") as stream:
                        stream.write(json.dumps({"frames": self.frames_written}) + "\n")

            module.VideoWriterFfmpeg = CheckedWriter
        return None
    trace = Trace(directory)
    for name in (
        "encode_prompt",
        "encode_clip_frame",
        "build_cond_mask",
        "build_condition_latents",
        "build_model_input",
        "bridge_start",
        "bridge_step",
        "per_frame_timestep",
        "fit_pixels",
        "color_fix",
    ):
        original = getattr(module, name)

        def wrap(fn, label):
            @functools.wraps(fn)
            def call(*args, **kwargs):
                result = fn(*args, **kwargs)
                trace.emit(label, result)
                return result

            return call

        setattr(module, name, wrap(original, name))
    for name in ("encode", "decode"):
        original = getattr(module.StreamingVAE, name)
        setattr(module.StreamingVAE, name, wrap(original, "vae_" + name))
    original_forward = module.WanTransformer3DModel.forward

    @functools.wraps(original_forward)
    def forward(*args, **kwargs):
        result = original_forward(*args, **kwargs)
        trace.emit("velocity", result[0])
        return result

    module.WanTransformer3DModel.forward = forward
    original_write = module.VideoWriterFfmpeg.write

    def write(self, frame):
        original_write(self, frame)
        trace.emit("rgb", frame)

    module.VideoWriterFfmpeg.write = write
    # Legacy pipeline images provide RequestState only a boolean trace flag.
    # Expose the same sink used by this module's instrumented forward.
    module._wan21_alignment_trace = trace
    return trace
