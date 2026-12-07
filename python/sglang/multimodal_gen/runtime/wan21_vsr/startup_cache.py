"""Content-addressed, atomically published worker startup artifacts."""

from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import diffusers
import torch
import transformers


def _digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _files(directory):
    return {str(f.relative_to(directory)): _digest(f)
            for f in sorted(directory.rglob("*")) if f.is_file()}


@contextmanager
def _artifact(root, kind, inputs, settings, device):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    details = dict(inputs=[_files(Path(d)) for d in inputs], settings=settings,
                   torch=torch.__version__, cuda=torch.version.cuda,
                   diffusers=diffusers.__version__, transformers=transformers.__version__,
                   gpu=torch.cuda.get_device_name(device), matmul=torch.get_float32_matmul_precision(),
                   source={name: _digest(Path(__file__).with_name(name))
                           for name in ("sr_cond.py", "model.py", "lora.py", "startup_cache.py")})
    key = hashlib.sha256(json.dumps(details, sort_keys=True).encode()).hexdigest()
    target = root / f"{kind}-{key}"
    with (root / f"{target.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target.is_dir():
            record = json.loads((target / "identity.json").read_text())
            if record["key"] != key or record["files"] != _files(target / "data"):
                raise ValueError(f"Invalid Wan21 cached artifact {target}")
            yield target / "data", True
        else:
            with TemporaryDirectory(dir=root) as work:
                pending = Path(work) / "artifact"
                data = pending / "data"
                data.mkdir(parents=True)
                yield data, False
                (pending / "identity.json").write_text(json.dumps(
                    dict(key=key, sources=details, files=_files(data)), indent=2))
                os.rename(pending, target)


def load_prompts(root, args, device, dtype, generate):
    from safetensors.torch import load_file, save_file

    base = Path(args.model_path)
    settings = [args.prompt, args.max_sequence_length, args.guidance_scale, str(dtype)]
    with _artifact(root, "prompt", [base / "text_encoder", base / "tokenizer"],
                   settings, device) as (directory, hit):
        file = directory / "embeddings.safetensors"
        if hit:
            values = load_file(file, device=str(device))
            return values["positive"], values.get("empty")
        positive, empty = generate()
        values = {"positive": positive.cpu().contiguous()}
        if empty is not None:
            values["empty"] = empty.cpu().contiguous()
        save_file(values, file)
        return positive, empty


def load_merged(root, args, dtype, device, model_class, generate):
    from .model import ADAPTER_CONFIG_NAME, resolve_lora_base

    adapter = Path(args.lora_dir)
    config = json.loads((adapter / ADAPTER_CONFIG_NAME).read_text())
    base = resolve_lora_base(args, config["base_transformer"])
    inputs = [Path(base) / "transformer", adapter]
    with _artifact(root, "merged", inputs, [str(dtype)], device) as (directory, hit):
        if hit:
            return model_class.from_pretrained(directory, torch_dtype=dtype, low_cpu_mem_usage=True)
        model = generate()
        model.save_pretrained(directory, safe_serialization=True)
        return model
