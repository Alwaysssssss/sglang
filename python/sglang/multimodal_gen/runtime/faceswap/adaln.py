# SPDX-License-Identifier: Apache-2.0
"""Build H3's exact time-only modulation tables while starting a worker."""

import json
import logging
import shutil
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

logger = logging.getLogger(__name__)


def _check_recipe(config):
    if (
        config.get("model_cls") != "minimax_h3"
        or config.get("model_variant") != "ref2av"
    ):
        raise ValueError("requires MiniMax-H3 ref2av")
    for option in (
        "dit_quantized",
        "dit_disk_streaming",
        "parallel",
        "tensor_parallel",
        "lora_dynamic_apply",
        "dummy_model",
    ):
        if config.get(option):
            raise ValueError(f"unsupported {option}")
    from safetensors import safe_open

    # LightX2V drops these weights *before* applying LoRA in cached mode.
    # Never silently serve base-model projections for an adapter targeting them.
    for adapter in config.get("lora_configs") or ():
        with safe_open(str(adapter["path"]), framework="pt", device="cpu") as f:
            for name in f.keys():  # noqa: SIM118 - safe_open is not iterable
                if any(s in name for s in ("time_embedder", "norm_out", "adaln_proj")):
                    raise ValueError(f"LoRA targets a cached projection: {name}")
                if not name.startswith(("token_refiner.", "transformer_blocks.")):
                    raise ValueError(f"unsupported LoRA target: {name}")


def _build(config):
    import torch
    import torch.nn.functional as F
    from lightx2v.models.networks.minimax_h3 import adaln_cache as cache
    from lightx2v.models.networks.minimax_h3.infer.pre_infer import timestep_embedding
    from lightx2v.utils.envs import GET_DTYPE
    from safetensors import safe_open
    from safetensors.torch import save_file

    if GET_DTYPE() != torch.bfloat16 or not torch.cuda.is_available():
        raise ValueError("requires BF16 on CUDA")

    spec = cache._build_spec(config)
    directory = cache._cache_path(config)
    root = Path(config["dit_original_ckpt"])
    index = root / "diffusion_pytorch_model.safetensors.index.json"
    shards = json.loads(index.read_text())["weight_map"]
    tables = {}
    with torch.no_grad(), ExitStack() as stack:
        files = {}

        def read(name, dtype):
            shard = shards[name]
            if shard not in files:
                files[shard] = stack.enter_context(
                    safe_open(str(root / shard), framework="pt", device="cpu")
                )
            value = files[shard].get_tensor(name)
            if value.dtype != dtype:
                raise ValueError(f"unexpected dtype {value.dtype} for {name}")
            return value.to("cuda")

        def project(prefix, inputs, dtype):
            # Preserve MMWeight.apply's transposed view, bias and GEMM shape.
            # Concatenating steps can select a different reduction kernel.
            weight = read(prefix + ".weight", dtype).t()
            bias = read(prefix + ".bias", dtype)
            return [torch.addmm(bias, rows, weight) for rows in inputs]

        entries = spec["entries"]
        times = [
            timestep_embedding(
                cache._timesteps_from_bits(e["timestep_bits"], "cuda"), spec["freq_dim"]
            )
            for e in entries
        ]
        for layer in ("time_embedder.linear_1", "time_embedder.linear_2"):
            times = [F.silu(x) for x in project(layer, times, torch.float32)]
        inputs = [x.to(torch.bfloat16) for x in times]
        final = project("norm_out.linear", inputs, torch.bfloat16)
        for entry, rows in zip(entries, final, strict=True):
            tables[cache._norm_out_key(entry)] = rows.cpu()
        for i in range(spec["num_layers"]):
            prefix = f"transformer_blocks.{i}.adaln_proj.linear"
            results = project(prefix, inputs, torch.bfloat16)
            for entry, rows in zip(entries, results, strict=True):
                tables[cache._block_key(i, entry)] = rows.view(
                    -1, 6 * spec["hidden_size"]
                ).cpu()

    directory.mkdir(parents=True)
    path = directory / "adaln_cache.safetensors"
    save_file(tables, str(path))
    (directory / "manifest.json").write_text(json.dumps(spec))
    if not cache._validate_cache(directory, spec):
        raise ValueError("LightX2V rejected the generated AdaLN cache")
    return {
        "entries": len(entries),
        "layers": spec["num_layers"],
        "bytes": path.stat().st_size,
    }


def _persistent(config):
    from lightx2v.models.networks.minimax_h3 import adaln_cache as cache

    from .startup_cache import StartupCache

    spec = cache._build_spec(config)
    store = StartupCache.open(config, "adaln", spec)
    if store is None:
        return _build(config)
    meta = store.read()
    target = cache._cache_path(config)
    if isinstance(meta, dict) and cache._validate_cache(store.path, spec):
        # Reuse through a private per-worker directory. The image still
        # validates its own manifest and loads exactly the normal table.
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(store.path, target_is_directory=True)
        return {**meta, "persistent_hit": True}
    stats = _build(config)

    def write(directory):
        for name in ("manifest.json", "adaln_cache.safetensors"):
            shutil.copyfile(target / name, directory / name)

    saved = store.publish(write, stats, stats["bytes"])
    return {**stats, "persistent_hit": False, "persistent_saved": saved}


@contextmanager
def precompute_adaln(config, *, persistent=False):
    """Enable the native loader only if all projections are safe and validated.

    init_modules locks config and materializes the tables on the GPU. The
    temporary files are private to this worker and removed on context exit.
    """
    started = perf_counter()
    stats = {"enabled": False}
    with ExitStack() as stack:
        try:
            _check_recipe(config)
            root = stack.enter_context(TemporaryDirectory(prefix="faceswap-adaln-"))
            options = {"use_adaln_cache": True, "adaln_cache_dir": root}
            builder = _persistent if persistent else _build
            stats.update(builder({**config, **options}))
        except Exception as exc:  # noqa: BLE001 - optional optimization only
            stats["reason"] = f"{type(exc).__name__}: {exc}"
            logger.warning("Using online H3 AdaLN: %s", stats["reason"])
            config.update(
                {"use_adaln_cache": False, "allow_online_adaln_offload": True}
            )
        else:
            config.update(options)
            stats["enabled"] = True
        stats["seconds"] = perf_counter() - started
        yield stats
