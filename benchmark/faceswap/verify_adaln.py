# SPDX-License-Identifier: Apache-2.0
"""Check the real launch tables against the online LightX2V layers on one GPU."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import infer_headswap
import torch
import torch.nn.functional as F
from lightx2v.common import ops  # noqa: F401 - register the release MM kernels
from lightx2v.common.ops.mm.mm_weight import MMWeight
from lightx2v.models.networks.minimax_h3.adaln_cache import load_persistent_adaln_cache
from lightx2v.models.networks.minimax_h3.infer.pre_infer import timestep_embedding
from lightx2v.models.networks.minimax_h3.infer.transformer_infer import (
    MiniMaxH3TransformerInfer,
)
from lightx2v.models.networks.minimax_h3.packing import (
    CONDITION_AUDIO_TIMESTEP,
    KEYFRAME_NOISE_AUG,
)
from lightx2v.models.schedulers.minimax_h3.scheduler import make_h3_schedules
from lightx2v.utils.set_config import build_startup_config
from runtime.faceswap.adaln import precompute_adaln
from safetensors import safe_open


def timestep_groups(config):
    (_, video), (_, audio) = make_h3_schedules(config, "cuda")
    for v, a in zip(video.tolist(), audio.tolist(), strict=True):
        for audio_anchor in ((CONDITION_AUDIO_TIMESTEP,), ()):
            values = torch.tensor(
                [v, a, max(v, KEYFRAME_NOISE_AUG), *audio_anchor], dtype=torch.float32
            )
            yield tuple(torch.unique(values, sorted=True).tolist())


@torch.no_grad()
def verify(model_path, lora):
    config = build_startup_config(
        {
            **infer_headswap.CONFIG_TEMPLATE,
            "model_cls": "minimax_h3",
            "model_variant": "ref2av",
            "task": "ref2av",
            "infer_steps": 29,
            "model_path": str(model_path),
            "lora_configs": [{"path": str(lora), "strength": 2.0, "alpha": 128}],
        }
    )
    with precompute_adaln(config) as stats:
        if not stats["enabled"]:
            raise ValueError(stats["reason"])
        start = perf_counter()
        blocks, final = load_persistent_adaln_cache(config, "cuda")
        torch.cuda.synchronize()
        stats["load_s"] = perf_counter() - start
    keys = list(timestep_groups(config))
    if set(keys) != blocks.keys() or set(keys) != final.keys():
        raise ValueError("Time groups differ from the loaded H3 table")
    root = Path(config["dit_original_ckpt"])
    index = root / "diffusion_pytorch_model.safetensors.index.json"
    shards = json.loads(index.read_text())["weight_map"]
    results = []

    def check(plan, layer, online, cached):
        same = torch.equal(online, cached)
        results.append(
            {
                "plan_idx": plan,
                "layer": layer,
                "equal": same,
                "shape": list(online.shape),
                "dtype": str(online.dtype),
                "different_values": 0 if same else int((online != cached).sum()),
                "max_abs": 0 if same else float((online - cached).abs().amax()),
            }
        )

    with ExitStack() as stack:
        files = {}

        def tensor(name):
            path = root / shards[name]
            if path not in files:
                files[path] = stack.enter_context(
                    safe_open(str(path), framework="pt", device="cpu")
                )
            return files[path].get_tensor(name).cuda()

        def linear(prefix):
            weight = MMWeight(prefix + ".weight", prefix + ".bias")
            weight.weight = tensor(prefix + ".weight").t()
            weight.bias = tensor(prefix + ".bias")
            return weight

        first = linear("time_embedder.linear_1")
        second = linear("time_embedder.linear_2")
        norm = linear("norm_out.linear")
        embeddings = []
        for step, key in enumerate(keys):
            t = timestep_embedding(
                torch.tensor(key, device="cuda", dtype=torch.float32),
                config["freq_dim"],
            )
            t = second.apply(F.silu(first.apply(t)))
            check(step, "norm_out", norm.apply(F.silu(t).bfloat16()), final[key])
            embeddings.append(SimpleNamespace(temb=t))

        # Isolate the original online method without loading the entire DiT.
        online = object.__new__(MiniMaxH3TransformerInfer)
        online.tp_size = 1
        online.infer_dtype = torch.bfloat16
        online.hidden_size = config["hidden_size"]
        for i in range(config["num_layers"]):
            block = SimpleNamespace(
                adaln=linear(f"transformer_blocks.{i}.adaln_proj.linear")
            )
            for step, key in enumerate(keys):
                check(
                    step,
                    i,
                    online._compute_adaln_table(block, embeddings[step]),
                    blocks[key][i],
                )
    stats.update(
        torch=torch.__version__,
        gpu=torch.cuda.get_device_name(),
        peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        norm_out_count=len(keys),
        adaln_count=len(keys) * config["num_layers"],
        equal=sum(r["equal"] for r in results),
        different_values=sum(r["different_values"] for r in results),
        max_abs=max(r["max_abs"] for r in results),
        passed=all(r["equal"] for r in results),
    )
    return {"summary": stats, "timesteps": keys, "results": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--lora", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = verify(args.model_path, args.lora)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["summary"]))
    raise SystemExit(int(not report["summary"]["passed"]))
