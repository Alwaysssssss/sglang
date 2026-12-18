# SPDX-License-Identifier: Apache-2.0
"""Check launch-time H3 tables against the image loader and online math."""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "python/sglang/multimodal_gen")
)
from runtime.faceswap.adaln import precompute_adaln


class TestAdaln(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = {
            "model_cls": "minimax_h3",
            "model_variant": "ref2av",
            "infer_steps": 29,
            "num_layers": 2,
            "hidden_size": 16,
            "freq_dim": 8,
            "dit_original_ckpt": str(self.root),
            "use_adaln_cache": False,
        }

    def test_unsupported_recipe_preserves_online_path(self):
        self.config["dit_quantized"] = True
        with precompute_adaln(self.config) as stats:
            self.assertFalse(stats["enabled"])
            self.assertIn("dit_quantized", stats["reason"])
            self.assertFalse(self.config["use_adaln_cache"])
            self.assertTrue(self.config["allow_online_adaln_offload"])

    @unittest.skipUnless(
        importlib.util.find_spec("safetensors"), "requires safetensors"
    )
    def test_lora_modifying_time_weights_preserves_online_path(self):
        import numpy as np
        from safetensors.numpy import save_file

        path = self.root / "adapter.safetensors"
        key = "transformer_blocks.0.adaln_proj.linear.lora_A.weight"
        save_file({key: np.zeros((1, 2), dtype=np.float32)}, str(path))
        self.config["lora_configs"] = [{"path": str(path)}]
        with precompute_adaln(self.config) as stats:
            self.assertFalse(stats["enabled"])
            self.assertIn(key, stats["reason"])
            self.assertFalse(self.config["use_adaln_cache"])

    @unittest.skipUnless(
        importlib.util.find_spec("lightx2v"), "requires the L40S image"
    )
    def test_gpu_cache_matches_every_online_step_and_cleans_up(self):
        import torch
        import torch.nn.functional as F
        from safetensors.torch import save_file

        if not torch.cuda.is_available():
            self.skipTest("requires CUDA")
        from lightx2v.models.networks.minimax_h3 import adaln_cache as cache
        from lightx2v.models.networks.minimax_h3.infer.pre_infer import (
            timestep_embedding,
        )
        from lightx2v.models.schedulers.minimax_h3.scheduler import make_h3_schedules

        generator = torch.Generator().manual_seed(42)
        tensors = {}

        def layer(prefix, out_features, in_features, dtype=torch.bfloat16):
            for suffix, shape in [
                (".weight", (out_features, in_features)),
                (".bias", (out_features,)),
            ]:
                tensors[prefix + suffix] = torch.randn(
                    shape, generator=generator, dtype=dtype
                )

        layer("time_embedder.linear_1", 16, 8, torch.float32)
        layer("time_embedder.linear_2", 8, 16, torch.float32)
        layer("norm_out.linear", 32, 8)
        for i in range(2):
            layer(f"transformer_blocks.{i}.adaln_proj.linear", 18 * 16, 8)
        save_file(tensors, str(self.root / "weights.safetensors"))
        index = {"weight_map": dict.fromkeys(tensors, "weights.safetensors")}
        (self.root / "diffusion_pytorch_model.safetensors.index.json").write_text(
            json.dumps(index)
        )
        with precompute_adaln(self.config) as stats:
            self.assertTrue(stats["enabled"], stats)
            self.assertEqual(stats["entries"], 58)
            cache_dir = Path(self.config["adaln_cache_dir"])
            blocks, final = cache.load_persistent_adaln_cache(self.config, "cuda")
        self.assertFalse(cache_dir.exists())
        weights = {k: v.cuda() for k, v in tensors.items()}

        def linear(x, prefix):
            w, bias = weights[prefix + ".weight"], weights[prefix + ".bias"]
            out = x.new_empty((len(x), len(bias)))
            return torch.addmm(bias, x, w.t(), out=out)

        (_, video), (_, audio) = make_h3_schedules(self.config, "cuda")
        for v, a in zip(video.tolist(), audio.tolist(), strict=True):
            for audio_ref in ([], [1.0]):
                ts = torch.unique(torch.tensor([v, a, max(v, 0.999), *audio_ref]))
                key = tuple(ts.tolist())
                y = timestep_embedding(ts.cuda(), 8)
                y = F.silu(linear(y, "time_embedder.linear_1"))
                y = F.silu(linear(y, "time_embedder.linear_2")).bfloat16()
                self.assertTrue(torch.equal(linear(y, "norm_out.linear"), final[key]))
                for i in range(2):
                    x = linear(y, f"transformer_blocks.{i}.adaln_proj.linear")
                    self.assertTrue(torch.equal(x.view(-1, 6 * 16), blocks[key][i]))
