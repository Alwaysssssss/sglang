# SPDX-License-Identifier: Apache-2.0
"""Safety checks around the image's two event-protected offload buffers."""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "python/sglang/multimodal_gen")
)
from runtime.faceswap.offload import (
    configure_execution,
    prepare_residency,
    resident_count,
)


class OffloadTest(unittest.TestCase):
    def test_memory_limit(self):
        gib = 1 << 30
        size = 770725376
        self.assertEqual(resident_count(24, 32 * gib, size, 10248), 24)
        self.assertEqual(resident_count(50, 10 * gib, size, 10248), 3)
        self.assertEqual(resident_count(24, 16 * gib, size, 145000), 0)
        self.assertEqual(resident_count(0, 32 * gib, size, 10248), 0)

    def test_disabled(self):
        self.assertEqual(prepare_residency(SimpleNamespace(execution={})), {})
        self.assertEqual(configure_execution(None, {}), {})

    def test_missing_optional_dependencies(self):
        options = dict.fromkeys(
            (
                "exact_rope",
                "exact_modulation",
                "exact_block_norm",
                "exact_qk_norm",
                "exact_swiglu",
            ),
            True,
        )
        model = SimpleNamespace(transformer_infer=SimpleNamespace())
        with patch("runtime.faceswap.offload.import_module", side_effect=ImportError):
            self.assertEqual(
                configure_execution(model, options), dict.fromkeys(options, False)
            )

    @unittest.skipUnless(importlib.util.find_spec("lightx2v"), "requires image")
    def test_unsafe_placement_is_rejected(self):
        import torch

        config = {
            "model_cls": "minimax_h3",
            "model_variant": "ref2av",
            "cpu_offload": True,
        }
        model = SimpleNamespace(
            config=config,
            block_offload=True,
            transformer_infer=SimpleNamespace(infer_dtype=torch.bfloat16),
        )
        for incompatible in (
            "lora_dynamic_apply",
            "tensor_parallel",
            "dit_quantized",
            "use_compile",
            "shared_cpu_weights",
            "adapter_model_path",
            "enable_cuda_graph",
            "cfg_parallel",
            "pipefusion_parallel",
        ):
            with (
                self.subTest(flag=incompatible),
                patch.dict(config, {incompatible: True}),
                self.assertRaisesRegex(ValueError, "fixed"),
            ):
                configure_execution(model, {"event_offload": True})

    @unittest.skipUnless(importlib.util.find_spec("lightx2v"), "requires image")
    def test_weight_allocation_failure_returns_to_streaming(self):
        import torch
        from lightx2v.common.offload.resident import ResidentBlocks

        runner = SimpleNamespace(
            execution={"event_offload": True, "resident_blocks": 2},
            execution_stats={"block_bytes": 100},
            scheduler=SimpleNamespace(layout=SimpleNamespace(sequence_length=15)),
            model=SimpleNamespace(
                transformer_weights=SimpleNamespace(blocks=[None] * 5),
                transformer_infer=SimpleNamespace(),
            ),
        )
        with (
            patch.object(torch.cuda, "mem_get_info", return_value=(25 << 30, 45 << 30)),
            patch.object(
                ResidentBlocks,
                "prepare",
                side_effect=torch.cuda.OutOfMemoryError("fixture"),
            ),
        ):
            stats = prepare_residency(runner)
        self.assertEqual(stats["streamed_bytes_per_step"], 500)
        self.assertEqual(stats["resident_blocks"], 0)
        self.assertEqual(runner.model.transformer_infer.resident_blocks.count, 0)
