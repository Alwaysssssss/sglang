# SPDX-License-Identifier: Apache-2.0
"""Synthetic checks for the H3 BF16 cuBLASLt path on the release image."""

import importlib.util
import sys
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "python/sglang/multimodal_gen")
)


@unittest.skipUnless(importlib.util.find_spec("lightx2v"), "requires the L40S image")
class ProjectionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from runtime.faceswap.blaslt import BlasLt, Projection, environment, shape_key

        if not torch.cuda.is_available():
            raise unittest.SkipTest("requires a CUDA device")
        shape = (4106, 14336, 5376)
        cls.key = shape_key(shape)
        m, k, n = shape
        gen = torch.Generator(device="cuda").manual_seed(124)
        cls.x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda", generator=gen)
        cls.weight = torch.randn(
            n, k, dtype=torch.bfloat16, device="cuda", generator=gen
        ).t()
        cls.reference = torch.mm(cls.x, cls.weight)
        out = torch.empty_like(cls.reference)
        with ExitStack() as stack:
            lt = BlasLt(stack)
            cls.env = environment(lt)
            plan = Projection(lt, shape)
            for config, algo in plan.candidates().items():
                plan.run(algo, cls.x, cls.weight, out)
                if torch.equal(cls.reference.view(torch.int16), out.view(torch.int16)):
                    cls.config = list(config)
                    break
            else:
                raise AssertionError("No exact BF16 candidate on this device")

    def setUp(self):
        import torch
        from lightx2v.common.ops.mm.mm_weight import MMWeight

        self.layer = MMWeight("transformer_blocks.0.ff.net.2.weight")
        self.layer.weight = self.weight
        block = SimpleNamespace(ff=SimpleNamespace(out_proj=self.layer))
        manager = SimpleNamespace(cuda_buffers=[block])
        layout = SimpleNamespace(
            sequence_length=10248,
            audio_indices=torch.arange(6142, 6152),
            video_indices=torch.arange(6152, 10248),
            num_condition_audio_rows=0,
            num_condition_video_rows=0,
        )
        self.profile = {"environment": self.env, "algorithms": {self.key: self.config}}
        self.runner = SimpleNamespace(
            execution={"gemm_plan": self.profile},
            execution_stats={},
            scheduler=SimpleNamespace(layout_cpu=layout, layout=layout),
            model=SimpleNamespace(
                _faceswap_last_block=True,
                transformer_infer=SimpleNamespace(offload_manager=manager),
                transformer_weights=SimpleNamespace(blocks=[block]),
            ),
            denoise_stats={"rows": 10248},
        )

    def check_output(self):
        import torch

        out = self.layer.apply(self.x)
        self.assertTrue(
            torch.equal(self.reference.view(torch.int16), out.view(torch.int16))
        )

    def test_compute_stream_and_cleanup(self):
        import torch
        from runtime.faceswap.gemm import projection_scope

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        for strict in (False, True):
            self.runner.execution_stats["gpu_ffn"] = strict
            self.runner.execution["verify_bf16_gemm"] = strict
            with torch.cuda.stream(stream), projection_scope(self.runner):
                self.check_output()
                self.check_output()
                self.layer.apply(self.x[:8])
                self.layer.weight = self.weight.contiguous()
                self.layer.apply(self.x)
                self.layer.weight = self.weight
            stream.synchronize()
            self.assertNotIn("apply", vars(self.layer))
            stats = self.runner.denoise_stats["bf16_gemm"]
            self.assertEqual(stats["calls"], 2)
            self.assertEqual(stats["checks"], 2 if strict else 1)
            self.assertEqual(stats["layout_fallbacks"], 1)
            self.assertEqual(stats["verified_shapes"], [self.key])
        with (
            self.assertRaisesRegex(RuntimeError, "abort"),
            projection_scope(self.runner),
        ):
            self.assertIn("apply", vars(self.layer))
            raise RuntimeError("abort")
        self.assertNotIn("apply", vars(self.layer))

    def test_mismatch_disables_only_the_current_request(self):
        from runtime.faceswap.gemm import Projection, projection_scope

        def wrong(plan, algo, x, weight, out):
            out.zero_()

        with patch.object(Projection, "run", wrong), projection_scope(self.runner):
            self.check_output()
            self.check_output()
        stats = self.runner.denoise_stats["bf16_gemm"]
        self.assertEqual(stats["checks"], 1)
        self.assertEqual(stats["calls"], 0)
        self.assertEqual(stats["rejected"], {self.key: "bit_mismatch"})
        with projection_scope(self.runner):
            self.check_output()
        self.assertEqual(self.runner.denoise_stats["bf16_gemm"]["calls"], 1)

    def test_optional_backend_and_memory_failures(self):
        import torch
        from runtime.faceswap.gemm import Projection, projection_scope

        with (
            patch("runtime.faceswap.gemm.BlasLt", side_effect=OSError("not installed")),
            projection_scope(self.runner),
        ):
            self.assertNotIn("apply", vars(self.layer))
            self.check_output()
        stats = self.runner.denoise_stats["bf16_gemm"]
        self.assertEqual(stats["fallback"], "not installed")
        with projection_scope(self.runner):
            self.check_output()
            with patch.object(
                Projection, "run", side_effect=torch.cuda.OutOfMemoryError
            ) as run:
                self.check_output()
                self.check_output()
                run.assert_called_once()
        stats = self.runner.denoise_stats["bf16_gemm"]
        self.assertEqual(stats["rejected"], {self.key: "OutOfMemoryError"})
        self.assertEqual(stats["calls"], 1)

    def test_unsupported_environment_shape_and_config(self):
        from runtime.faceswap.gemm import projection_scope

        self.profile["environment"] = {}
        with projection_scope(self.runner):
            self.assertNotIn("apply", vars(self.layer))
            self.assertEqual(
                self.runner.denoise_stats["bf16_gemm"]["fallback"],
                "environment_mismatch",
            )
        self.profile["environment"] = self.env
        self.profile["algorithms"][self.key] = [0] * 9
        with projection_scope(self.runner):
            self.check_output()
        self.assertEqual(
            self.runner.denoise_stats["bf16_gemm"]["rejected"],
            {self.key: "algorithm_unavailable"},
        )
        self.runner.model._faceswap_last_block = False
        with (
            patch("runtime.faceswap.gemm.BlasLt") as factory,
            projection_scope(self.runner),
        ):
            factory.assert_not_called()
            self.assertNotIn("apply", vars(self.layer))
            self.assertEqual(
                self.runner.denoise_stats["bf16_gemm"]["fallback"], "shape_mismatch"
            )

    def test_tuning_thresholds(self):
        from bench_bf16 import _gate

        self.assertFalse(_gate([[1, 0.999]] * 10))
        self.assertFalse(_gate([[1, 0.90]] * 5 + [[1, 1.01]] * 5))
        self.assertTrue(_gate([[1, 0.97]] * 6 + [[1, 1.01]] * 4))
