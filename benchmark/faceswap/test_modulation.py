# SPDX-License-Identifier: Apache-2.0
"""Check per-operation BF16 rounding with the exact H3 table layout."""

import importlib.util
import sys
import unittest
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "python/sglang/multimodal_gen")
)


@unittest.skipUnless(importlib.util.find_spec("triton"), "requires Triton")
class TestModulation(unittest.TestCase):
    def setUp(self):
        import torch

        if not torch.cuda.is_available():
            self.skipTest("needs a CUDA device")

    def test_rounding_and_rng(self):
        import torch
        from runtime.faceswap.modulation import _check

        state = torch.cuda.get_rng_state()
        _check(5376)
        _check(113)

        from runtime.faceswap.modulation import _check_norm

        if torch.__version__ == "2.5.1+cu124":
            _check_norm(5376)
        self.assertTrue(torch.equal(state, torch.cuda.get_rng_state()))

    @unittest.skipUnless(
        importlib.util.find_spec("lightx2v"), "requires the L40S image"
    )
    def test_full_norm(self):
        from types import SimpleNamespace

        import torch
        from runtime.faceswap.fused_norm import _check, try_norm
        from runtime.faceswap.modulation import modulate

        if torch.__version__ != "2.5.1+cu124" or torch.cuda.get_device_capability() != (
            8,
            9,
        ):
            self.skipTest("H3 reduction schedule is specific to the release image")
        state = torch.cuda.get_rng_state()
        _check()
        self.assertTrue(torch.equal(state, torch.cuda.get_rng_state()))
        gen = torch.Generator(device="cuda").manual_seed(8541)

        def rand(n, width=5376):
            return torch.randn(
                n, width, device="cuda", dtype=torch.bfloat16, generator=gen
            )

        w = rand(1)[0]
        norm = SimpleNamespace(_get_actual_weight=lambda: w)
        x = rand(33739)
        r = rand(len(x))
        rows = torch.arange(len(x), device="cuda", dtype=torch.int32) % 9
        shifts, gates, other, _ = rand(9, 32256).split((10752, 5376, 10752, 5376), -1)
        for shift, res, gate in ((shifts, None, None), (other, r, gates)):
            y = x if res is None else modulate(x, gate, rows, res)
            expected = modulate(y, shift, rows, norm=norm)
            updated, out = try_norm(x, norm, shift, rows, res, gate)
            self.assertTrue(
                torch.equal(out.view(torch.int16), expected.view(torch.int16))
            )
            if res is not None:
                self.assertTrue(
                    torch.equal(updated.view(torch.int16), y.view(torch.int16))
                )
        self.assertIsNone(try_norm(x[:12], norm, shifts, rows[:12]))
        self.assertIsNone(try_norm(x, norm, shifts, rows, r, gates.contiguous()))
        self.assertIsNone(try_norm(x, norm, shifts, rows[:-1]))
        self.assertIsNone(try_norm(x[:, ::2], norm, shifts, rows))

    def test_packed_visits(self):
        import torch
        from runtime.faceswap.modulation import modulate

        rng = torch.Generator(device="cuda").manual_seed(42)
        w = 5376

        def rand(n, m):
            return torch.randn(n, m, device="cuda", generator=rng, dtype=torch.bfloat16)

        for n in (10248, 16120, 21991):
            indices = torch.randint(0, 12, (n,), device="cuda", generator=rng)
            x = rand(n, w)
            residual = rand(n, w)
            for part in rand(12, 6 * w).chunk(2, -1):
                shift, scale, gate = part.chunk(3, -1)
                ref = x * (1.0 + scale.index_select(0, indices)) + shift.index_select(
                    0, indices
                )
                y = modulate(x, part[:, : 2 * w], indices)
                self.assertTrue(torch.equal(y.view(torch.int16), ref.view(torch.int16)))
                out = modulate(y, gate, indices, residual)
                ref = residual + gate.index_select(0, indices) * ref
                self.assertTrue(
                    torch.equal(out.view(torch.int16), ref.view(torch.int16))
                )
        # Strided non-contiguous input must take the eager path.
        sliced = x[:, ::2]
        view = gate[:, ::2]
        out = modulate(sliced, view, indices, residual[:, ::2])
        self.assertTrue(
            torch.equal(out, residual[:, ::2] + view.index_select(0, indices) * sliced)
        )
