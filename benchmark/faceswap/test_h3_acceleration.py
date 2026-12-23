# SPDX-License-Identifier: Apache-2.0
"""Check the optional H3 startup cache and single-device compute paths."""

import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "python/sglang/multimodal_gen")
)
from runtime.faceswap.startup_cache import StartupCache, _version


class StartupTest(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)

    def test_isolation_corruption_and_rebuild(self):
        source = self.root / "weights"
        source.write_bytes(b"before")
        key = lambda: [_version(source), 0.2]
        cache = StartupCache(self.root, key)
        self.assertIsNone(cache.read())

        def write(d):
            (d / "part").write_bytes(b"abcd")

        with patch(
            "runtime.faceswap.startup_cache.shutil.disk_usage",
            return_value=SimpleNamespace(free=2 << 30),
        ):
            self.assertTrue(cache.publish(write, {"pairs": 1}, 4))
            self.assertEqual(cache.read(), {"pairs": 1})
            inode = cache.path.stat().st_ino
            self.assertTrue(cache.publish(write, {"pairs": 1}, 4))
            self.assertEqual(inode, cache.path.stat().st_ino)
            self.assertNotEqual(
                cache.key, StartupCache(self.root, lambda: [_version(source), 0.7]).key
            )
            (cache.path / "part").write_bytes(b"dcba")
            self.assertIsNone(cache.read())
            self.assertTrue(cache.publish(write, {"pairs": 2}, 4))
            self.assertEqual(cache.read(), {"pairs": 2})
            source.write_bytes(b"after!")
            self.assertIsNone(cache.read())
            self.assertNotEqual(cache.key, StartupCache(self.root, key).key)
            self.assertFalse(cache.publish(write, {"pairs": 3}, 4))

    def test_storage_limits(self):
        cache = StartupCache(self.root, lambda: "frozen")
        with patch(
            "runtime.faceswap.startup_cache.shutil.disk_usage",
            return_value=SimpleNamespace(free=128),
        ):
            self.assertFalse(cache.publish(lambda d: self.fail(), {}, 1))
        self.assertFalse(cache.path.exists())
        with patch.dict(os.environ, FACESWAP_STARTUP_DIR="relative"):
            self.assertIsNone(StartupCache.open({}, "adaln"))

    @unittest.skipUnless(
        importlib.util.find_spec("safetensors") and importlib.util.find_spec("torch"),
        "requires safetensors and torch",
    )
    def test_merged_weights_roundtrip(self):
        import torch

        store = StartupCache(self.root, lambda: "frozen")
        weights = {
            "a": torch.arange(12, dtype=torch.bfloat16).view(3, 4).T,
            "b": torch.ones(4),
        }
        with patch(
            "runtime.faceswap.startup_cache.shutil.disk_usage",
            return_value=SimpleNamespace(free=2 << 30),
        ):
            self.assertTrue(store.save_weights(weights, 7))
        copy, pairs = store.load_weights(weights)
        self.assertEqual(pairs, 7)
        for k, value in weights.items():
            self.assertTrue(torch.equal(copy[k], value))
        self.assertIsNone(store.load_weights({**weights, "a": weights["a"].float()}))
        self.assertIsNone(store.load_weights({**weights, "c": weights["a"]}))


@unittest.skipUnless(importlib.util.find_spec("lightx2v"), "requires the L40S image")
class H3KernelTest(unittest.TestCase):
    def setUp(self):
        import torch

        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (
            8,
            9,
        ):
            self.skipTest("requires SM89")
        self.torch = torch
        self.gen = torch.Generator(device="cuda").manual_seed(8425)

    def rand(self, *shape):
        return self.torch.randn(
            *shape, generator=self.gen, device="cuda", dtype=self.torch.bfloat16
        )

    def test_inplace_and_head_layout(self):
        from runtime.faceswap import qk_rope

        torch = self.torch
        for n in (1, 131, 2049):
            x = self.rand(n, 56, 128)
            w = self.rand(128)
            theta = self.rand(n, 96).float()
            freqs = theta.cos(), theta.sin()
            expected = qk_rope._run(x, w, freqs)
            direct = qk_rope._run(x, w, freqs, inplace=True, head_major=True)
            self.assertEqual(direct.stride(), (128, n * 128, 1))
            self.assertTrue(torch.equal(expected, direct))
            actual = qk_rope._run(x, w, freqs, inplace=True)
            self.assertEqual(actual.data_ptr(), x.data_ptr())
            self.assertTrue(torch.equal(expected, actual))
        self.assertFalse(qk_rope._owned(x, x, x))
        self.assertFalse(qk_rope._owned(x[:1], direct, expected))
        self.assertTrue(qk_rope._owned(x, x.clone(), expected))

    def test_relaxed_checks(self):
        from runtime.faceswap import fused_norm, qk_rope

        fused_norm._check(relaxed=True)
        qk_rope._check(relaxed=True, inplace=True, head_major=True)

    def test_bounded_prefix(self):
        from runtime.faceswap.invariants import prefix_budget

        self.assertEqual(prefix_budget(1 << 30, 127711), 0)
        self.assertGreater(prefix_budget(30 << 30, 127711), 4 << 30)
        self.assertLessEqual(prefix_budget(100 << 30, 127711), 6 << 30)

    def test_static_media_matches_joint_with_moving_text_and_targets(self):
        from flash_attn import flash_attn_func
        from runtime.faceswap.static_attention import (
            StaticMedia,
            install_static_attention,
        )

        torch = self.torch
        model = SimpleNamespace()
        self.assertTrue(install_static_attention(model))
        cache = StaticMedia(model._faceswap_partial_attention)
        stats = {"static_attention_hits": 0, "static_attention_builds": 0}
        fixed = tuple(self.rand(151, 4, 128) for _ in range(3))
        for lo in (13, 13, 13):
            dynamic = tuple(self.rand(181, 4, 128) for _ in range(3))
            q, k, v = (
                torch.cat((x[:lo], s, x[lo:]))
                for x, s in zip(dynamic, fixed, strict=True)
            )
            expected = flash_attn_func(q[None], k[None], v[None])[0]
            actual = cache.apply(fixed, dynamic, k, v, lo, stats)
            self.assertLess(
                (
                    (actual.float() - expected.float()).norm() / expected.float().norm()
                ).item(),
                0.008,
            )
            self.assertTrue(torch.isfinite(actual).all().item())
        self.assertEqual(stats["static_attention_builds"], 1)
        self.assertEqual(stats["static_attention_hits"], 2)
