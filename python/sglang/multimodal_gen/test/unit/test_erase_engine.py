# SPDX-License-Identifier: Apache-2.0
"""CPU regression tests for the erase rank's communication and sampling logic."""

import tempfile
import unittest
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from sglang.multimodal_gen.runtime.erase.engine.ops.type_transfer import (
    load_extern_value,
)
from sglang.multimodal_gen.runtime.erase.engine.parallel import EraseParallel
from sglang.multimodal_gen.runtime.erase.engine.teacache.tea_cache import TeaCache


def _check_ranks(rank, rendezvous):
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        group = EraseParallel()
        group.initialize()
        # Unique values along all dimensions detect a batch/head permutation
        # even if the forward and inverse all-to-all make the same mistake.
        full = torch.arange(2 * 6 * 4 * 8).reshape(2, 6, 4, 8)
        local = group.split(full)
        torch.testing.assert_close(local, full[:, rank * 3 : (rank + 1) * 3])
        by_head = group._exchange(local, 2, 1)
        torch.testing.assert_close(by_head, full[:, :, rank * 2 : (rank + 1) * 2])
        restored = group._exchange(by_head, 1, 2)
        torch.testing.assert_close(restored, local)
        torch.testing.assert_close(group.gather(restored), full)

        group.initialize(use_cfg=True)
        conditional, unconditional = group.gather_cfg(local)
        torch.testing.assert_close(conditional, full[:, :3])
        torch.testing.assert_close(unconditional, full[:, 3:])
    finally:
        dist.destroy_process_group()


class TestEraseEngine(unittest.TestCase):
    @unittest.skipUnless(dist.is_gloo_available(), "Gloo required")
    def test_distributed_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            mp.spawn(_check_ranks, (Path(tmp, "init").as_uri(),), nprocs=2)

    def test_single_rank_and_bad_splits(self):
        group = EraseParallel()
        value = torch.zeros(1, 5, 3, 8)
        self.assertIs(group._exchange(value, 2, 1), value)
        self.assertIs(group.gather(value), value)
        group.sp_size = 2
        with self.assertRaises(ValueError):
            group.split(value)
        with self.assertRaises(ValueError):
            group._exchange(value, 2, 1)

    def test_scene_lists(self):
        scenes = [[0, 35], [35, 60]]
        for source in (scenes, str(scenes), tuple(scenes), torch.tensor(scenes)):
            self.assertEqual(load_extern_value(source).tolist(), scenes)
        with self.assertRaises(ValueError):
            load_extern_value("list(range(2))")

    def test_cache_skip_limit_and_window_reset(self):
        for keys in (
            ["wan2.2", "erase", "ckp-00105000"],
            ["ltxvideo", "erase", "checkpoint-206K"],
        ):
            cache = TeaCache(keys, 1, 5, threshold=1.0, max_consecutive_skip=2)
            x = torch.ones(1, 2, 3, dtype=torch.bfloat16)
            self.assertFalse(cache.check(0, x, 19320))
            cache.store_truth(0, x, x, 2 * x)
            for i in (1, 2):
                self.assertTrue(cache.check(i, x, 19320))
                torch.testing.assert_close(cache.update(x, 3 * x), 4 * x)
            self.assertFalse(cache.check(3, x, 19320))
            cache.store_truth(3, x, x, 2 * x)
            cache.clear_cache()
            self.assertFalse(cache.check(4, x, 19320))


if __name__ == "__main__":
    unittest.main()
