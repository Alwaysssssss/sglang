# SPDX-License-Identifier: Apache-2.0
"""CPU regression tests for the erase rank's communication and sampling logic."""

import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from unittest.mock import Mock

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from sglang.multimodal_gen.runtime.erase.engine.context.progress_recorder import (
    EraseProgressRecorder,
)
from sglang.multimodal_gen.runtime.erase.engine.ops.mask_stabilize import (
    stabilize_mask_,
)
from sglang.multimodal_gen.runtime.erase.engine.ops.type_transfer import (
    load_extern_value,
)
from sglang.multimodal_gen.runtime.erase.engine.parallel import EraseParallel
from sglang.multimodal_gen.runtime.erase.engine.teacache.tea_cache import TeaCache
from sglang.multimodal_gen.runtime.erase.engine.wan.dmd import (
    WanDMD,
    flow_sigmas,
    pack_mask,
)
from sglang.multimodal_gen.runtime.erase.engine.wan.time_evaluate import (
    EraseWan2_2TimeEvaluate,
)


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
    def test_batch_mask_stabilization(self):
        # Different markers in the context and padding detect both leaks into
        # the valid range and writes outside it.
        for frames, overlap, length, dtype in (
            (81, 9, 72, torch.bfloat16),
            (121, 9, 14, torch.bfloat16),
            (9, 0, 6, torch.float32),
            (5, 2, 2, torch.float32),
            (5, 2, 1, torch.float32),
            (5, 2, 0, torch.float32),
        ):
            mask = torch.zeros(frames, 1, 3, 4, dtype=dtype)
            mask[:overlap, :, 0, 0] = 1
            mask[overlap + length :, :, 0, 1] = 1
            valid = mask[overlap : overlap + length]
            if length:
                valid[0, :, 1, 0] = 1
                valid[-1, :, 1, 1] = 1
                valid[length // 2, :, 2, 2] = 1
            for union, shape in (
                (False, False),
                (False, True),
                (True, False),
                (True, True),
            ):
                with self.subTest(
                    frames=frames, length=length, union=union, shape=shape
                ):
                    actual = mask.clone()
                    stabilize_mask_(
                        actual, overlap=overlap, length=length, union=union, shape=shape
                    )
                    expected = mask.clone()
                    for i in range(length):
                        window = valid[max(0, i - 2) : i + 3]
                        if union:
                            expected[overlap + i] = valid.amax(dim=0)
                        elif shape:
                            expected[overlap + i] = window.amax(dim=0)
                    torch.testing.assert_close(actual, expected, atol=0, rtol=0)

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

    def test_dmd_mask(self):
        # nearest-exact selects the lower-right pixel of each 2x2 block.
        mask = torch.arange(9 * 4 * 4).reshape(1, 9, 4, 4)
        packed = pack_mask(mask, (1, 48, 3, 2, 2))
        expected = mask[0, :, 1::2, 1::2].float()
        self.assertEqual(tuple(packed.shape), (1, 4, 3, 2, 2))
        for channel in range(4):
            torch.testing.assert_close(
                packed[0, channel], expected[[0, channel + 1, channel + 5]]
            )
        single = pack_mask(mask[:, :1], (1, 48, 1, 2, 2))
        torch.testing.assert_close(single, packed[:, :, :1])
        with self.assertRaises(ValueError):
            pack_mask(mask[:, :8], (1, 48, 3, 2, 2))

    def test_dmd_schedule(self):
        torch.testing.assert_close(
            flow_sigmas(), torch.tensor([1, 15 / 16, 5 / 6, 5 / 8, 0]), atol=0, rtol=0
        )

    def test_dmd_clip(self):
        # Exercise all four Euler steps on CPU without constructing the 5B model.
        pipe = WanDMD.__new__(WanDMD)
        pipe.device = torch.device("cpu")
        pipe.mean, pipe.std = 0, 1
        pipe.timesteps = (flow_sigmas()[:-1] * 1000).bfloat16()
        pipe.deltas = flow_sigmas().diff()
        pipe.encode_prompt = Mock(return_value=torch.ones(1, 2, 4))
        condition = torch.ones(1, 48, 2, 2, 2)
        pipe.vae = Mock()
        pipe.vae.encode.return_value.latent_dist.mode.return_value = condition
        video = torch.zeros(3, 5, 32, 32)
        pipe.vae.decode.return_value = (video.unsqueeze(0),)
        pipe.transformer = Mock(return_value=(condition.bfloat16(),))

        mask = torch.zeros(1, 5, 32, 32)
        mask[:, 2] = 1
        progress = EraseProgressRecorder(EraseWan2_2TimeEvaluate())
        pixels = pipe("desk", video, mask, seed=24, progress=progress)
        self.assertEqual(progress.time_evaluator.refer_time["transformer_blocks"][1], 4)
        self.assertGreater(progress.batch_progress(), 0.5)
        pipe.encode_prompt.assert_called_once_with("desk")
        self.assertEqual(pipe.transformer.call_count, 4)
        latent = torch.randn(
            condition.shape,
            generator=torch.Generator().manual_seed(24),
            dtype=torch.bfloat16,
        )
        for i, call in enumerate(pipe.transformer.call_args_list):
            hidden = call.kwargs["hidden_states"]
            self.assertEqual(tuple(hidden.shape), (1, 100, 2, 2, 2))
            torch.testing.assert_close(hidden[:, :48], latent)
            torch.testing.assert_close(hidden[:, 48:96], condition.bfloat16())
            self.assertTrue(hidden[:, 97, 1].eq(1).all())
            self.assertEqual(call.kwargs["timestep"].item(), [1000, 936, 832, 624][i])
            latent = (latent.float() + pipe.deltas[i]).bfloat16()
        torch.testing.assert_close(pipe.vae.decode.call_args.args[0], latent.float())
        self.assertEqual(tuple(pixels.shape), (5, 3, 32, 32))
        self.assertEqual(pixels.dtype, torch.uint8)
        self.assertTrue(pixels.eq(128).all())
        with self.assertRaises(ValueError):
            pipe("desk", video[:, :-1], mask[:, :-1], seed=24)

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
