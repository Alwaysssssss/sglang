# SPDX-License-Identifier: Apache-2.0
"""CPU checks for H3 tile order, overlap, and graph output ownership."""

import importlib.util
import sys
import unittest
import weakref
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "python/sglang/multimodal_gen")
)


@unittest.skipUnless(importlib.util.find_spec("lightx2v"), "requires the L40S image")
class TestParallelVAE(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        # The image checks the device at import, even for CPU-only models.
        with patch("lightx2v_platform.check_ai_device"):
            from lightx2v.models.video_encoders.hf.minimax_h3.video_vae import (
                MiniMaxH3VideoVAE,
            )

        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(42)
            cls.vae = MiniMaxH3VideoVAE(
                dict(
                    block_out_channels=[4, 4],
                    layers_per_block=1,
                    norm_num_groups=1,
                    spatial_downsample_factors=[2, 2],
                    temporal_downsample_factors=[2, 2],
                    latent_channels=2,
                    decoder_num_layers=1,
                    decoder_num_attention_heads=1,
                    decoder_attention_head_dim=16,
                ),
                device="cpu",
            ).eval()
        for module in cls.vae.modules():
            if hasattr(module, "infer_dtype"):
                module.infer_dtype = torch.float32
        # Nonzero attention makes overlapping windows produce distinct pixels.
        with torch.no_grad():
            cls.vae.decoder.transformer_blocks[0].scale1.fill_(1)
        cls.vae.enable_tiling(12, 12, 4, 4)

    def test_native_stitching_and_posterior(self):
        import torch
        from runtime.faceswap.parallel_vae import ParallelVAE

        v = self.vae
        ctx = ParallelVAE.__new__(ParallelVAE)
        ctx.vae = v
        ctx.stats = dict(encode_tiles=0, decode_tiles=0)
        ctx.encoders, ctx.images, ctx.decoders = [], [], []

        def evaluate(tiles, graphs, offset=0):
            self.assertEqual(offset, 0)
            self.assertEqual(len(tiles), 15)  # 3 rows, 5 columns, unequal overlaps
            if graphs is ctx.decoders:
                return [v.decoder(v.post_quant_conv(t)) for t in tiles]
            self.assertIs(graphs, ctx.images if tiles[0].size(2) == 1 else ctx.encoders)
            return [v.quant_conv(v.encoder(t)) for t in tiles]

        ctx._map = evaluate
        rng = torch.Generator().manual_seed(14)
        with torch.no_grad():
            for frames in (1, 22, 56):
                pixels = torch.randn(1, 3, frames, 24, 44, generator=rng)
                ref = v.encode_condition(pixels, video=frames > 1)
                with patch.object(v, "_encode_clip", ctx._encode_clip):
                    got = v.encode_condition(pixels, video=frames > 1)
                self.assertTrue(torch.equal(got, ref))
                if frames > 1:
                    self.assertTrue(torch.equal(ctx._decode(got), v._decode(ref)))
            self.assertEqual(ctx.stats, dict(encode_tiles=105, decode_tiles=60))
            # Eight latent frames require the native tail-padding/cropping path.
            tail = ref[:, :, :8]
            self.assertTrue(torch.equal(ctx._decode(tail), v._decode(tail)))
            self.assertEqual(ctx.stats["decode_tiles"], 60)

    def test_uneven_assignment_and_repeated_replay(self):
        import torch
        from runtime.faceswap.parallel_vae import ParallelVAE, _TileGraph

        def graph():
            g = _TileGraph.__new__(_TileGraph)
            g.input, g.output = torch.zeros(1), torch.zeros(1)
            g.graph = SimpleNamespace(
                replay=Mock(side_effect=lambda: g.output.copy_(g.input))
            )
            g.function = torch.neg
            return g

        tiles = [torch.tensor([float(i)]) for i in range(15)]
        for size in (2, 4, 8):
            graphs = [graph() for _ in range(size)]
            ctx = SimpleNamespace(size=size, decoders=[])
            with (
                patch.object(torch.Tensor, "to", lambda t, *a, **kw: t),
                patch.object(torch.cuda, "device", nullcontext),
            ):
                got = ParallelVAE._map(ctx, tiles, graphs)
            self.assertTrue(torch.equal(torch.cat(got), torch.cat(tiles)))
            for i, g in enumerate(graphs):
                self.assertEqual(g.graph.replay.call_count, len(tiles[i::size]))
            with (
                patch.object(torch.Tensor, "to", lambda t, *a, **kw: t),
                patch.object(torch.cuda, "device", nullcontext),
            ):
                for i in range(1, 21):
                    got = ParallelVAE._map(ctx, tiles, graphs, i * len(tiles))
                    self.assertTrue(torch.equal(torch.cat(got), torch.cat(tiles)))
            counts = [g.graph.replay.call_count for g in graphs]
            self.assertLessEqual(max(counts) - min(counts), 1)
            for t in (torch.ones(2), torch.ones(1, dtype=torch.float16)):
                self.assertTrue(torch.equal(graphs[0].run(t), -t))

    def test_two_windows_and_streaming_preserve_temporal_boundaries(self):
        import torch
        from runtime.faceswap.parallel_vae import ParallelVAE

        v = self.vae
        ctx = ParallelVAE.__new__(ParallelVAE)
        ctx.vae, ctx.windows = v, 2
        ctx.stats = dict(encode_tiles=0, decode_tiles=0)
        ctx.encoders, ctx.images, ctx.decoders = [], [], []
        calls = []

        def evaluate(tiles, graphs, offset=0):
            self.assertEqual(offset, sum(calls))
            calls.append(len(tiles))
            if graphs is ctx.decoders:
                return [v.decoder(v.post_quant_conv(x)) for x in tiles]
            return [v.quant_conv(v.encoder(x)) for x in tiles]

        ctx._map = evaluate
        rng = torch.Generator().manual_seed(387)
        with torch.no_grad():
            for frames in (22, 39, 56):
                calls.clear()
                pixels = torch.randn(1, 3, frames, 24, 44, generator=rng)
                ref = v.encode_condition(pixels, video=True)
                with patch.object(v, "_encode", ctx._encode):
                    actual = v.encode_condition(pixels, video=True)
                self.assertTrue(torch.equal(actual, ref))
                self.assertEqual(calls, {22: [30], 39: [30, 15], 56: [30, 30]}[frames])
                calls.clear()
                decoded = v._decode(ref)
                parts = []
                ctx.stream_chunk = parts.append
                self.assertIsNone(ctx._decode(actual))
                self.assertEqual(calls, {22: [15], 39: [30], 56: [30, 15]}[frames])
                self.assertEqual(
                    [x.size(2) for x in parts], [17] * ((frames - 5) // 17) + [5]
                )
                self.assertTrue(torch.equal(torch.cat(parts, dim=2), decoded))
                ctx.stream_chunk = None
                calls.clear()
                self.assertTrue(torch.equal(ctx._decode(actual), decoded))

    def test_split_phases_and_peer_selection(self):
        import torch
        from runtime.faceswap import parallel_vae

        v = deepcopy(self.vae)
        param = SimpleNamespace(device=torch.device("cuda:0"))
        native = v._encode, v._encode_clip, v._decode
        with (
            patch.object(v, "parameters", side_effect=lambda: iter([param])),
            patch.object(torch.cuda, "device_count", return_value=8),
            patch.object(torch.cuda, "device", nullcontext),
            patch.object(torch.cuda, "Stream"),
            patch.object(torch.cuda, "current_stream"),
            patch.object(torch.cuda, "synchronize"),
            patch.object(
                parallel_vae, "_replica", lambda module, rank: deepcopy(module)
            ),
            patch.object(
                parallel_vae, "_TileGraph", side_effect=lambda *args: Mock()
            ) as capture,
        ):
            for width in (None, 3):
                ctx = parallel_vae.ParallelVAE(
                    v, 8, split=True, decode_size=width, windows=2
                )
                ctx.install()
                for frames, size in ((22, 2), (362, 8), (90, 4), (22, 2)):
                    ctx.select_width(frames, (24, 44))
                    ctx.prepare_encode()
                    self.assertFalse(ctx.decoders)
                    self.assertEqual(len(ctx.images), size)
                    self.assertEqual(v._encode, ctx._encode)
                    self.assertEqual(v._decode, native[2])
                    self.assertTrue(all(len(m) == 1 for m in ctx._models))
                    count = capture.call_count
                    ctx.prepare_encode()
                    full = ctx.encoders
                    with (
                        self.assertRaisesRegex(ValueError, "cancelled"),
                        ctx.peer_only(),
                    ):
                        self.assertEqual(ctx.encoders, full[1:])
                        raise ValueError("cancelled")
                    self.assertEqual(len(full), size)
                    self.assertIs(ctx.encoders, full)
                    self.assertEqual(capture.call_count, count)
                    ctx.close()
                    self.assertFalse(
                        ctx.encoders or ctx.decoders or ctx.images or ctx._models
                    )
                    self.assertEqual((v._encode, v._encode_clip, v._decode), native)
                    ctx.restore_decoder()
                    self.assertFalse(ctx.encoders or ctx.images)
                    self.assertEqual(len(ctx.decoders), width or size)
                    self.assertTrue(all(m[0] is None for m in ctx._models))
                    self.assertEqual(capture.call_count - count, width or size)
                ctx.close()

    def test_streamed_chunks_audio_and_error_cleanup(self):
        import threading

        import torch
        from runtime.faceswap import stream_media

        media = SimpleNamespace(
            vae=self.vae, decoders=[1, 2], stream_chunk=None, stats={}
        )
        runner = SimpleNamespace(
            parallel_vae=media,
            input_info=SimpleNamespace(
                save_result_path="x.mp4", return_result_tensor=False
            ),
            config={"video_codec_options": {"crf": "12"}},
            request_num_frames=90,
            audio_vae=SimpleNamespace(sampling_rate=24000),
        )
        frames = torch.rand(
            (1, 3, 90, 8, 8), generator=torch.Generator().manual_seed(5)
        )
        waveform = torch.ones(1, 2, 128)
        events = []

        def stage(frame, stream):
            event = Mock()
            events.append(event)
            return frame, event

        def decoder(pixels, audio):
            for chunk in pixels.split(17, dim=2):
                media.stream_chunk(chunk)
            return None, audio

        def writer(*, video, audio, video_codec_options, **kwargs):
            chunks = []
            for i, chunk in enumerate(video):
                events[i].synchronize.assert_called_once()
                chunks.append(chunk)
            self.assertEqual(video_codec_options, {"crf": "12"})
            self.assertTrue(
                torch.equal(torch.cat(chunks), stream_media._uint8(self.vae, frames))
            )
            self.assertTrue(torch.equal(audio.waveform, waveform[0]))

        workers = []

        def consume(**kwargs):
            workers.append(threading.current_thread())
            return list(kwargs["video"])

        with (
            patch.object(torch.cuda, "Stream") as stream,
            patch.object(stream_media, "_stage", stage),
            patch(
                "lightx2v.utils.ltx2_media_io.encode_video", side_effect=writer
            ) as encode,
        ):
            stream_media.run_decoder(runner, decoder, frames, waveform)
            self.assertEqual(media.stats["streamed_frames"], 90)
            self.assertIsNone(media.stream_chunk)
            encode.side_effect = OSError("no space")
            with self.assertRaisesRegex(OSError, "no space"):
                stream_media.run_decoder(runner, decoder, frames, waveform)
            self.assertIsNone(media.stream_chunk)
            encode.side_effect = consume
            with self.assertRaisesRegex(RuntimeError, "Streamed 17"):
                stream_media.run_decoder(runner, decoder, frames[:, :, :17], waveform)
            self.assertIsNone(media.stream_chunk)
            stream.return_value.synchronize.side_effect = RuntimeError("cleanup failed")
            for error in (InterruptedError, torch.cuda.OutOfMemoryError):

                def fail_after_first_chunk(video, audio):
                    media.stream_chunk(video[:, :, :17])
                    raise error("initial decoder error")

                with self.assertRaisesRegex(error, "initial decoder error"):
                    stream_media.run_decoder(
                        runner, fail_after_first_chunk, frames, waveform
                    )
                self.assertIsNone(media.stream_chunk)
            self.assertEqual(len(workers), 3)
            self.assertFalse(any(t.is_alive() for t in workers))
            self.assertEqual(media.stats["streamed_frames"], 90)
            runner.input_info.return_result_tensor = True
            self.assertEqual(
                stream_media.run_decoder(
                    runner, lambda *args: "tensor", frames, waveform
                ),
                "tensor",
            )
            self.assertEqual(encode.call_count, 5)

    def test_close_and_reinstall_between_stages(self):
        import torch
        from runtime.faceswap import parallel_vae

        v = deepcopy(self.vae)
        native = v._encode_clip, v._decode
        param = SimpleNamespace(device=torch.device("cuda:0"))
        with (
            patch.object(v, "parameters", return_value=iter([param])),
            patch.object(torch.cuda, "device_count", return_value=2),
            patch.object(torch.cuda, "device", nullcontext),
            patch.object(torch.cuda, "Stream"),
            patch.object(torch.cuda, "current_stream"),
            patch.object(torch.cuda, "synchronize"),
            patch.object(
                parallel_vae, "_replica", lambda module, rank: deepcopy(module)
            ),
            patch.object(parallel_vae, "_TileGraph") as capture,
        ):
            ctx = parallel_vae.ParallelVAE(v, 2)
            # If capture fails partway, the native methods must still work.
            first = Mock()
            capture.side_effect = [first, RuntimeError("capture failed")]
            with self.assertRaisesRegex(RuntimeError, "capture failed"):
                ctx.install()
            self.assertEqual((v._encode_clip, v._decode), native)
            ctx.close()
            first.graph.reset.assert_called_once()

            capture.side_effect = lambda *args: Mock()
            for _ in range(2):
                ctx.install()
                self.assertEqual(v._encode_clip, ctx._encode_clip)
                self.assertEqual(v._decode, ctx._decode)
                with self.assertRaisesRegex(RuntimeError, "already installed"):
                    ctx.install()
                tiles = ctx.encoders + ctx.images + ctx.decoders
                self.assertEqual(len(tiles), 6)
                ctx.close()
                ctx.close()
                self.assertEqual((v._encode_clip, v._decode), native)
                self.assertFalse(ctx.encoders or ctx.images or ctx.decoders)
                for tile in tiles:
                    tile.graph.reset.assert_called_once()

    def test_adaptive_resize_reuses_prefix_and_rolls_back(self):
        import torch
        from runtime.faceswap import parallel_vae

        v = deepcopy(self.vae)
        param = SimpleNamespace(device=torch.device("cuda:0"))
        with (
            patch.object(v, "parameters", return_value=iter([param])),
            patch.object(torch.cuda, "device_count", return_value=4),
            patch.object(torch.cuda, "device", nullcontext),
            patch.object(torch.cuda, "Stream") as stream,
            patch.object(torch.cuda, "current_stream"),
            patch.object(torch.cuda, "synchronize"),
            patch.object(
                parallel_vae, "_replica", lambda module, rank: deepcopy(module)
            ),
            patch.object(
                parallel_vae, "_TileGraph", side_effect=lambda *args: Mock()
            ) as capture,
        ):
            ctx = parallel_vae.ParallelVAE(v, 4)
            ctx.install()
            # This miniature VAE has the same 3 x 5 tile layout as 576 x 1024.
            shape = (24, 44)
            prefix, dropped = ctx.encoders[:2], ctx.encoders[2:]
            ctx.select_width(22, shape)
            self.assertEqual(ctx.encoders, prefix)
            for tile in dropped:
                tile.graph.reset.assert_called_once()
            ctx.select_width(73, shape)
            self.assertEqual(capture.call_count, 12)
            self.assertEqual(ctx.stats["devices"], 2)
            capture.side_effect = [Mock(), RuntimeError("no memory")]
            with self.assertRaisesRegex(RuntimeError, "no memory"):
                ctx.select_width(362, shape)
            self.assertEqual(ctx.encoders, prefix)
            self.assertEqual(len(ctx._models), 2)
            self.assertEqual(ctx.size, 2)
            capture.side_effect = lambda *args: Mock()
            ctx.select_width(362, shape)
            self.assertEqual(ctx.encoders[:2], prefix)
            self.assertEqual(len(ctx._models), 4)
            self.assertEqual(ctx.stats["devices"], 4)
            self.assertEqual([len(m) for m in ctx._models], [2, 2, 1, 1])
            self.assertEqual(len(ctx.images), 4)
            self.assertEqual(len(ctx.decoders), 2)
            ctx.close()
            ctx.install()
            self.assertEqual(len(ctx.decoders), 4)
            self.assertEqual(stream.call_count, 4)
            self.assertEqual([len(m) for m in ctx._models], [2] * 4)
            ctx.select_width(22, shape)
            self.assertEqual(ctx.size, 2)
            with self.assertRaises(ValueError):
                ctx.resize(5)
            ctx.close()

    def test_auto_sizing_uses_bucket_and_tile_grid(self):
        from runtime.faceswap.parallel_vae import ParallelVAE

        worker = ParallelVAE.__new__(ParallelVAE)
        worker.vae, worker.capacity, worker.resize = self.vae, 8, Mock()
        for frames, width in ((22, 2), (73, 2), (90, 4), (243, 4), (260, 8), (362, 8)):
            worker.select_width(frames, (24, 44))
            worker.resize.assert_called_with(width)
        worker.select_width(362, (12, 12))
        worker.resize.assert_called_with(2)

    def test_broadcast_joins_each_round_including_partial_round(self):
        import torch
        from runtime.faceswap import parallel_vae

        pending, sends = set(), []

        def copy(src, dst):
            self.assertNotIn(src, pending)
            pending.update((src, dst))
            sends.append((src, dst))
            return dst

        def stream(rank):
            return SimpleNamespace(synchronize=lambda: pending.remove(rank))

        with (
            patch.object(torch.cuda, "device", nullcontext),
            patch.object(torch.cuda, "current_stream", stream),
            patch.object(parallel_vae, "_replica", copy),
        ):
            models = [0]
            parallel_vae._broadcast(models, 7)
        self.assertEqual(models, list(range(7)))
        self.assertEqual(sends, [(0, 1), (0, 2), (1, 3), (0, 4), (1, 5), (2, 6)])
        self.assertFalse(pending)

    def test_discarded_peers_release_fused_modules_without_collect(self):
        import torch
        from runtime.faceswap import parallel_vae

        v = deepcopy(self.vae)
        v.encoder.forward = MethodType(type(v.encoder).forward, v.encoder)
        v.decoder._run_block = MethodType(type(v.decoder)._run_block, v.decoder)
        param = SimpleNamespace(device=torch.device("cuda:0"))

        def copy(tensor, rank, *, non_blocking):
            self.assertTrue(non_blocking)
            return tensor.clone()

        def capture(function, *_):
            return SimpleNamespace(
                function=function, input=torch.empty(1), graph=Mock()
            )

        with (
            patch.object(v, "parameters", side_effect=lambda: iter([param])),
            patch.object(torch.Tensor, "to", copy),
            patch.object(torch.cuda, "device_count", return_value=4),
            patch.object(torch.cuda, "device", nullcontext),
            patch.object(torch.cuda, "Stream"),
            patch.object(torch.cuda, "current_stream"),
            patch.object(torch.cuda, "synchronize"),
            patch.object(parallel_vae, "_TileGraph", capture),
        ):
            ctx = parallel_vae.ParallelVAE(v, 4)
            ctx.install()
            enc = weakref.ref(ctx.encoders[-1].function[0])
            dec = weakref.ref(ctx.decoders[-1].function[1])
            self.assertIs(enc().forward.__self__, enc())
            self.assertIs(dec()._run_block.__self__, dec())
            ctx.close()
            self.assertIsNone(enc())
            self.assertIsNone(dec())

            # Inspect real ModuleList deepcopy, including the empty encoder
            # slot of a decoder-only replica and its bound fused hooks.
            ctx = parallel_vae.ParallelVAE(v, 2, split=True, decode_size=4)
            ctx.install()
            warm = [weakref.ref(t.function[1]) for t in ctx.decoders[1:]]
            ctx.prepare_encode()
            self.assertTrue(all(r() is None for r in warm))
            self.assertEqual(len(ctx.encoders), 2)
            enc = weakref.ref(ctx.encoders[1].function[0])
            ctx.close()
            self.assertIsNone(enc())
            ctx.restore_decoder()
            graph = ctx.decoders[-1].graph
            dec = weakref.ref(ctx.decoders[-1].function[1])
            self.assertIs(dec()._run_block.__self__, dec())
            self.assertIsNone(ctx._models[-1][0])
            ctx.prepare_encode()
            graph.reset.assert_called_once()
            self.assertIsNone(dec())
            ctx.close()
            first = Mock()
            with (
                patch.object(
                    parallel_vae,
                    "_TileGraph",
                    side_effect=[first, torch.cuda.OutOfMemoryError("capture")],
                ),
                self.assertRaisesRegex(torch.cuda.OutOfMemoryError, "capture"),
            ):
                ctx.restore_decoder()
            first.graph.reset.assert_called_once()
            self.assertFalse(ctx.encoders or ctx.decoders or ctx._models)
            ctx.select_width(22, (24, 44))
            ctx.prepare_encode()
            self.assertEqual(len(ctx.encoders), 2)
            ctx.close()
            self.assertIs(vars(v.encoder)["forward"].__self__, v.encoder)
            self.assertIs(vars(v.decoder)["_run_block"].__self__, v.decoder)

    def test_phase_switch_and_per_request_counters(self):
        import torch
        from runtime.faceswap.pipeline import FaceSwapEngine

        with patch("lightx2v_platform.check_ai_device"):
            from runtime.faceswap.runner import FaceSwapRunner

        stats = dict(devices=2, encode_tiles=99, decode_tiles=99)
        order = []
        media = SimpleNamespace(
            stats=stats,
            close=lambda: order.append("release"),
            install=lambda: order.append("restore"),
        )

        def denoise(runner, *_):
            order.append("dit")
            runner.denoise_stats = {"profile": "exact"}
            return "latent"

        runner = SimpleNamespace(
            reference=False,
            conditioner_hit=False,
            parallel_vae=media,
            parallel_dit=SimpleNamespace(denoise=denoise),
            execution_stats=dict(vae_tiles=stats),
        )
        engine = object.__new__(FaceSwapEngine)
        engine.reference = False
        engine.execution = {"exact_only": True}
        engine.runner = runner

        def infer(row, *_):
            stats["encode_tiles"] += row["encode"]
            self.assertEqual(FaceSwapRunner.run_segment(runner), "latent")
            stats["decode_tiles"] += 15

        engine._infer = infer
        jobs = [
            SimpleNamespace(
                row={"encode": n},
                request=SimpleNamespace(
                    denoise_profile=None, faster_steps=None, seed=42
                ),
                metrics={"cold": False},
            )
            for n in (45, 0)
        ]
        with (
            patch.object(torch.cuda, "synchronize"),
            patch.object(torch.cuda, "empty_cache"),
            patch("gc.collect"),
        ):
            for job in jobs:
                engine.infer(job, lambda *_: None)
                self.assertIn("vae_release_s", job.metrics["denoise"])
                self.assertIn("vae_restore_s", job.metrics["denoise"])
        self.assertEqual(order, ["release", "dit", "restore"] * 2)
        for job in jobs:
            self.assertEqual(
                job.metrics["execution"]["vae_tiles"],
                dict(devices=2, encode_tiles=job.row["encode"], decode_tiles=15),
            )
