"""Wan2.1 VSR contracts: temporal boundaries, bridge, routing and failure cleanup."""

import asyncio
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.multimodal_gen.configs.pipeline_configs.wan21_vsr import (
    Wan21VSRPipelineConfig,
)
from sglang.multimodal_gen.configs.sample.wan21_vsr import Wan21VSRSamplingParams
from sglang.multimodal_gen.runtime.wan21_vsr import sr_cond as c
from sglang.multimodal_gen.runtime.wan21_vsr.cli import collect_jobs
from sglang.multimodal_gen.runtime.wan21_vsr.control import (
    request_control,
    run_process,
)
from sglang.multimodal_gen.runtime.wan21_vsr.config import build_model_args
from sglang.multimodal_gen.runtime.wan21_vsr.stream_vae import (
    StreamingVAE,
    _ramp,
    _spans,
)


@pytest.mark.parametrize("frames", [1, 2, 10, 32, 33, 34, 61, 62, 121])
def test_windows_cover_exactly_real_frames(frames):
    n = c.stream_latents(frames)
    plan = c.plan_windows(n, 9, 2, 0)
    write = c.window_write_frames(plan, frames, 9)
    assert [f for lo, hi in write for f in range(lo, hi)] == list(range(frames))
    ranges = c.window_new_latents(plan, n, 9)
    assert [j for lo, hi in ranges for j in range(lo, hi)] == list(range(n))
    assert all(prefix == 2 for _, prefix in plan[1:])


@pytest.mark.parametrize(
    "requested,dual,decode,cancel,expected_forwards",
    [(False, False, "decode", False, 6), (True, False, "decode", False, 5),
     (True, True, "decode", False, 6), (True, False, "none", False, 6),
     (True, False, "decode", True, 5)],
)
def test_tail_velocity_reuse(tmp_path, monkeypatch, requested, dual, decode, cancel, expected_forwards):
    from sglang.multimodal_gen.runtime.wan21_vsr.session import RequestState, WindowState

    monkeypatch.setenv("SGLANG_WAN21_VSR_TAIL_REUSE_V2", str(int(requested)))
    grid = [1.0, 0.5, 0.25, 0.0]
    velocity_taps, updates = [], []
    lq = torch.ones(1, 1, 4, 1, 1)

    def emit(name, value):
        assert name == "velocity"
        velocity_taps.append(value.flatten()[0].item())

    def forward(**kwargs):
        # Emulate the trace installed on the real model's forward.
        v = torch.full_like(lq, float(dit.call_count))
        emit("velocity", v)
        return (v,)

    dit = Mock(side_effect=forward)
    engine = SimpleNamespace(device="cpu", vae_device="cuda:1" if dual else "cpu", dtype=torch.float32,
                             dit=dit, steps=[(b, bn, torch.tensor([b])) for b, bn in zip(grid, grid[1:])])
    state = RequestState(engine, SimpleNamespace(profile=False), tmp_path / "out.mp4",
                         lambda: None, updates.append, trace=SimpleNamespace(emit=emit))
    state.sync = time.monotonic
    state.plan = [(0, 0), (2, 2)]
    state.args = SimpleNamespace(seed=42, bridge_sigma0=0.6, prefix_in_x=True, prefix_timestep_zero=True,
                                 n_prefix_latents=2, vae_stream_tiling=decode, sampler="euler")

    def check_cancel():
        if cancel and updates and updates[-1]["completed_steps"] == 5:
            raise TimeoutError("cancel before third interval")

    state.check = check_cancel
    for index, (start, prefix) in enumerate(state.plan):
        state.window_index = index
        state.window = w = WindowState(index, start, start + 4, prefix, lq, lq * 7, lq * 0, lq)
        if index == 1 and cancel:
            with pytest.raises(TimeoutError, match="before third interval"):
                state.denoise()
            assert w.latents is None and state.completed_steps == 5
            break
        state.denoise()
        assert len(w.step_seconds) == 3
        first = index * 3 + 1
        velocities = [first, first + 1, first + (1 if index == 1 and expected_forwards == 5 else 2)]
        assert velocity_taps[-3:] == velocities
        expected = c.bridge_start(lq, w.noise, 0.6)
        for (b, bn), v in zip(zip(grid, grid[1:]), velocities):
            expected = expected + v * (0.6 * (bn - b))
        expected[:, :, :prefix] = w.y[:, :, :prefix]
        torch.testing.assert_close(w.latents, expected, rtol=0, atol=1e-6)
    assert dit.call_count == state.dit_forwards == expected_forwards
    assert len(velocity_taps) == state.completed_steps == (5 if cancel else 6)
    assert updates[-1]["completed_steps"] == state.completed_steps
    assert updates[-1]["total_steps"] == 6


def test_legacy_pipeline_trace_argument(tmp_path, monkeypatch):
    from sglang.multimodal_gen.runtime.wan21_vsr import session
    from sglang.multimodal_gen.runtime.wan21_vsr.trace import install

    # Use separate classes so hook installation stays local to this test.
    model = SimpleNamespace(**vars(session.m))
    for name in ("WanTransformer3DModel", "StreamingVAE", "VideoWriterFfmpeg"):
        setattr(model, name, type(name, (getattr(model, name),), {}))
    monkeypatch.setattr(session, "m", model)
    monkeypatch.delattr(model, "_wan21_alignment_trace", raising=False)
    engine = SimpleNamespace(device="cpu", vae_device="cpu", steps=[1, 2, 3])
    inputs = (engine, None, tmp_path / "out.mp4", lambda: None, lambda _: None)
    state = session.RequestState(*inputs, trace_enabled=True)
    state.args = SimpleNamespace(vae_stream_tiling="decode", sampler="euler")
    assert state.trace_enabled and state.tail_reuse_v2_blocked() == "missing_velocity_trace"

    installed = install(model, tmp_path)
    traced = session.RequestState(*inputs, trace_enabled=True)
    traced.args = state.args
    assert traced.trace is installed and traced.tail_reuse_v2_blocked() is None
    untraced = session.RequestState(*inputs, trace_enabled=False)
    assert not untraced.trace_enabled and untraced.trace is None
    explicit = Mock()
    current = session.RequestState(*inputs, trace=explicit)
    assert current.trace_enabled and current.trace is explicit


def test_sequential_reader_lookback_and_early_eof(monkeypatch):
    from io import BytesIO
    from sglang.multimodal_gen.runtime.wan21_vsr.video_io_ffmpeg import SequentialReader

    # Six real RGB frames, with two more declared by the container.
    data = BytesIO(bytes(v for v in range(6) for _ in range(3)))
    meta = dict(path="sample", num_frame=8, fps=24, width=1, height=1)
    reader = SequentialReader(meta, lookback=4, pad_tail=2)
    monkeypatch.setattr(reader, "_start", lambda: None)
    monkeypatch.setattr(reader, "_read_exact", data.read)
    reader.read_range(0, 3)[:] = 255
    assert reader.read_range(2, 5)[:, 0, 0, 0].tolist() == [2, 3, 4]
    assert reader.read_range(4, 8)[:, 0, 0, 0].tolist() == [4, 5, 5, 5]
    assert reader.decoded == 6
    assert reader.read_range(4, 6)[:, 0, 0, 0].tolist() == [4, 5]
    with pytest.raises(RuntimeError, match="cannot rewind"):
        reader.read_range(3, 4)


def test_full_video_geometry_and_tiling():
    from sglang.multimodal_gen.runtime.wan21_vsr.model import (
        parse_args,
        parse_buckets,
        pick_bucket,
    )

    args = parse_args(
        [
            "--lora_dir",
            "unused",
            "--input",
            "unused",
            "--output",
            "unused",
            "--res_bucket",
            "2k",
        ]
    )
    assert pick_bucket(496, 864, parse_buckets(args)) == ((1440, 2508), (1440, 2560))
    assert c.plan_windows(31, 9, 2, 0) == [(0, 0), (7, 2), (14, 2), (21, 2), (28, 2)]
    assert c.window_write_frames(c.plan_windows(31, 9, 2, 0), 121, 9) == [
        (0, 33),
        (33, 61),
        (61, 89),
        (89, 117),
        (117, 121),
    ]
    assert _spans(180, 120, 104) == [0, 60]
    assert _spans(320, 120, 104) == [0, 100, 200]


@pytest.mark.parametrize("h,w", [(5, 5), (2, 7)])
@pytest.mark.parametrize("mode", ["none", "blend"])
def test_streaming_decode_reuses_exact_blend_across_windows(monkeypatch, h, w, mode):
    monkeypatch.setenv("SGLANG_WAN21_VSR_DECODE_OPT", mode)
    def decoder(z, **kwargs):
        # Give overlapping tiles distinct values for the same output location.
        values = z + z[..., :1, :1]
        return values.repeat_interleave(8, -2).repeat_interleave(8, -1)

    vae = SimpleNamespace(
        config=SimpleNamespace(patch_size=None, latents_mean=[0], latents_std=[1]),
        _cached_conv_counts={"encoder": 0, "decoder": 0},
        device=torch.device("cpu"),
        dtype=torch.float32,
        post_quant_conv=torch.nn.Identity(),
        decoder=decoder,
    )
    stream = StreamingVAE(vae, tile_decode=True, tile=24, overlap=8)
    rows, cols = _spans(h, 3, 2), _spans(w, 3, 2)
    wr = _ramp([r * 8 for r in rows], 24, h * 8, "cpu")
    wc = _ramp([c * 8 for c in cols], 24, w * 8, "cpu")
    for window in range(2):
        z = torch.linspace(-0.8, 0.9, h * w).reshape(1, 1, 1, h, w) + window / 9
        out = torch.zeros(1, 1, 1, h * 8, w * 8)
        sum_weights = torch.zeros(h * 8, w * 8)
        for i, r in enumerate(rows):
            for j, c in enumerate(cols):
                wt = wr[i][:, None] * wc[j][None, :]
                part = decoder(z[..., r : r + 3, c : c + 3])
                row = slice(r * 8, r * 8 + wt.shape[0])
                col = slice(c * 8, c * 8 + wt.shape[1])
                out[..., row, col] += part * wt
                sum_weights[row, col] += wt
        expected = (out / sum_weights).clamp(-1, 1)
        actual = stream.decode(z)
        assert torch.equal(actual, expected)
        assert (stream._decode_grid is not None) == (mode == "blend")
        if window == 0:
            first_grid = stream._decode_grid
        else:
            assert stream._decode_grid is first_grid
    stream.reset()
    assert stream._decode_grid is None


@pytest.mark.parametrize("first_frames", [1, 5])
@pytest.mark.parametrize("strided", [True, False])
def test_streaming_encode_returns_exact_posterior_mode(first_frames, strided):
    from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution

    def encoder(x, **kwargs):
        result = x[:, :, -1:]
        return result.transpose(-1, -2) if strided else result.contiguous()

    vae = SimpleNamespace(
        config=SimpleNamespace(patch_size=None, latents_mean=[0.25], latents_std=[1.25]),
        _cached_conv_counts={"encoder": 0, "decoder": 0},
        device=torch.device("cpu"), dtype=torch.bfloat16, encoder=encoder,
        quant_conv=lambda x: torch.cat((x * 2, -x), dim=1),
    )
    stream = StreamingVAE(vae, optimize_encode=True)
    for index, n in enumerate([first_frames, 4]):
        frames = torch.arange(n * 6, dtype=vae.dtype).reshape(1, 1, n, 2, 3)
        groups = [frames[:, :, :1], *frames[:, :, 1:].split(4, 2)] if index == 0 else [frames]
        encoded = torch.cat([encoder(g) for g in groups if g.shape[2]], dim=2)
        expected = DiagonalGaussianDistribution(vae.quant_conv(encoded)).mode()
        assert torch.equal(stream.encode(frames, vae.dtype), (expected - 0.25) / 1.25)


def test_bridge_and_prefix_contract():
    lq = torch.full((1, 16, 9, 2, 2), 0.25, dtype=torch.bfloat16)
    hist = torch.full((1, 16, 2, 2, 2), 0.75, dtype=torch.bfloat16)
    y = c.build_condition_latents(hist, lq, 2)
    mask = c.build_cond_mask(1, 9, 2, 2, 2, "cpu", torch.bfloat16)
    assert torch.equal(y[:, :, :2], hist)
    assert (mask[:, :, :2] == 1).all() and (mask[:, :, 2:] == 0).all()
    x = c.bridge_start(lq.float(), torch.ones_like(lq, dtype=torch.float32), 0.6)
    assert torch.equal(x, 0.4 * lq.float() + 0.6)
    v = torch.full_like(lq, 0.5)
    updated = c.bridge_step(x, v, 1.0, 0.5, 0.6, "euler", lq, None)
    assert torch.equal(updated, x + v.float() * (-0.3))
    ts = c.per_frame_timestep(torch.tensor([600.0]), 1, 9, 2)
    assert ts.tolist() == [[0, 0, 600, 600, 600, 600, 600, 600, 600]]
    assert c.build_model_input(x.to(lq.dtype), mask, y).shape == (1, 36, 9, 2, 2)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_inference_steps": 1},
        {"guidance_scale": 5},
        {"enable_upscaling": True},
        {"enable_teacache": True},
        {"prompt": "changed"},
        {"image_path": "reference.png"},
        {"target_size": "3x3"},
        {"scale": float("nan")},
        {"target_size": "320x576", "scale": 2},
        {"max_frames": 0},
        {"output_format": "gif"},
    ],
)
def test_unsupported_parameters_fail(kwargs):
    with pytest.raises(ValueError):
        Wan21VSRSamplingParams(video_input_path="input.mp4", **kwargs).validate_vsr()


def test_directory_collision_and_relative_paths(tmp_path):
    src = tmp_path / "source"
    (src / "nested").mkdir(parents=True)
    (src / "nested/a.mp4").touch()
    output = tmp_path / "output"
    assert collect_jobs(src, output) == [
        (src / "nested/a.mp4", output / "nested/a.mp4")
    ]
    (src / "nested/a.mov").touch()
    assert {dst.name for _, dst in collect_jobs(src, output)} == {"a.mov", "a.mp4"}
    with pytest.raises(ValueError, match="collision"):
        collect_jobs(src, output, "mp4")


def test_missing_model_fails_before_load(tmp_path):
    with pytest.raises(ValueError, match="requires"):
        build_model_args(str(tmp_path), Wan21VSRPipelineConfig())


def test_remux_wait_is_interruptible():
    deadline = time.monotonic() + 0.1

    def check():
        if time.monotonic() > deadline:
            raise TimeoutError("cancelled")

    started = time.monotonic()
    with request_control(check), pytest.raises(TimeoutError, match="cancelled"):
        run_process([sys.executable, "-c", "import time; time.sleep(30)"])
    assert time.monotonic() - started < 2


@pytest.mark.parametrize("cache_offload", [False, True])
def test_next_window_prepares_before_previous_write_progress(tmp_path, cache_offload):
    from sglang.multimodal_gen.runtime.wan21_vsr.session import RequestState
    from sglang.multimodal_gen.runtime.wan21_vsr.window_writer import WindowWriter

    entered, release = threading.Event(), threading.Event()
    updates = []
    writer = SimpleNamespace(frames_written=0)

    def write(frame):
        entered.set()
        assert release.wait(5)
        writer.frames_written += 1

    writer.write = write
    state = RequestState(Mock(), None, tmp_path / "out.mp4", lambda: None, updates.append)
    state.window_writer = WindowWriter(writer, state.check)
    state.writer = writer
    state.started = time.monotonic()
    state.sync = time.monotonic
    state.plan = [(0, 0), (7, 2)]
    state.n_lat = 9
    state.completed_steps = 3
    state.pending_output = {"window": 0, "elapsed": 0}
    first_window = state.pending_output
    state.lq_stream = Mock(offload_cache=cache_offload)
    # Stop at the first model operation once the condition stage reports progress.
    terminal_action = state.lq_stream.reset if cache_offload else state.lq_stream.park
    terminal_action.side_effect = RuntimeError("condition model reached")
    try:
        state.window_writer.submit(range(33))
        assert entered.wait(5)
        state.begin_window(1)
        state.lq_stream.load.assert_called_once()
        assert state.frames_written == 0
        assert updates == []
        release.set()
        with pytest.raises(RuntimeError, match="condition model reached"):
            state.condition()
        terminal_action.assert_called_once_with()
        if cache_offload:
            state.lq_stream.park.assert_not_called()
        assert [
            (u["stage"], u["current_window"], u["frames_written"]) for u in updates
        ] == [("window_done", 1, 33), ("condition", 2, 33)]
        assert first_window["frames_written"] == 33
        assert 0 <= state.first_write_seconds <= first_window["elapsed"]
    finally:
        release.set()
        state.window_writer.shutdown()


def test_http_schema_keeps_old_and_new_fields_separate():
    from sglang.multimodal_gen.runtime.entrypoints.openai.wan21_vsr_api import (
        Wan21VideoRestorationRequest as Request,
    )

    req = Request.model_validate(
        {"taskId": "job", "video_input_path": "a.mp4", "target_resolution": "320x576"}
    )
    assert req.target_size == "320x576" and req.task_id == "job"
    for payload in (
        {"tile_h": 320},
        {"sampler": "renoise"},
        {"vae_stream_tiling": "decode"},
        {"target_resolution": "320x576", "target_size": "640x1152"},
    ):
        with pytest.raises(ValueError):
            Request.model_validate({"video_input_path": "a.mp4", **payload})


def test_pipeline_orchestrates_windows_and_cleans_failure():
    from sglang.multimodal_gen.runtime.pipelines.wan21_vsr_pipeline import (
        Wan21VSRPipeline,
    )
    from contextlib import nullcontext

    pipeline = Wan21VSRPipeline.__new__(Wan21VSRPipeline)
    pipeline.engine = SimpleNamespace(device="cpu", prompt_embeds=None)
    pipeline.trace = Mock()
    pipeline.request_lock = threading.Lock()
    pipeline._stages = [
        "prepare",
        "read",
        "encode",
        "condition",
        "denoise",
        "decode",
        "write",
        "finalize",
    ]
    calls = []

    def execute(stages, batch, args):
        calls.append(stages)
        if len(calls) == 6:
            raise RuntimeError("injected OOM")
        return batch

    pipeline.executor = SimpleNamespace(
        profile_execution=lambda *a, **k: nullcontext(), execute=execute
    )
    batch = SimpleNamespace(
        sampling_params=Wan21VSRSamplingParams(
            video_input_path="a.mp4", output_path="out.mp4"
        ),
        extra={},
    )
    state = Mock(plan=[(0, 0), (7, 2)], offline_group_size=0)
    state.begin_window.side_effect = [range(2), range(2, 3)]
    with patch(
        "sglang.multimodal_gen.runtime.wan21_vsr.session.RequestState",
        return_value=state,
    ) as create_state:
        with pytest.raises(RuntimeError, match="injected OOM"):
            pipeline.forward(batch, None)
    assert create_state.call_args.kwargs["trace"] is pipeline.trace
    assert calls == [
        ["prepare"],
        ["read", "encode"],
        ["read", "encode"],
        ["condition", "denoise", "decode", "write"],
        ["read", "encode"],
        ["condition", "denoise", "decode", "write"],
    ]
    state.close.assert_called_once()
    assert not pipeline.request_lock.locked()
    assert "wan21_state" not in batch.extra


def test_http_admission_failures_and_next_request(monkeypatch, tmp_path):
    import httpx
    from fastapi import FastAPI
    from sglang.multimodal_gen.runtime.entrypoints.openai import (
        vsr_api,
        wan21_vsr_api as api,
        video_api,
    )
    from sglang.multimodal_gen.runtime.entrypoints.openai.stores import AsyncDictStore

    store = AsyncDictStore()
    server = SimpleNamespace(
        pipeline_config=Wan21VSRPipelineConfig(), output_path=str(tmp_path)
    )
    for module in (api, video_api):
        monkeypatch.setattr(module, "VIDEO_STORE", store)
    monkeypatch.setattr(vsr_api, "get_global_server_args", lambda: server)
    monkeypatch.setattr(api, "_ADMISSION", asyncio.Semaphore(1))
    monkeypatch.setattr(api, "prepare_request", lambda **kw: kw["sampling_params"])
    monkeypatch.setattr(
        api.Wan21VSRSamplingParams,
        "from_user_kwargs",
        lambda server, **kw: SimpleNamespace(**kw),
    )
    source = tmp_path / "input.webm"
    source.write_bytes(b"test input bytes")
    app = FastAPI()
    app.include_router(vsr_api.router)
    app.include_router(video_api.router)

    async def scenario():
        entered, release = asyncio.Event(), asyncio.Event()

        async def dispatch(job_id, params, **kwargs):
            expected_ext = "mp4" if job_id == "after" else "webm"
            assert params.output_file_name == f"{job_id}.{expected_ext}"
            assert params.output_format == ("mp4" if job_id == "after" else "source")
            entered.set()
            await release.wait()
            await store.update_fields(job_id, {"status": "completed", "progress": 100})

        monkeypatch.setattr(api, "_dispatch_job_async", dispatch)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:

            async def submit(job, path, **options):
                return (
                    await client.post(
                        "/v1/videos/restorations",
                        json={"taskId": job, "video_input_path": str(path), **options},
                    )
                ).json()

            async def settle(job):
                for _ in range(200):
                    record = await store.get(job)
                    if (
                        record["status"] in ("failed", "completed")
                        and not api._ADMISSION.locked()
                    ):
                        return record
                    await asyncio.sleep(0.01)
                raise AssertionError("job did not finish")

            assert (await submit("missing", tmp_path / "missing"))["code"] == 0
            assert (await settle("missing"))["status"] == "failed"
            assert (await submit("first", source))["code"] == 0
            await asyncio.wait_for(entered.wait(), 2)
            assert (await submit("busy", source))["code"] == 2
            assert api._ADMISSION.locked()
            from sglang.multimodal_gen.runtime.videoedit.progress import (
                write_videoedit_progress,
            )

            running = await store.get("first")
            write_videoedit_progress(
                running["progress_path"],
                {"progress": 37, "stage": "denoise", "current_window": 2},
            )
            progress = (await client.get("/v1/videos/first/progress")).json()
            assert progress["status"] == "running" and progress["progress"] == 37
            assert "stage" not in progress and "restoration" not in progress
            release.set()
            record = await settle("first")
            assert record["model"] == "wan21-vsr-14b"
            assert record["restoration"]["decode_mode"] == "none"
            await store.update_fields("first", {"file_path": str(source)})
            content = await client.get("/v1/videos/first/content")
            assert content.headers["content-type"] == "video/webm"
            assert record["input_sha256"]
            response = (await client.get("/v1/videos/first")).json()
            assert response["status"] == "completed"
            assert response["progress"] == 100
            assert "input_sha256" not in response
            assert "restoration" not in response
            progress = (await client.get("/v1/videos/first/progress")).json()
            assert progress["progress"] == 100
            assert "restoration" not in progress
            assert (await submit("first", source))["code"] == 1
            assert not api._ADMISSION.locked()
            assert (await submit("after", source, output_format="mp4"))["code"] == 0
            assert (await settle("after"))["status"] == "completed"

            async def download(url, target, check):
                assert target.suffix == ".webm"
                target.write_bytes(source.read_bytes())

            monkeypatch.setattr(api, "_download", download)
            response = await client.post(
                "/v1/videos/restorations",
                json={"taskId": "remote", "videoUrl": "https://example.test/clip.webm?sig=123"},
            )
            assert response.json()["code"] == 0
            assert (await settle("remote"))["status"] == "completed"

    asyncio.run(scenario())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("prefetch", [1, 2])
@pytest.mark.parametrize("split_kv", [False, True])
def test_wan21_layerwise_offload_matches_resident_and_recovers(tmp_path, prefetch, split_kv, monkeypatch):
    import copy

    from sglang.multimodal_gen.runtime.wan21_vsr.session import RequestState
    from sglang.multimodal_gen.runtime.wan21_vsr.transformer_wan import (
        WanTransformer3DModel,
    )

    monkeypatch.setenv("SGLANG_WAN21_VSR_SPLIT_KV_WEIGHTS", str(int(split_kv)))
    monkeypatch.setenv("SGLANG_WAN21_VSR_WORKER_TEXT_KV", str(int(split_kv)))
    torch.manual_seed(17)
    resident = WanTransformer3DModel(
        num_attention_heads=2,
        attention_head_dim=16,
        in_channels=36,
        out_channels=16,
        text_dim=16,
        image_dim=16,
        added_kv_proj_dim=32,
        freq_dim=16,
        ffn_dim=64,
        num_layers=3,
    ).eval()
    resident.set_infer_chunk_tokens(4)
    offloaded = copy.deepcopy(resident)
    resident.to("cuda")
    inputs = dict(
        hidden_states=torch.randn(1, 36, 3, 4, 4, device="cuda"),
        timestep=torch.tensor([[0.0, 600.0, 600.0]], device="cuda"),
        encoder_hidden_states=torch.randn(1, 512, 16, device="cuda"),
        encoder_hidden_states_image=torch.randn(1, 4, 16, device="cuda"),
        return_dict=False,
    )
    with torch.no_grad():
        expected = resident(**inputs)[0]
        if split_kv:
            embedder = resident.condition_embedder
            inputs.update(
                encoder_hidden_states=embedder.text_embedder(inputs["encoder_hidden_states"]),
                encoder_hidden_states_image=embedder.image_embedder(inputs["encoder_hidden_states_image"]),
                context_projected=True,
            )
            alternate = dict(inputs, encoder_hidden_states_image=inputs["encoder_hidden_states_image"] + 1)
            expected_alternate = resident(**alternate)[0]
            inputs["fixed_text_context"] = inputs["encoder_hidden_states"]
            alternate["fixed_text_context"] = inputs["fixed_text_context"]
            inputs["cross_kv_cache"] = {}
    del resident
    offloaded.configure_layerwise_offload(
        SimpleNamespace(dit_offload_prefetch_size=prefetch, pin_cpu_memory=True)
    )
    for name, child in offloaded.named_children():
        if name != "blocks":
            child.to("cuda")
    for tensor in list(offloaded.parameters(recurse=False)) + list(
        offloaded.buffers(recurse=False)
    ):
        tensor.data = tensor.data.to("cuda")
    state = RequestState(
        SimpleNamespace(device=torch.device("cuda"), transformer=offloaded),
        None,
        tmp_path / "unused.mp4",
        lambda: None,
        lambda payload: None,
    )
    with torch.no_grad():
        for _ in range(2):
            torch.testing.assert_close(offloaded(**inputs)[0], expected, rtol=0, atol=0)
            state.close()

        def fail(*args):
            raise RuntimeError("injected block failure")

        hook = offloaded.blocks[1].register_forward_pre_hook(fail)
        try:
            with pytest.raises(RuntimeError, match="injected block failure"):
                offloaded(**inputs)
        finally:
            hook.remove()
            state.close()
        torch.testing.assert_close(offloaded(**inputs)[0], expected, rtol=0, atol=0)
        state.close()
        if split_kv:
            # A new window owns its K/V, even if the previous one failed mid-forward.
            for request, result in ((alternate, expected_alternate), (inputs, expected)):
                kw = dict(request, cross_kv_cache={})
                manager = offloaded.layerwise_offload_managers[0]
                h2d = []
                for _ in range(2):
                    before = manager.h2d_weight_bytes
                    torch.testing.assert_close(offloaded(**kw)[0], result, rtol=0, atol=0)
                    h2d.append(manager.h2d_weight_bytes - before)
                    state.close()
                assert h2d[1] < h2d[0]
            name = "blocks.0.attn2.to_v.weight"
            original = next(p for n, p in manager.iter_cpu_weights() if n == name)
            manager.update_cpu_weights({name: torch.zeros_like(original)})
            text = inputs["encoder_hidden_states"]
            for prompt in (text, text + 0.3, text):
                kw = dict(inputs, encoder_hidden_states=prompt, fixed_text_context=prompt, cross_kv_cache={})
                after_refit = offloaded(**kw)[0]
                state.close()
                fresh = offloaded(**dict(kw, fixed_text_context=None, cross_kv_cache={}))[0]
                torch.testing.assert_close(after_refit, fresh, rtol=0, atol=0)
                assert not torch.equal(after_refit, expected)
                state.close()


@torch.no_grad()
def test_wan21_fixed_prompt_cache_invalidates_on_edits_and_casts():
    from sglang.multimodal_gen.runtime.wan21_vsr.transformer_wan import WanTransformer3DModel

    model = WanTransformer3DModel(
        num_attention_heads=2, attention_head_dim=16, in_channels=36, out_channels=16,
        text_dim=16, image_dim=16, added_kv_proj_dim=32, freq_dim=16, ffn_dim=64, num_layers=1,
    ).eval()
    text = torch.randn(1, 512, 32)
    context = torch.cat((torch.randn(1, 4, 32), text), 1)
    initial = model._text_cache(text, context, 1.)
    assert model._text_cache(text, context, 1.) is initial
    model.blocks[0].attn2.to_v.weight.add_(1)
    changed = model._text_cache(text, context, 1.)
    assert changed is not initial
    text.add_(1)
    assert model._text_cache(text, context, 1.) is None
    context[:, -512:].copy_(text)
    assert model._text_cache(text, context, 1.) is not changed
    model.to(torch.float64)
    assert model._fixed_text_kv is None


def test_wan21_text_padding_requires_contiguous_identical_keys_and_values():
    from sglang.multimodal_gen.runtime.wan21_vsr.transformer_wan import _identical_tail

    key = torch.zeros(2, 5, 3, 8, dtype=torch.bfloat16)
    value = torch.zeros_like(key)
    assert _identical_tail(key, value) == 5
    key[0, 1, 0, 0] = 1
    value[1, 2, 0, 0] = 1
    assert _identical_tail(key, value) == 2
    key[1, 3, 1, 0] = -0.
    assert _identical_tail(key, value) == 1
    assert _identical_tail(key[:, :0], value[:, :0]) == 0


@pytest.mark.parametrize("cancel_during_upload", [False, True])
def test_output_summary_precedes_completion_and_upload_checks_cancel(
    monkeypatch, tmp_path, cancel_during_upload
):
    import json
    from sglang.multimodal_gen.runtime.entrypoints.openai import wan21_vsr_api as api
    from sglang.multimodal_gen.runtime.entrypoints.openai.stores import AsyncDictStore

    store = AsyncDictStore()
    monkeypatch.setattr(api, "VIDEO_STORE", store)
    metadata = tmp_path / "video.json"
    metadata.write_text(
        json.dumps(dict(output_size=[1440, 2508], frames_written=121, fps=24))
    )

    async def scenario():
        cancelled = False
        await store.upsert("job", dict(status="running"))

        class Storage:
            async def upload_and_cleanup(self, *args, **kwargs):
                nonlocal cancelled
                job = await store.get("job")
                assert job["status"] == "running"
                assert job["restoration"]["frames_written"] == 121
                assert job["size"] == "2508x1440"
                cancelled = cancel_during_upload
                return "https://example.test/result.mp4"

        def check():
            if cancelled:
                raise TimeoutError("cancelled during upload")

        storage = api._ProgressStorage(
            Storage(), check, str(tmp_path / "progress.json"), "job", metadata
        )
        if cancel_during_upload:
            with pytest.raises(TimeoutError, match="cancelled during upload"):
                await storage.upload_and_cleanup("video.mp4")
        else:
            assert await storage.upload_and_cleanup("video.mp4")

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "suffix,source_video,source_audio,format_name",
    [
        (".mp4", "libx264", "aac", "mp4"),
        (".m4v", "libx264", "aac", "mp4"),
        (".mov", "libx264", "pcm_s16le", "mov"),
        (".mkv", "libx264", "flac", "matroska"),
        (".webm", "libvpx-vp9", "libopus", "webm"),
        (".avi", "mpeg4", "mp3", "avi"),
        (".flv", "flv", "mp3", "flv"),
        (".ts", "mpeg2video", "mp2", "mpegts"),
        (".mpg", "mpeg2video", "mp2", "mpeg"),
        (".mpeg", "mpeg2video", "mp2", "mpeg"),
        (".wmv", "wmv2", "wmav2", "asf"),
    ],
)
def test_restore_containers(tmp_path, monkeypatch, suffix, source_video, source_audio, format_name):
    import subprocess
    import numpy as np
    from sglang.multimodal_gen.runtime.wan21_vsr import model as m, video_io_ffmpeg
    from sglang.multimodal_gen.runtime.wan21_vsr.control import probe
    from sglang.multimodal_gen.runtime.wan21_vsr.output_format import output_suffix
    from sglang.multimodal_gen.runtime.wan21_vsr.video_io_ffmpeg import count_packets

    source = tmp_path / ("source" + suffix)
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=s=64x48:r=25",
            "-f",
            "lavfi",
            "-i",
            "sine=sample_rate=48000",
            "-t",
            "1",
            "-c:v",
            source_video,
            "-c:a",
            source_audio,
            str(source),
        ],
        check=True,
    )
    meta = m.fill_color_tags(m.probe_video(str(source)))
    monkeypatch.setattr(
        video_io_ffmpeg, "_audio_codecs", lambda path: pytest.fail("redundant audio probe")
    )
    args = SimpleNamespace(crf=12, x264_preset="fast", video_bitrate=None)
    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    for mode in ("source", "mp4"):
        ext = output_suffix(source, mode)
        encoded = tmp_path / ("encoded" + ext)
        with m.VideoWriterFfmpeg(
            str(encoded), 64, 48, meta["fps"], m.sr_encode_profile(meta, args, ext)
        ) as writer:
            for _ in range(25):
                writer.write(frame)
        output = tmp_path / ("final" + ext)
        m.remux_like_source(str(encoded), str(output), meta, 25, meta["fps"])
        info = probe(output)
        expected = format_name if mode == "source" else "mp4"
        assert expected in info["format"]["format_name"].split(",")
        assert any(s["codec_type"] == "audio" for s in info["streams"])
        assert count_packets(str(output)) == 25
    opaque = source.rename(tmp_path / "download")
    expected_ext = ".mpg" if suffix == ".mpeg" else suffix
    assert output_suffix(opaque, "source") == expected_ext


@pytest.mark.parametrize("mode,suffix", [("source", ".webm"), ("mp4", ".mp4")])
def test_restore_explicit_output_name(tmp_path, mode, suffix):
    source = tmp_path / "输入.webm"
    source.touch()
    requested = tmp_path / "演示 1.mp4"
    [(src, target)] = collect_jobs(source, requested, mode)
    params = Wan21VSRSamplingParams(
        video_input_path=str(src),
        output_file_name=requested.name,
        output_format=mode,
    )
    params._set_output_file_name()
    assert target == requested.with_suffix(suffix)
    assert params.output_file_name == target.name


@pytest.mark.parametrize("fused", [False, True])
@torch.no_grad()
def test_chunked_cross_attention_projects_context_once_per_block(fused):
    from sglang.multimodal_gen.runtime.wan21_vsr.transformer_wan import (
        WanTransformerBlock,
    )

    torch.manual_seed(13)
    block = WanTransformerBlock(32, 64, 2, added_kv_proj_dim=32).eval()
    if fused:
        block.attn2.fuse_projections()
    hidden = torch.randn(1, 12, 32)
    temb = torch.randn(1, 3, 6, 32)
    kv = block.attn2.to_kv if fused else block.attn2.to_k
    image_kv = block.attn2.to_added_kv if fused else block.attn2.add_k_proj
    for _ in range(2):
        context = torch.randn(1, 516, 32)
        block.infer_chunk_tokens = None
        expected = block(hidden, context, temb, None)
        block.infer_chunk_tokens = 4
        calls = []
        hooks = [
            layer.register_forward_hook(lambda *_, label=label: calls.append(label))
            for label, layer in (("text", kv), ("image", image_kv))
        ]
        try:
            actual = block(hidden, context, temb, None)
        finally:
            for hook in hooks:
                hook.remove()
        torch.testing.assert_close(actual, expected)
        assert calls.count("text") == calls.count("image") == 1, calls


def test_full_encoder_pipe_is_interruptible():
    import os

    from sglang.multimodal_gen.runtime.wan21_vsr.control import write_pipe

    read_fd, write_fd = os.pipe()
    with os.fdopen(read_fd, "rb"), os.fdopen(write_fd, "wb", buffering=0) as pipe:
        os.set_blocking(write_fd, False)
        data = bytes(2 ** 20)
        while True:
            try:
                os.write(write_fd, data)
            except BlockingIOError:
                break
        deadline = time.monotonic() + 0.1

        def check():
            if time.monotonic() >= deadline:
                raise TimeoutError("cancelled")

        with request_control(check), pytest.raises(TimeoutError, match="cancelled"):
            write_pipe(pipe, data)


def test_partial_encoder_writes_poll_by_time(monkeypatch):
    from sglang.multimodal_gen.runtime.wan21_vsr import control

    now = 0.0
    written = bytearray()
    checks = []

    def partial_write(fd, data):
        nonlocal now
        now += 0.05
        written.extend(data[:2])
        return min(2, len(data))

    monkeypatch.setattr(control, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(control, "os", SimpleNamespace(write=partial_write))
    with request_control(lambda: checks.append(now)):
        control.write_pipe(SimpleNamespace(fileno=lambda: 42), b"0123456789")
    assert written == b"0123456789"
    assert checks == [0.0, 0.2]


@pytest.mark.parametrize("windows", [1, 3])
@pytest.mark.parametrize("mode", ["terminal", "prefetch"])
def test_decode_discards_only_terminal_tile_state(monkeypatch, windows, mode):
    def decoder(x, feat_cache, **kwargs):
        if feat_cache[0] is not None:
            x = x + feat_cache[0]
        feat_cache[0] = x.clone()
        return torch.nn.functional.interpolate(x, scale_factor=(1, 8, 8))

    vae = SimpleNamespace(
        device=torch.device("cpu"), dtype=torch.float32,
        config=SimpleNamespace(patch_size=None, latents_mean=[0], latents_std=[1]),
        _cached_conv_counts={"encoder": 0, "decoder": 1},
        post_quant_conv=torch.nn.Identity(), decoder=decoder,
    )
    options = dict(offload_cache=True, tile_decode=True, tile=24, overlap=8)
    monkeypatch.setenv("SGLANG_WAN21_VSR_DECODE_OPT", "none")
    baseline = StreamingVAE(vae, **options)
    monkeypatch.setenv("SGLANG_WAN21_VSR_DECODE_OPT", mode)
    stream = StreamingVAE(vae, **options)
    assert stream._prefetch_decode == (mode == "prefetch")
    assert stream._reuse_blend == (mode == "prefetch")
    z = torch.linspace(-0.1, 0.1, 25).reshape(1, 1, 1, 5, 5)
    with patch.object(stream, "_tile_done", wraps=stream._tile_done) as park:
        for i in range(windows):
            final = i + 1 == windows
            assert torch.equal(stream.decode(z, final=final), baseline.decode(z))
            assert park.call_count == (0 if final else 4)
            assert (stream.cache_bytes() == 0) == final
            park.reset_mock()
    with pytest.raises(RuntimeError, match="reset"):
        stream.decode(z)
    stream.reset()
    baseline.reset()
    assert torch.equal(stream.decode(z), baseline.decode(z))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_tiled_decode_prefetch_matches_serial_after_reset(monkeypatch):
    class Decoder:
        device = torch.device("cuda", torch.cuda.current_device())
        dtype = torch.float32
        config = SimpleNamespace(patch_size=None, latents_mean=[0], latents_std=[1])
        _cached_conv_counts = {"encoder": 0, "decoder": 2}
        post_quant_conv = staticmethod(lambda x: x)

        def decoder(self, x, feat_cache, feat_idx, first_chunk):
            if feat_cache[0] is not None:
                x = (x + feat_cache[0]) * 0.5
            feat_cache[:] = [x.clone(), "Rep"]
            return torch.nn.functional.interpolate(x, scale_factor=(1, 8, 8))

    vae = Decoder()
    options = dict(offload_cache=True, tile_decode=True, tile=32, overlap=8)
    monkeypatch.delenv("SGLANG_WAN21_VSR_DECODE_OPT", raising=False)
    baseline = StreamingVAE(vae, **options)
    monkeypatch.setenv("SGLANG_WAN21_VSR_DECODE_OPT", "prefetch")
    candidate = StreamingVAE(vae, **options)
    producer = torch.cuda.Stream(device=vae.device)
    prefetched_keys = set()
    load = candidate._tile_cache

    def observe_load(which, key):
        if torch.cuda.current_stream(vae.device) != producer:
            prefetched_keys.add(key)
        return load(which, key)

    monkeypatch.setattr(candidate, "_tile_cache", observe_load)
    with torch.cuda.stream(producer):
        for run in range(2):
            baseline.reset()
            candidate.reset()
            prefetched_keys.clear()
            for window in range(3):
                latent = torch.rand(1, 1, 2, 7, 7, device=vae.device)
                expected = baseline.decode(latent)
                actual = candidate.decode(latent)
                assert torch.equal(actual, expected)
                assert candidate.moved_bytes == baseline.moved_bytes
                if window == 0:
                    assert not prefetched_keys
                    # Simulate the pageable allocation fallback on a single tile.
                    # The other tiles still load on the copy stream.
                    producer.synchronize()
                    cache = candidate._dec_caches[(1, 1)]
                    pageable = torch.empty_like(cache[0], pin_memory=False)
                    pageable.copy_(cache[0])
                    candidate._pinned[(("dec", (1, 1)), 0)] = cache[0] = pageable
                else:
                    assert prefetched_keys == {(0, 1), (1, 0)}
            if run == 0:
                # Abort after a prefetch and reset the same stream's host buffers.
                with patch.object(vae, "decoder", side_effect=RuntimeError("aborted")):
                    with pytest.raises(RuntimeError, match="aborted"):
                        candidate.decode(latent)


def test_global_attention_skips_only_backward_indices(monkeypatch):
    from sglang.multimodal_gen.runtime.wan21_vsr import sparse_attn as sparse

    if not sparse._supports_forward_only_mask():
        pytest.skip("this PyTorch version always builds the backward index")

    masks = []

    def capture(q, k, v, *, block_mask, kernel_options):
        masks.append(block_mask)
        return q

    monkeypatch.setattr(sparse, "_flex", lambda dynamic: capture)
    grid = (1, 13, 20)  # Partial final block.
    x = torch.randn(1, 260, 2, 8)
    cfg = sparse.SparseConfig(global_keep=0.5)
    for grad in (True, False):
        with torch.set_grad_enabled(grad):
            assert torch.equal(sparse.global_attention(x, x, x, grid, cfg), x)
    backward, forward = masks
    assert backward.q_indices is not None and forward.q_indices is None
    assert torch.equal(backward.kv_num_blocks, forward.kv_num_blocks)
    assert torch.equal(backward.kv_indices, forward.kv_indices)


def test_light_quality_gate_checks_worst_frame_and_both_strict_boundaries():
    from sglang.multimodal_gen.runtime.wan21_vsr.compare import frame_budget

    rows = [dict(frame=0, ssim_rgb=0.985, max_error=4)]
    assert frame_budget(rows, 1)["passed"]
    rows.extend([dict(frame=1, ssim_rgb=0.9999, max_error=5),
                 dict(frame=2, ssim_rgb=0.98499, max_error=1)])
    assert frame_budget(rows, 3)["failed_frames"] == [1, 2]
    assert not frame_budget(rows[:1], 2)["passed"]
    assert not frame_budget([], 0)["passed"]
