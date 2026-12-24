from fractions import Fraction

import pytest
import torch

from sglang.multimodal_gen.runtime.lipsync.timeline import (
    VideoTimeline,
    encode_video,
    read_video,
)


@pytest.mark.parametrize(
    "pts,durations",
    [
        ([0, 40, 110, 130], [40, 70, 20, 90]),
        ([0, 1001, 2002], [1001] * 3),
        ([80, 120, 170], [40, 50, 100]),
    ],
)
def test_encode_preserves_display_times(tmp_path, pts, durations):
    from PIL import Image

    timeline = VideoTimeline(
        pts,
        durations,
        Fraction(1, 30000) if durations[0] == 1001 else Fraction(1, 1000),
    )
    path = tmp_path / "test.mp4"
    encode_video(
        [Image.new("RGB", (32, 32), (i * 40, 0, 0)) for i in range(len(pts))],
        path,
        timeline,
    )
    frames, decoded = read_video(path)
    assert len(frames) == len(pts)
    assert [float(p * decoded.time_base) for p in decoded.pts] == pytest.approx(
        timeline.times, abs=1e-6
    )
    assert decoded.durations == pytest.approx(timeline.durations, abs=1e-6)
    assert decoded.end + float(decoded.origin) == pytest.approx(timeline.end, abs=1e-6)


def _run_distributed_cfg_rank(rank, rendezvous):
    from datetime import timedelta

    import torch.distributed as dist

    from sglang.multimodal_gen.runtime.lipsync.distributed_cfg import DistributedCFG

    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=3,
        timeout=timedelta(seconds=20),
    )
    calls = []

    def model_fn(dit, latents, timestep, ref_latents, context, audio_feats, **options):
        calls.append(dit)
        assert options == {"rope_precision": "fp32", "use_motion_latents": True}
        if rank == 2 and timestep.item() < 0:
            raise ValueError("test branch failure")
        return latents + timestep + ref_latents + 10 * context + 100 * audio_feats

    try:
        for request in ("bad_input", "bad_branch", "good"):
            with torch.inference_mode():
                cfg = DistributedCFG(model_fn, torch.device("cpu"), dist.group.WORLD)
                if rank != 0:
                    cfg.serve(rank)
                    continue
                try:
                    if request == "bad_input":
                        continue
                    conditions = torch.arange(3, dtype=torch.bfloat16).reshape(3, 1)
                    inputs = dict(
                        dit=rank,
                        latents=torch.ones((1, 1), dtype=torch.bfloat16),
                        timestep=torch.tensor([-1 if request == "bad_branch" else 1]),
                        ref_latents=conditions,
                        context=conditions,
                        audio_feats=conditions,
                        use_motion_latents=True,
                        rope_precision="fp32",
                    )
                    if request == "bad_branch":
                        with pytest.raises(
                            RuntimeError, match="rank 2 failed: test branch failure"
                        ):
                            cfg(**inputs)
                    else:
                        for offset in (0, 0, 1):
                            if offset:
                                inputs["context"] = conditions + offset
                            expected = (
                                2
                                + conditions
                                + 10 * inputs["context"]
                                + 100 * conditions
                            )
                            torch.testing.assert_close(
                                cfg(**inputs), expected, atol=0, rtol=0
                            )
                        assert cfg.steps == 3
                finally:
                    cfg.finish()
        assert calls == [rank] * 4
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not torch.distributed.is_gloo_available(), reason="requires PyTorch Gloo"
)
def test_sglang_distributed_cfg_recovers_after_bad_requests(tmp_path):
    torch.multiprocessing.spawn(
        _run_distributed_cfg_rank, args=((tmp_path / "rendezvous").as_uri(),), nprocs=3
    )


def test_whisper_token_ids_match_xdub_checkpoint():
    from sglang.multimodal_gen.runtime.lipsync.diffsynth.thirdparties.whisper.tokenizer import (
        get_tokenizer,
    )

    tokenizer = get_tokenizer(True, language="zh", task="transcribe")
    assert tokenizer.sot_sequence == (50258, 50260, 50359)
    assert tokenizer.language_token == 50260
    assert tokenizer.language_token in tokenizer.all_language_tokens
    assert tokenizer.timestamp_begin == 50364
    assert tokenizer.encode("你好") == [26410]
