"""Regression tests for opt-in Wan21 VAE cache and convolution paths."""

from types import SimpleNamespace

import pytest
import torch

from sglang.multimodal_gen.runtime.wan21_vsr.autoencoder_kl_wan import (
    ReusableHistory,
    TerminalHistory,
    WanCausalConv3d,
    WanResample,
    _cached_causal_conv,
)
from sglang.multimodal_gen.runtime.wan21_vsr.stream_vae import StreamingVAE
from sglang.multimodal_gen.runtime.wan21_vsr.vae_experiments import configure_vae_experiments


def test_terminal_resample_uses_causal_history_without_writing_it():
    module = WanResample(4, "upsample3d")
    cache = [None]
    x = torch.randn(1, 4, 1, 4, 4)
    with torch.no_grad():
        for _ in range(3):
            terminal = TerminalHistory(cache)
            expected = module(x, feat_cache=cache, feat_idx=[0])
            actual = module(x, feat_cache=terminal, feat_idx=[0])
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            assert not isinstance(terminal[0], torch.Tensor)


def test_decoder_padding_preserves_causal_history_and_dimensions():
    layer = WanCausalConv3d(2, 3, 3, padding=1)
    vae = SimpleNamespace(decoder=layer)
    x, history = torch.randn(1, 2, 1, 5, 6), torch.randn(1, 2, 2, 5, 6)
    with torch.no_grad():
        expected = [layer(x, previous) for previous in (None, history)]
        configure_vae_experiments(vae, "decoder_pad")
        actual = [layer(x, previous) for previous in (None, history)]
    for a, b in zip(expected, actual, strict=True):
        torch.testing.assert_close(a, b)


def test_reused_history_reads_the_old_two_frames_before_overwrite():
    layer = WanCausalConv3d(2, 3, 3, padding=1)
    old, reused = [None], ReusableHistory([None])
    with torch.no_grad():
        for n in (1, 1, 1, 4, 1):
            x = torch.randn(1, 2, n, 5, 6)
            expected = _cached_causal_conv(layer, x, old, [0])
            actual = _cached_causal_conv(layer, x, reused, [0])
            torch.testing.assert_close(expected, actual, atol=0, rtol=0)
            torch.testing.assert_close(old[0], reused[0], atol=0, rtol=0)
    assert reused.reused_slots == 3


def test_cudnn_search_restores_worker_flag_after_exception():
    class Fail(torch.nn.Module):
        def forward(self, x):
            assert torch.backends.cudnn.benchmark
            raise RuntimeError("decoder failed")

    vae = SimpleNamespace(decoder=Fail())
    before = torch.backends.cudnn.benchmark
    configure_vae_experiments(vae, "decoder_benchmark")
    with pytest.raises(RuntimeError, match="decoder failed"):
        vae.decoder(None)
    assert torch.backends.cudnn.benchmark == before


def test_stage_overlap_keeps_process_wide_cudnn_policy_untouched(monkeypatch):
    monkeypatch.setenv("SGLANG_WAN21_VSR_STAGE_OVERLAP", "1")
    monkeypatch.setenv("SGLANG_WAN21_VSR_VAE_DEVICE", "1")
    vae = SimpleNamespace()
    configure_vae_experiments(vae, "reuse_history")
    with pytest.raises(ValueError, match="serial stage execution"):
        configure_vae_experiments(vae, "decoder_benchmark")


def test_auto_offload_uses_capacity_of_the_device_holding_vae(monkeypatch):
    from sglang.multimodal_gen.runtime.wan21_vsr import model

    devices = {torch.device("cuda:0"): 80, torch.device("cuda:1"): 48}
    def properties(device):
        return SimpleNamespace(total_memory=devices[device] * 2**30)

    monkeypatch.setattr(model, "_mem_mod", lambda _: SimpleNamespace(get_device_properties=properties))
    assert model._offload_vae_cache("auto", SimpleNamespace(device=torch.device("cuda:1")))
    assert not model._offload_vae_cache("auto", SimpleNamespace(device=torch.device("cuda:0")))


def test_groupwise_tile_blend_matches_existing_grid_after_reset(monkeypatch):
    def decoder(z, feat_cache, feat_idx, first_chunk):
        old = feat_cache[0]
        out = (z + (0 if old is None else old)) * 0.5
        feat_cache[0] = z
        return torch.nn.functional.interpolate(out, scale_factor=(1 if first_chunk else 4, 8, 8))

    vae = SimpleNamespace(
        device=torch.device("cpu"),
        dtype=torch.float32,
        config=SimpleNamespace(patch_size=None, latents_mean=[0], latents_std=[1], out_channels=1),
        _cached_conv_counts={"encoder": 0, "decoder": 1},
        post_quant_conv=torch.nn.Identity(),
        decoder=decoder,
    )
    monkeypatch.setenv("SGLANG_WAN21_VSR_DECODE_OPT", "prefetch")
    options = dict(tile_decode=True, offload_cache=True, tile=24, overlap=8)
    baseline = StreamingVAE(vae, **options)
    candidate = StreamingVAE(vae, **options)
    windows = [torch.randn(1, 1, n, 5, 7) for n in (2, 2, 1)]
    for _ in range(2):
        for i, z in enumerate(windows):
            final = i + 1 == len(windows)
            configure_vae_experiments(vae, "")
            expected = baseline.decode(z, final=final)
            configure_vae_experiments(vae, "stream_blend,hot_tile,terminal_history")
            actual = candidate.decode(z, final=final)
            torch.testing.assert_close(expected, actual, atol=0, rtol=0)
        candidate.reset()
        baseline.reset()


@pytest.mark.parametrize("tiled", [False, True])
def test_decode_check_interrupts_before_next_latent_and_requires_reset(tiled):
    calls = []
    def decoder(x, **kwargs):
        calls.append(None)
        return torch.nn.functional.interpolate(x, scale_factor=(1, 8, 8))

    vae = SimpleNamespace(
        device=torch.device("cpu"), dtype=torch.float32,
        config=SimpleNamespace(patch_size=None, latents_mean=[0], latents_std=[1]),
        _cached_conv_counts={"encoder": 0, "decoder": 0},
        post_quant_conv=torch.nn.Identity(), decoder=decoder,
    )
    stream = StreamingVAE(vae, tile_decode=tiled, tile=24, overlap=8)
    def cancel_after_first_latent():
        if calls:
            raise RuntimeError("cancelled")

    stream.decode_check = cancel_after_first_latent
    z = torch.zeros(1, 1, 2, 5, 7)
    with pytest.raises(RuntimeError, match="cancelled"):
        stream.decode(z)
    assert len(calls) == 1
    with pytest.raises(RuntimeError, match="reset"):
        stream.decode(z)
    stream.reset()
    stream.decode_check = None
    stream.decode(z)
