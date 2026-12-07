from types import SimpleNamespace

import pytest
import torch

from sglang.multimodal_gen.runtime.wan21_vsr.dual_tile_decoder import DualTileDecoder
from sglang.multimodal_gen.runtime.wan21_vsr.stream_vae import StreamingVAE


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two CUDA devices")
def test_peer_tile_failure_and_retry(monkeypatch):
    class Decoder(torch.nn.Module):
        def forward(self, x, feat_cache, feat_idx, first_chunk):
            if getattr(self, "broken", False):
                raise RuntimeError("peer decoder failed")
            previous = feat_cache[0]
            feat_cache[0] = x.clone()
            value = x if previous is None else (previous + x) * 0.5
            return torch.nn.functional.interpolate(value, scale_factor=(1 if first_chunk else 4, 8, 8))

    vae = SimpleNamespace(device=torch.device("cuda:0"), dtype=torch.bfloat16,
                          config=SimpleNamespace(patch_size=None, latents_mean=[0] * 3, latents_std=[1] * 3),
                          decoder=Decoder(), post_quant_conv=torch.nn.Identity(),
                          _cached_conv_counts={"encoder": 0, "decoder": 1})
    monkeypatch.setenv("SGLANG_WAN21_VSR_DECODE_OPT", "prefetch")
    options = dict(tile_decode=True, tile=16, overlap=8)
    generator = torch.Generator(device=vae.device).manual_seed(42)
    windows = [torch.randn((1, 3, n, 3, 4), generator=generator, device=vae.device) for n in (2, 1)]
    baseline = StreamingVAE(vae, **options)
    expected = [baseline.decode(x, final=i == 1) for i, x in enumerate(windows)]
    source_ready = torch.cuda.current_stream(vae.device).record_event()
    for broken in (True, False):
        stream = StreamingVAE(vae, **options)
        stream.dual_decoder = DualTileDecoder(vae, torch.device("cuda:1"))
        try:
            stream.dual_decoder.peer_decoder.broken = broken
            if broken:
                with pytest.raises(RuntimeError, match="peer decoder failed"):
                    stream.decode(windows[0])
                with pytest.raises(RuntimeError, match="reset the decoder"):
                    stream.decode(windows[1])
            else:
                # Launch from non-default streams on both devices to exercise
                # producer / peer / consumer synchronization and cache ownership.
                with torch.cuda.stream(torch.cuda.Stream(device=0)), torch.cuda.stream(torch.cuda.Stream(device=1)):
                    torch.cuda.current_stream(vae.device).wait_event(source_ready)
                    actual = [stream.decode(x, final=i == 1) for i, x in enumerate(windows)]
                    assert all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))
                    assert all(not cache for cache in stream._dec_caches.values())
        finally:
            stream.dual_decoder.close()
