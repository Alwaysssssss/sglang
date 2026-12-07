"""Request-scoped fixed tile ownership on the VAE and DiT devices."""

from concurrent.futures import CancelledError, ThreadPoolExecutor
from copy import deepcopy
from threading import Event

import torch

from .stream_vae import _ramp, _spans


class DualTileDecoder:
    def __init__(self, vae, peer_device):
        # Copy only the decoder weights. The primary VAE owns normalization,
        # post-quant projection, the spatial blend and the continuous encoder.
        self.peer_decoder = deepcopy(vae.decoder).to(peer_device).eval()
        self.peer_device = peer_device
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.stop = Event()
        self.latent_bytes = 0
        self.rgb_bytes = 0

    def close(self):
        self.stop.set()
        self.pool.shutdown(wait=True, cancel_futures=True)
        torch.cuda.synchronize(self.peer_device)

    @torch.no_grad()
    def _tile(self, stream, decoder, x, key, r, c, first, final):
        cache = stream._cache("dec", key)
        size = stream.tile // 8
        pieces = []
        for i in range(x.shape[2]):
            if self.stop.is_set():
                raise CancelledError("Dual tile decoder stopped")
            if stream.decode_check is not None:
                stream.decode_check()
            pieces.append(decoder(x[:, :, i:i + 1, r:r + size, c:c + size],
                                  feat_cache=cache, feat_idx=[0], first_chunk=first and i == 0))
        tile = torch.cat(pieces, dim=2)
        if final:
            cache.clear()
        return tile

    def _peer_tile(self, ready, stream, x, args, first, final):
        with torch.cuda.device(self.peer_device):
            compute = torch.cuda.current_stream()
            compute.wait_event(ready)
            x.record_stream(compute)
            a, b, r, c = args
            tile = self._tile(stream, self.peer_decoder, x, (a, b), r, c, first, final)
            return tile, compute.record_event()

    @torch.no_grad()
    def decode(self, stream, latents, final):
        vae = stream.vae
        z = latents.to(device=vae.device, dtype=vae.dtype)
        mean, std = stream._stats(z, reuse=True)
        x = vae.post_quant_conv(z * std + mean)
        peer_x = x.to(self.peer_device, non_blocking=True)
        peer_stream = torch.cuda.current_stream(self.peer_device)
        ready = peer_stream.record_event()
        self.latent_bytes += peer_x.nbytes
        n, h, w = x.shape[-3:]
        t, s = stream.tile // 8, (stream.tile - stream.overlap) // 8
        rows, cols = _spans(h, t, s), _spans(w, t, s)
        wr = _ramp([r * 8 for r in rows], stream.tile, h * 8, x.device)
        wc = _ramp([c * 8 for c in cols], stream.tile, w * 8, x.device)
        tiles = [(a, b, r, c) for a, r in enumerate(rows) for b, c in enumerate(cols)]
        first = stream.latents_decoded == 0
        wsum = torch.zeros(h * 8, w * 8, device=x.device)
        out = torch.zeros(x.shape[0], 3, 4 * n - (3 if first else 0), h * 8, w * 8, device=x.device)
        for k in range(0, len(tiles), 2):
            if k + 1 < len(tiles):
                remote = self.pool.submit(self._peer_tile, ready, stream, peer_x, tiles[k + 1], first, final)
            for i, (a, b, r, c) in enumerate(tiles[k:k + 2]):
                if i == 0:
                    tile = self._tile(stream, vae.decoder, x, (a, b), r, c, first, final)
                else:
                    peer_tile, computed = remote.result()
                    peer_stream.wait_event(computed)
                    peer_tile.record_stream(peer_stream)
                    self.rgb_bytes += peer_tile.nbytes
                    tile = peer_tile.to(x.device, non_blocking=True)
                d = tile.float()
                weight = wr[a][:, None] * wc[b][None, :]
                y = slice(r * 8, r * 8 + d.shape[-2])
                col = slice(c * 8, c * 8 + d.shape[-1])
                wsum[y, col].add_(weight)
                out[..., y, col].add_(d.mul_(weight))
                del d, tile
        return out.div_(wsum).clamp_(-1, 1)
