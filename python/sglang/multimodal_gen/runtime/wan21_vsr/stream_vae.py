"""Streaming (temporally chunked) Wan2.1 VAE encode / decode.

AutoencoderKLWan._encode / _decode already run causally in time: the encoder sees
frame 0 alone, then 4 frames per call; the decoder one latent per call. Each call
carries a per-conv feature cache (the last few input frames of every causal conv).
They just reset that cache at the start of every encode() / decode(), so a clip
must be passed whole.

StreamingVAE runs the same loops but KEEPS its own caches across calls, so a video
of any length can be encoded / decoded a group at a time. The result equals one
encode / decode of the whole clip (selftest_sr_ar.py checks it), while memory holds
one group plus the caches -- never the video. infer_sr_ar.py uses it to keep the LQ
and the output as ONE continuous causal latent stream: windows hand over latents
directly, with no decode -> re-encode at the chunk boundaries and no extra
"first frame" latent in the middle of the video.

The caches are separate from the VAE's own, so plain vae.encode / vae.decode calls
in between (e.g. a reference image) do not disturb a stream. Latents in and out
are normalized (sr_cond.vae_encode convention).

Spatial tiling (tile_encode / tile_decode, `tile` x `tile` pixels overlapping by
`overlap`): at 2K one untiled decoder call nearly fills a 48 GB card. Tiled, every tile
is its own causal stream with its OWN conv caches (kept across calls like the untiled
ones), so peak memory follows the tile size. Overlaps are cross-faded linearly (weights
sum to 1), decoded tiles in pixel space, encoded tiles in latent space. NOT exact: tile
borders see zero padding instead of their neighbours, and the decoder's mid-block
attention only sees its tile; the overlap hides the seams. The grid is fixed by the first
call's size (a stream has one size).
"""

import os

import torch

from sglang.multimodal_gen.runtime.wan21_vsr.autoencoder_kl_wan import (
    DiagonalGaussianDistribution,
    ReusableHistory,
    TerminalHistory,
)


def _spans(n, tile, stride, align=1):
    """Tile starts along an axis of length n: as few tiles as a step of at most `stride`
    allows, spread evenly (multiples of `align`), first at 0, last flush with the end.
    One tile when n <= tile."""
    if n <= tile:
        return [0]
    k = -(-(n - tile) // stride) + 1
    return sorted({int(round(i * (n - tile) / (k - 1) / align)) * align for i in range(k)})


def _ramp(starts, tile, n, device):
    """Per-tile 1-D weights (len = min(tile, n)): linear ramps over each overlap with the
    previous / next tile, 1 elsewhere, always > 0. The caller divides by the summed weights,
    so any overlap pattern blends to a proper weighted mean (= a linear cross-fade where
    only two tiles overlap)."""
    size = min(tile, n)
    out = []
    for k, a in enumerate(starts):
        w = torch.ones(size, device=device)
        if k > 0:
            ov = starts[k - 1] + size - a
            if ov > 0:
                w[:ov] = (torch.arange(ov, device=device) + 0.5) / ov
        if k + 1 < len(starts):
            ov = a + size - starts[k + 1]
            if ov > 0:
                w[size - ov:] = torch.minimum(w[size - ov:], 1 - (torch.arange(ov, device=device) + 0.5) / ov)
        out.append(w)
    return out


class StreamingVAE:
    def __init__(self, vae, offload_cache=False, tile_encode=False, tile_decode=False, tile=960, overlap=128,
                 *, optimize_encode=False):
        self.vae = vae
        if (tile_encode or tile_decode) and (tile % 8 or overlap % 8 or not 0 < overlap <= tile // 2):
            raise ValueError(f"VAE tile {tile} / overlap {overlap}: multiples of 8, overlap in (0, tile/2]")
        self.tile_encode, self.tile_decode = tile_encode, tile_decode
        self.optimize_encode = optimize_encode
        self.tile, self.overlap = tile, overlap
        # offload_cache: park() moves the conv caches to pinned host RAM, load() brings them
        # back. At 2K they are several GB per stream, and the LQ encoder's are idle while the
        # output decodes (and vice versa). Exact: only where the tensors live changes.
        self.offload_cache = offload_cache
        decode_opt = os.environ.get("SGLANG_WAN21_VSR_DECODE_OPT", "terminal")
        if decode_opt not in ("none", "terminal", "blend", "prefetch"):
            raise ValueError(f"Unsupported SGLANG_WAN21_VSR_DECODE_OPT={decode_opt!r}")
        self._reuse_blend = tile_decode and decode_opt in ("blend", "prefetch")
        self._discard_terminal = offload_cache and decode_opt in ("terminal", "prefetch")
        self._prefetch_decode = tile_decode and offload_cache and decode_opt == "prefetch"
        self.decode_check = None
        self.dual_decoder = None
        self._decode_copy_stream = None
        self._pinned = {}   # (cache name, index) -> reusable pinned host buffer
        if vae.config.patch_size is not None:
            raise ValueError("StreamingVAE is for the Wan2.1 VAE (no patchify)")
        self.mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1)
        self.std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1)
        self._latent_stats = {}
        self.reset()

    def reset(self):
        if self._decode_copy_stream is not None:
            # A failed tile may have left a pending H2D reading a host buffer
            # that will be reused on the first window after reset.
            current = torch.cuda.current_stream(self._decode_copy_stream.device)
            current.wait_stream(self._decode_copy_stream)
        counts = self.vae._cached_conv_counts
        self._n_enc, self._n_dec = counts["encoder"], counts["decoder"]
        # conv caches per tile: key None = untiled, else (row, col); filled on first use
        self._enc_caches = {}
        self._dec_caches = {}
        self._decode_grid_key = None
        self._decode_grid = None
        self._decoder_finished = False
        self._encoder_finished = False
        self.moved_bytes = 0      # tiled + offload_cache: cache bytes moved tile by tile
        self.frames_encoded = 0   # pixel frames consumed by encode()
        self.latents_decoded = 0  # latents consumed by decode()

    def _cache(self, which, key):
        caches, n = (self._enc_caches, self._n_enc) if which == "enc" else (self._dec_caches, self._n_dec)
        if key not in caches:
            caches[key] = [None] * n
            if getattr(self.vae, "vsr_reuse_history", False):
                caches[key] = ReusableHistory(caches[key])
        return caches[key]

    def _all_caches(self):
        for which, caches in (("enc", self._enc_caches), ("dec", self._dec_caches)):
            for key, cache in caches.items():
                yield (which, key), cache

    def _move_cache(self, name, cache, to_host):
        """Move one conv-cache list to pinned host RAM / back to the VAE's device. Returns
        bytes moved. Copies run on the caller's current stream; the tile prefetcher
        orders the decoder and copy streams when loading ahead."""
        n_bytes = 0
        for i, t in enumerate(cache):
            if not isinstance(t, torch.Tensor):
                continue                      # None / "Rep" markers
            if to_host:
                if t.device.type == "cpu":
                    continue
                buf = self._pinned.get((name, i))
                if buf is None or buf.shape != t.shape or buf.dtype != t.dtype:
                    try:
                        buf = torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
                    except RuntimeError:      # pinned RAM exhausted: pageable copy
                        buf = torch.empty(t.shape, dtype=t.dtype)
                    self._pinned[(name, i)] = buf
                buf.copy_(t, non_blocking=True)
                cache[i] = buf
            elif t.device != self.vae.device:
                cache[i] = t.to(self.vae.device, non_blocking=True)
            else:
                continue
            n_bytes += t.numel() * t.element_size()
        return n_bytes

    def _move(self, to_host):
        """park / load: the untiled caches. Tiled ones (offload_cache) are moved tile by
        tile inside encode / decode and stay on the host in between."""
        n_bytes = 0
        for name, cache in self._all_caches():
            if name[1] is None:
                n_bytes += self._move_cache(name, cache, to_host)
        if to_host and n_bytes and torch.cuda.is_available() and self.vae.device.type == "cuda":
            torch.cuda.current_stream(self.vae.device).synchronize()   # the GPU copies are then freed
        return n_bytes

    def _tile_cache(self, which, key):
        """A tile's cache list, on the device (offload_cache: brought in from the host)."""
        cache = self._cache(which, key)
        if self.offload_cache:
            self.moved_bytes += self._move_cache((which, key), cache, False)
        return cache

    def _tile_done(self, which, key):
        if self.offload_cache:
            if which == "dec" and key == (0, 0) and getattr(self.vae, "vsr_hot_tile", False):
                return
            self.moved_bytes += self._move_cache((which, key), self._cache(which, key), True)

    def _decode_tile_cache(self, row, col, num_rows, num_cols):
        if not self._prefetch_decode or not self.latents_decoded or self.vae.device.type != "cuda":
            return self._tile_cache("dec", (row, col))

        device = self.vae.device
        compute = torch.cuda.current_stream(device)
        if self._decode_copy_stream is None:
            self._decode_copy_stream = torch.cuda.Stream(device=device)
        copies = self._decode_copy_stream
        # Consume this tile only after its H2D completes. Its cache entries are
        # replaced inside the decoder, so protect copy-stream allocations until
        # the compute stream finishes using them.
        compute.wait_stream(copies)
        cache = self._tile_cache("dec", (row, col))
        for tensor in cache:
            if isinstance(tensor, torch.Tensor):
                tensor.record_stream(compute)

        next_row, next_col = divmod(row * num_cols + col + 1, num_cols)
        if next_row < num_rows:
            next_cache = self._cache("dec", (next_row, next_col))
            # Pageable fallback buffers are handled by the ordinary load. In
            # particular, never stage from pageable RAM during an earlier D2H.
            if all(t.is_pinned() for t in next_cache if isinstance(t, torch.Tensor)):
                # Order H2D after earlier writes to the host cache. The wait
                # precedes this tile's convolution so the next H2D can overlap it.
                copies.wait_stream(compute)
                with torch.cuda.stream(copies):
                    self._tile_cache("dec", (next_row, next_col))
        return cache

    def park(self):
        """Caches -> host RAM (no-op unless offload_cache). Returns the bytes moved."""
        return self._move(True) if self.offload_cache else 0

    def load(self):
        """Caches -> the VAE's device (no-op unless offload_cache). Returns the bytes moved."""
        return self._move(False) if self.offload_cache else 0

    def cache_bytes(self):
        return sum(t.numel() * t.element_size() for _, c in self._all_caches()
                   for t in c if isinstance(t, torch.Tensor))

    def reused_history(self):
        histories = [c for _, c in self._all_caches() if isinstance(c, ReusableHistory)]
        return sum(c.reused_slots for c in histories), sum(c.reused_bytes for c in histories)

    def _stats(self, like, *, reuse):
        if not reuse:
            return self.mean.to(like.device, like.dtype), self.std.to(like.device, like.dtype)
        key = (like.device, like.dtype)
        if key not in self._latent_stats:
            self._latent_stats[key] = (self.mean.to(*key), self.std.to(*key))
        return self._latent_stats[key]

    @torch.no_grad()
    def encode(self, frames, dtype, *, final=False):
        """(B, 3, F, H, W) pixels in [-1, 1], the next F frames of the stream ->
        normalized latents (B, 16, F_lat, h, w). The very first call must start with
        frame 0 alone or 4k+1 frames; every later call 4k frames (whole latent groups)."""
        if self._encoder_finished:
            raise RuntimeError("reset the encoder before starting a new stream")
        vae = self.vae
        x = frames.to(device=vae.device, dtype=vae.dtype)
        f = x.shape[2]
        first = self.frames_encoded == 0
        if (first and (f - 1) % 4) or (not first and f % 4):
            raise ValueError(f"stream encode got {f} frames after {self.frames_encoded}: need "
                             + ("4k+1 to start" if first else "whole 4-frame groups"))
        groups = ([x[:, :, :1]] if first else []) + list(x[:, :, (1 if first else 0):].split(4, dim=2))
        groups = [g for g in groups if g.shape[2] > 0]

        def enc(xt, key):
            cache = self._tile_cache("enc", key) if key is not None else self._cache("enc", None)
            skip_history = final and getattr(vae, "vsr_terminal_history", False)
            outs = [vae.encoder(g, feat_cache=TerminalHistory(cache) if skip_history and i == len(xt) - 1 else cache,
                                feat_idx=[0]) for i, g in enumerate(xt)]
            if key is not None:
                self._tile_done("enc", key)
            if not self.optimize_encode:
                return DiagonalGaussianDistribution(vae.quant_conv(torch.cat(outs, dim=2))).mode()
            # The serving path sends one group at a time. Preserve cat's
            # materialized layout for unusual strides and multi-group inputs.
            encoded = outs[0] if len(outs) == 1 and outs[0].is_contiguous() else torch.cat(outs, dim=2)
            if getattr(vae, "vsr_mean_only", False):
                proj = vae.quant_conv
                channels = proj.out_channels // 2
                return torch.nn.functional.conv3d(encoded, proj.weight[:channels], proj.bias[:channels])
            # The posterior mode is the first half of the moments. Keep the
            # original quant_conv so its output shape and rounding stay fixed.
            return vae.quant_conv(encoded).chunk(2, dim=1)[0]

        H, W = x.shape[-2:]
        if self.tile_encode and (H > self.tile or W > self.tile):
            if H % 8 or W % 8:
                raise ValueError(f"tiled encode needs sides that are multiples of 8, got {H}x{W}")
            t, s = self.tile, self.tile - self.overlap
            rows, cols = _spans(H, t, s, 8), _spans(W, t, s, 8)
            # latent-space cross-fade (the encoder downsamples by 8)
            wr = _ramp([r // 8 for r in rows], t // 8, H // 8, x.device)
            wc = _ramp([c // 8 for c in cols], t // 8, W // 8, x.device)
            lat, wsum = None, torch.zeros(H // 8, W // 8, device=x.device)
            for i, r in enumerate(rows):
                for j, c in enumerate(cols):
                    lt = enc([g[..., r:r + t, c:c + t] for g in groups], (i, j)).float()
                    if lat is None:
                        lat = torch.zeros(*lt.shape[:3], H // 8, W // 8, device=x.device)
                    w = (wr[i][:, None] * wc[j][None, :])
                    lat[..., r // 8:r // 8 + lt.shape[-2], c // 8:c // 8 + lt.shape[-1]] += lt * w
                    wsum[r // 8:r // 8 + lt.shape[-2], c // 8:c // 8 + lt.shape[-1]] += w
                    del lt
            lat = lat / wsum
        else:
            lat = enc(groups, None)
        self.frames_encoded += f
        self._encoder_finished = final
        mean, std = self._stats(lat, reuse=self.optimize_encode)
        return ((lat - mean) / std).to(dtype)

    @torch.no_grad()
    def decode(self, latents, *, final=False):
        """Normalized latents, the next F_lat of the stream -> (B, 3, F, H, W) pixels in
        [-1, 1] (float32): 1 + 4 (F_lat - 1) frames on the first call, 4 F_lat after.
        A final call permits discarding recurrent state. Reset before starting a new video."""
        if self._decoder_finished:
            raise RuntimeError("reset the decoder before starting a new stream")
        if self.dual_decoder is not None:
            try:
                decoded = self.dual_decoder.decode(self, latents, final)
            except BaseException:
                self.dual_decoder.stop.set()
                self._decoder_finished = True
                raise
            self.latents_decoded += latents.shape[2]
            self._decoder_finished = final
            return decoded

        def check():
            if self.decode_check is not None:
                try:
                    self.decode_check()
                except BaseException:
                    # Some earlier groups or tiles may already have advanced.
                    self._decoder_finished = True
                    raise

        check()
        vae = self.vae
        z = latents.to(device=vae.device, dtype=vae.dtype)
        mean, std = self._stats(z, reuse=self.tile_decode and max(z.shape[-2:]) * 8 > self.tile)
        x = vae.post_quant_conv(z * std + mean)   # 1x1x1: fine on the whole frame
        h, w = x.shape[-2:]
        tiled = self.tile_decode and (h * 8 > self.tile or w * 8 > self.tile)
        discard_cache = tiled and final and self._discard_terminal
        n = x.shape[2]
        first0 = self.latents_decoded == 0
        if not tiled:
            cache = self._cache("dec", None)
            outs = []
            for i in range(n):
                check()
                outs.append(vae.decoder(x[:, :, i:i + 1], feat_cache=cache, feat_idx=[0],
                                        first_chunk=first0 and i == 0).float())
            self.latents_decoded += n
            return torch.cat(outs, dim=2).clamp(-1, 1)
        t = self.tile // 8
        grid_key = (h, w, self.tile, self.overlap, x.device, torch.get_default_dtype())
        if self._reuse_blend and self._decode_grid_key == grid_key:
            rows, cols, weights, wsum = self._decode_grid
        else:
            s = (self.tile - self.overlap) // 8
            rows, cols = _spans(h, t, s), _spans(w, t, s)
            wr = _ramp([r * 8 for r in rows], self.tile, h * 8, x.device)
            wc = _ramp([c * 8 for c in cols], self.tile, w * 8, x.device)
            weights = {}
            wsum = torch.zeros(h * 8, w * 8, device=x.device)
            for a, r in enumerate(rows):
                for b, c in enumerate(cols):
                    wt = wr[a][:, None] * wc[b][None, :]
                    wsum[r * 8:r * 8 + wt.shape[0], c * 8:c * 8 + wt.shape[1]] += wt
                    if self._reuse_blend:
                        weights[a, b] = wt
            if self._reuse_blend:
                self._decode_grid = (rows, cols, weights, wsum)
                self._decode_grid_key = grid_key
        # Once any terminal tile is consumed its state cannot be used for
        # another window, including if a later tile raises.
        self._decoder_finished = discard_cache
        out = None
        for a, r in enumerate(rows):
            for b, c in enumerate(cols):
                check()
                cache = self._decode_tile_cache(a, b, len(rows), len(cols))
                tile_latents = x[..., r:r + t, c:c + t]
                def decode_group(i):
                    check()
                    last = discard_cache and i == n - 1 and getattr(vae, "vsr_terminal_history", False)
                    return vae.decoder(tile_latents[:, :, i:i + 1], feat_cache=TerminalHistory(cache) if last else cache,
                                       feat_idx=[0], first_chunk=first0 and i == 0)
                if getattr(vae, "vsr_stream_blend", False):
                    wt = weights[a, b] if self._reuse_blend else wr[a][:, None] * wc[b][None, :]
                    if out is None:
                        frames = 4 * n - (3 if first0 else 0)
                        out = torch.zeros(x.shape[0], vae.config.out_channels, frames,
                                          h * 8, w * 8, device=x.device)
                    offset = 0
                    for i in range(n):
                        chunk = decode_group(i).float()
                        end = offset + chunk.shape[2]
                        out[:, :, offset:end, r * 8:r * 8 + wt.shape[0],
                            c * 8:c * 8 + wt.shape[1]].add_(chunk * wt)
                        offset = end
                        del chunk
                else:
                    d = torch.cat([decode_group(i) for i in range(n)], dim=2).float()
                if discard_cache:
                    # All new latents for this tile have been consumed. No later
                    # window needs the updated convolution state on the host.
                    cache.clear()
                else:
                    self._tile_done("dec", (a, b))
                if getattr(vae, "vsr_stream_blend", False):
                    continue
                if out is None:
                    out = torch.zeros(*d.shape[:3], h * 8, w * 8, device=x.device)
                wt = weights[a, b] if self._reuse_blend else wr[a][:, None] * wc[b][None, :]
                region = out[..., r * 8:r * 8 + d.shape[-2], c * 8:c * 8 + d.shape[-1]]
                # cat() owns this tile's storage. Keep multiply and add as two
                # operations to preserve rounding while reusing that storage.
                if self._reuse_blend and wt.dtype == d.dtype:
                    region.add_(d.mul_(wt))
                else:
                    region.add_(d * wt)
                del d
        self.latents_decoded += n
        if self._reuse_blend:
            return out.div_(wsum).clamp_(-1, 1)
        return (out / wsum).clamp(-1, 1)
