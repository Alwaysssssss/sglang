# SPDX-License-Identifier: Apache-2.0
"""Run the released H3 VAE tiles on the local DiT GPUs of one serial worker."""

from contextlib import contextmanager
from copy import deepcopy

import torch


class _TileGraph:
    """One fixed-shape tile, never a whole video or a cached prediction."""

    def __init__(self, function, shape, dtype, stream):
        self.input = torch.zeros(shape, dtype=dtype, device=stream.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            # Warm cuDNN, cuBLAS and Triton outside graph capture.
            function(self.input)
            stream.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            self.graph.capture_begin()
            try:
                self.output = function(self.input)
            finally:
                self.graph.capture_end()
        self.function = function

    def matches(self, tile):
        return tile.shape == self.input.shape and tile.dtype == self.input.dtype

    def run(self, tile):
        if not self.matches(tile):
            return self.function(tile)
        self.input.copy_(tile)
        self.graph.replay()
        # The graph will overwrite this buffer on the next replay.
        return self.output.clone()


def _replica(module, rank):
    # Copy directly to each peer. A temporary second VAE on GPU 0 can exceed
    # its memory budget. deepcopy also rebinds the installed fused methods.
    memo = {
        id(p): torch.nn.Parameter(p.to(rank, non_blocking=True), requires_grad=False)
        for p in module.parameters()
    }
    memo.update({id(b): b.to(rank, non_blocking=True) for b in module.buffers()})
    return deepcopy(module, memo)


def _broadcast(models, size, *, encoder_only=False):
    """Double the ready prefix each round, with at most one send per GPU."""
    if not models:
        raise ValueError("VAE broadcast requires a source model")
    while len(models) < size:
        width = len(models)
        pairs = min(width, size - width)
        try:
            for src in range(pairs):
                dst = width + src
                with torch.cuda.device(dst):
                    model = models[src][:1] if encoder_only else models[src]
                    models.append(_replica(model, dst))
        finally:
            # PyTorch peer copies use both devices' current streams. Join the
            # whole round before forwarding a replica or starting graph capture.
            for src in range(pairs):
                torch.cuda.current_stream(src).synchronize()
                torch.cuda.current_stream(width + src).synchronize()


def _drop_hooks(replica):
    # The per-instance fused methods retain their own module and parameters.
    # Break those cycles only on discarded peers, after all graphs are reset.
    for module in replica.modules():
        for name in ("forward", "_run_block"):
            if getattr(vars(module).get(name), "__self__", None) is module:
                delattr(module, name)


class ParallelVAE:
    """Only replace tile evaluation. H3 owns the posterior and normalization."""

    windows = 1
    split = False
    stream_chunk = None

    def __init__(self, vae, size, *, split=False, decode_size=None, windows=1):
        if not 2 <= size <= torch.cuda.device_count():
            raise ValueError("Parallel VAE requires at least two visible GPUs")
        if decode_size is not None and (
            not split or not 2 <= decode_size <= torch.cuda.device_count()
        ):
            raise ValueError(
                "A fixed decoder width requires split VAE and visible GPUs"
            )
        if windows not in (1, 2):
            raise ValueError("Expected one or two concurrent VAE windows")
        if (
            vae.cpu_offload
            or not vae.use_tiling
            or vae.encode_parallel
            or vae.decode_parallel
            or vae.quant_scheme
            or next(vae.parameters()).device.index != 0
            or (vae.clip_length, vae.token_drop, vae.tokens_chunk_size) != (17, 3, 5)
            or any(name in vars(vae) for name in ("_encode", "_encode_clip", "_decode"))
        ):
            raise ValueError("Expected a resident, tiled H3 VAE on GPU 0")
        self.vae = vae
        self.size = self.capacity = size
        self.split = split
        self.decode_size = decode_size
        self.windows = windows
        self._models = []
        # A fresh capture stream can leave another cuBLAS workspace behind
        # after each DiT handoff. Keep one stream per device for this worker.
        self._capture_streams = {}
        self.encoders = []
        self.images = []
        self.decoders = []
        self.stats = {"devices": size, "encode_tiles": 0, "decode_tiles": 0}
        if split:
            self.stats["decode_devices"] = decode_size or size
        if windows != 1:
            self.stats["windows"] = windows

    @torch.no_grad()
    def install(self):
        # Initial preload budgets for both phases. After the first handoff
        # a split worker always owns exactly one phase at a time.
        self._install(max(self.size, self.decode_size or 0), True, True)

    def _install(self, width, encode, decode):
        if self._models:
            raise RuntimeError("Parallel VAE already installed")
        v = self.vae
        model = torch.nn.ModuleList(
            [torch.nn.Sequential(v.encoder, v.quant_conv) if encode else None]
        )
        if decode:
            model.append(torch.nn.Sequential(v.post_quant_conv, v.decoder))
        self._models.append(model)
        try:
            _broadcast(self._models, width)
            self._capture(0)
        except BaseException:
            self.close()
            raise
        if encode:
            v._encode_clip = self._encode_clip
            if self.windows > 1:
                v._encode = self._encode
        if decode:
            v._decode = self._decode

    @torch.no_grad()
    def prepare_encode(self):
        """Finish all graph setup before starting any concurrent guide work."""
        if not self.split:
            return
        if self.encoders:
            if self.decoders:
                # The initial preload also reserved room for the decoder.
                self._discard(self.size)
                del self.vae._decode
                for rank, tile in enumerate(self.decoders):
                    model = self._models[rank]
                    torch.cuda.synchronize(rank)
                    with torch.cuda.device(rank):
                        tile.graph.reset()
                    if rank:
                        _drop_hooks(model[1])
                    del model[1]
                self.decoders.clear()
            return
        self.close()
        self._install(self.size, True, False)

    @torch.no_grad()
    def restore_decoder(self):
        """Recreate only the requested decoder replicas after denoising."""
        if not self.split:
            self.install()
            return
        self._install(self.decode_size or self.size, False, True)

    @contextmanager
    def peer_only(self):
        """Use just the already prepared peer encoders for the guide branch."""
        if len(self.encoders) < 2:
            raise RuntimeError("Guide offload requires prepared VAE peers")
        encoders = self.encoders
        self.encoders = encoders[1:]
        try:
            yield
        finally:
            self.encoders = encoders

    def _capture(self, start):
        decoder_stats = getattr(self.vae.decoder, "_faceswap_decoder_stats", None)
        # Capture under the same cuDNN settings used by seed_all at inference.
        with torch.backends.cudnn.flags(
            enabled=torch.backends.cudnn.enabled,
            benchmark=False,
            deterministic=True,
            allow_tf32=torch.backends.cudnn.allow_tf32,
        ):
            for rank in range(start, len(self._models)):
                with torch.cuda.device(rank):
                    if rank not in self._capture_streams:
                        self._capture_streams[rank] = torch.cuda.Stream()
                    stream = self._capture_streams[rank]
                    model = self._models[rank]
                    if model[0] is not None:
                        for length, graphs in ((17, self.encoders), (1, self.images)):
                            graphs.append(
                                _TileGraph(
                                    model[0],
                                    (1, 3, length, 256, 256),
                                    torch.float32,
                                    stream,
                                )
                            )
                    if len(model) == 1:
                        continue
                    decoder = model[1]
                    if decoder_stats:
                        # Each replica has its own deepcopy of the hooks. Keep
                        # accounting on the primary, excluding warmup/capture.
                        decoder[1]._faceswap_decoder_stats = decoder_stats
                        before = decoder_stats.copy()
                    self.decoders.append(
                        _TileGraph(decoder, (1, 24, 7, 16, 16), torch.float16, stream)
                    )
                    if decoder_stats:
                        if decoder_stats["fallbacks"] != before["fallbacks"]:
                            raise RuntimeError("Unexpected VAE graph decoder fallback")
                        decoder_stats.update(before)

    @torch.no_grad()
    def select_width(self, frames, canvas):
        """Choose a worker prefix before any request thread touches the graphs."""
        v = self.vae
        height, width = canvas
        ys = v._split_tiles(
            height, v.tile_sample_min_height, v.tile_sample_min_overlap_height
        )[0]
        xs = v._split_tiles(
            width, v.tile_sample_min_width, v.tile_sample_min_overlap_width
        )[0]
        # A 1024x576 guide has 15 tiles per window. With two workers,
        # 90 frames cost 40 decode tiles on the busiest peer, 362 cost 168.
        # The SP8 sweep includes the release and restore around denoising.
        windows = (frames - v.frame_overlap) // v.clip_length
        work = windows * ((len(xs) * len(ys) + 1) // 2)
        width = 2 if work < 40 else 4 if work < 120 else 8
        self.resize(min(width, self.capacity))

    @torch.no_grad()
    def resize(self, size):
        """Resize for input encoding. The post-DiT install restores all decoders."""
        # The initial DiT preload budgets for the maximum number of replicas.
        # A smaller job can therefore grow back without evicting live weights.
        if not (self._models or self.split) or not 2 <= size <= self.capacity:
            raise ValueError("VAE resize requires an installed group and a valid width")
        if size == self.size:
            return
        # A split worker can still own the previous job's decoder or be
        # empty after a failed capture. In both cases defer encoder setup
        # until prepare_encode, after choosing the width.
        if self.encoders and size < self.size:
            self._discard(size)
        elif self.encoders:
            try:
                # The next handoff to DiT drops every peer. Copying decoder
                # weights here would discard them without a single replay.
                _broadcast(self._models, size, encoder_only=True)
                self._capture(self.size)
            except BaseException:
                self._discard(self.size)
                raise
        self.size = size
        self.stats["devices"] = size
        if self.split:
            self.stats["decode_devices"] = self.decode_size or size

    def close(self):
        for name in ("_encode", "_encode_clip", "_decode"):
            if getattr(self.vae, name) == getattr(self, name):
                delattr(self.vae, name)
        self._discard(0)

    def _discard(self, start):
        # A failed guide branch can have outstanding peer work even after
        # its caller stream has completed. Drain before destroying the graphs.
        for rank in range(start, len(self._models)):
            torch.cuda.synchronize(rank)
        for graphs in (self.encoders, self.images, self.decoders):
            for tile in graphs[start:]:
                with torch.cuda.device(tile.input.device):
                    tile.graph.reset()
            del graphs[start:]
        for replica in self._models[max(1, start) :]:
            _drop_hooks(replica)
        del self._models[start:]

    def _map(self, tiles, graphs, offset=0):
        # Enqueue every input transfer before any compute and gather only
        # after all launches. A per-tile round trip through device 0 would
        # serialize the peer streams. Never send more than two windows.
        workers = [graphs[(offset + i) % len(graphs)] for i in range(len(tiles))]
        inputs = [
            tile.contiguous().to(graph.input.device, non_blocking=True)
            for tile, graph in zip(tiles, workers)
        ]
        results = []
        for tile, graph in zip(inputs, workers):
            with torch.cuda.device(tile.device):
                results.append(graph.run(tile))
                if graphs is self.decoders and graph.matches(tile):
                    stats = getattr(self.vae.decoder, "_faceswap_decoder_stats", None)
                    if stats:
                        stats["calls"] += stats["layers"]
        return [value.to(0, non_blocking=True) for value in results]

    def _encode_clip(self, pixels):
        return self._encode_windows([pixels])[0]

    def _encode(self, pixels):
        """Batch two native 17-frame windows, then crop only the global tail."""
        v = self.vae
        length = v.clip_length
        missing = (-pixels.size(2)) % length
        if missing:
            tail = pixels[:, :, -1:].repeat(1, 1, missing, 1, 1)
            pixels = torch.cat((pixels, tail), dim=2)
        clips = pixels.split(length, dim=2)
        moments = []
        for i in range(0, len(clips), self.windows):
            moments.extend(self._encode_windows(clips[i : i + self.windows], first=i))
        return torch.cat(moments, dim=2)[:, :, : -v.token_drop]

    def _encode_windows(self, clips, first=0):
        v = self.vae
        pixels = clips[0]
        ys, hs, oy = v._split_tiles(
            pixels.size(-2), v.tile_sample_min_height, v.tile_sample_min_overlap_height
        )
        xs, ws, ox = v._split_tiles(
            pixels.size(-1), v.tile_sample_min_width, v.tile_sample_min_overlap_width
        )
        tiles = [
            clip[..., y : y + h, x : x + w]
            for clip in clips
            for y, h in zip(ys, hs)
            for x, w in zip(xs, ws)
        ]
        self.stats["encode_tiles"] += len(tiles)
        scale = v.spatial_compression_ratio
        stride = len(xs) * len(ys)
        # Advance the starting peer across bounded groups. Every rank gets
        # floor/ceil(total tiles / workers), including the final odd window.
        graphs = self.images if pixels.size(2) == 1 else self.encoders
        results = self._map(tiles, graphs, first * stride)
        return [
            v._stitch_clip(
                results[i : i + stride],
                [n // scale for n in oy],
                [n // scale for n in ox],
            )
            for i in range(0, len(results), stride)
        ]

    def _decode(self, latents):
        v = self.vae
        # Only 17k+5 frame requests have exactly 5k+2 latent frames. Leave
        # padding and tail cropping for all other layouts to LightX2V.
        clips, remainder = divmod(
            latents.size(2) - v.token_overlap, v.tokens_chunk_size
        )
        if clips < 1 or remainder:
            return type(v)._decode(v, latents)
        layout = v._spatial_tile_layout(latents)
        tiles = v._get_all_tiles(latents, clips, layout)
        self.stats["decode_tiles"] += len(tiles)
        step = v.tokens_chunk_size * v.temporal_compression_ratio
        overlap = None
        chunks = []
        emit = self.stream_chunk if self.stream_chunk is not None else chunks.append
        stride = layout.num_tiles * self.windows
        for start in range(0, len(tiles), stride):
            decoded = self._map(
                tiles[start : start + stride],
                self.decoders,
                start if self.windows > 1 else 0,
            )
            for i in range(0, len(decoded), layout.num_tiles):
                clip = v._stitch_clip(
                    decoded[i : i + layout.num_tiles],
                    layout.height_overlaps,
                    layout.width_overlaps,
                )
                chunk = clip[:, :, v.frame_pre_padding : step]
                if overlap is not None:
                    chunk = v._blend(overlap, chunk, v.frame_overlap, dim=-3)
                # No future window can change this chunk. Hold only the
                # previous clip's trailing overlap until the next blend.
                emit(chunk)
                overlap = clip[:, :, step + v.frame_pre_padding :]
            del decoded
        emit(overlap)
        return None if self.stream_chunk is not None else torch.cat(chunks, dim=2)
