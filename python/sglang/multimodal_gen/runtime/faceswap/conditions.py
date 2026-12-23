# SPDX-License-Identifier: Apache-2.0
"""Bounded tables owned by one fixed-weight FaceSwap worker."""

import torch
from lightx2v.utils.envs import GET_DTYPE


class _RotaryCache:
    """Per-worker LRU. Only retain geometry and its rotary tables."""

    def __init__(self, limit_bytes):
        self.limit_bytes = limit_bytes
        self.entries = []
        self.nbytes = 0

    def lookup(self, key, positions=None):
        for index, entry in enumerate(self.entries):
            signature, ids, table, _ = entry
            if signature != key:
                continue
            if positions is not None and not torch.equal(ids, positions):
                continue
            if index:
                self.entries.insert(0, self.entries.pop(index))
            return table
        return None

    def remember(self, key, table, positions=None):
        size = sum(t.nbytes for t in table)
        if positions is not None:
            size += positions.nbytes
        if size > self.limit_bytes:
            return
        while len(self.entries) >= 4 or self.nbytes + size > self.limit_bytes:
            self.nbytes -= self.entries.pop()[-1]
        ids = None if positions is None else positions.clone()
        self.entries.insert(0, (key, ids, table, size))
        self.nbytes += size


class ConditionTables:
    def __init__(self, execution):
        self.refined = None
        self.dit = _RotaryCache(128 << 20)
        # FP8 projection scales can depend on the entire activation matrix.
        self.cache_qkv = execution.get("fp8_projections") != "all"
        self.dynamic_prefix = execution.get("dynamic_prefix", False)

    def refine(self, model, prompt):
        # The runner replaces this entry together with the prompt + RGB cache.
        weights = model.pre_weight
        text = weights.context_embedder.apply(prompt.to(GET_DTYPE()))
        self.refined = model.pre_infer._refine_text(weights, text)
        return self.refined

    def rope(self, pre, positions):
        # The same number of tokens can describe different 3D grids. Compare
        # actual IDs only on request entry, never on each step or block.
        key = (
            pre.rope_theta,
            pre.rope_freq_dim,
            positions.device,
            positions.dtype,
            positions.shape,
        )
        rotary = self.dit.lookup(key, positions)
        if rotary is not None:
            return rotary, True
        rotary = pre._rotary_embedding(positions)
        self.dit.remember(key, rotary, positions)
        return rotary, False

    def warm(self, runner, tags, refs):
        from lightx2v.models.networks.minimax_h3.packing import (
            audio_latent_num_frames,
            video_latent_num_frames,
        )
        from lightx2v.models.networks.minimax_h3.packing_ref2av import (
            MiniMaxH3PreparedGuide,
            build_ref2av_packed_sequence,
        )

        # Use the image's packer with shape metadata only. No dummy frames,
        # scheduler.prepare(), target RNG or guide video encoding at launch.
        frames = runner.request_num_frames
        scale = int(runner.config.get("vae_spatial_scale_factor", 16))
        f = video_latent_num_frames(frames)
        h, w = runner.request_height // scale, runner.request_width // scale
        n = audio_latent_num_frames(frames)
        guide = MiniMaxH3PreparedGuide(
            num_latent_frames=f,
            latent_height=h,
            latent_width=w,
            num_audio_latents=runner.silence[frames].shape[-1],
        )
        layout = build_ref2av_packed_sequence(
            tags.cpu(),
            refs,
            f,
            h,
            w,
            n,
            tuple(runner.config.get("patch_size", (1, 2, 2))),
            guides=[guide],
        )
        positions = layout.position_ids.to(self.refined.device, torch.float32)
        rotary, _ = self.rope(runner.model.pre_infer, positions)
        return {
            "frames": frames,
            "rows": layout.sequence_length,
            "text_rows": tags.numel(),
            "bytes": sum(t.nbytes for t in (*rotary, positions, self.refined)),
        }

    def install_decoder(self, vae):
        from lightx2v.models.video_encoders.hf.minimax_h3.video_vae import (
            MiniMaxH3VideoRotaryPosEmbed,
            MiniMaxH3VideoViTDecoder3d,
        )

        decoder = getattr(vae, "decoder", None)
        if (
            type(decoder) is not MiniMaxH3VideoViTDecoder3d
            or decoder.use_compile
            or type(decoder.rope) is not MiniMaxH3VideoRotaryPosEmbed
            or not all(
                b.infer_dtype == decoder.infer_dtype for b in decoder.transformer_blocks
            )
        ):
            return {"enabled": False}
        stats = {
            "enabled": True,
            "builds": 0,
            "hits": 0,
            "layers": len(decoder.transformer_blocks),
        }
        original = decoder.rope.forward
        shape = None
        cache = _RotaryCache(16 << 20)

        def remember_shape(module, args):
            nonlocal shape
            shape = args[0].shape if args else None

        def rotary(ids):
            nonlocal shape
            # This decoder generates normalized local F/H/W grids plus
            # zero register/class IDs, independent of tile origin and pixels.
            grid, shape = shape, None
            if grid is None or torch.is_autocast_enabled():
                return original(ids)
            rope = decoder.rope
            current = (
                grid,
                decoder.num_register_tokens,
                ids.device,
                ids.dtype,
                decoder.infer_dtype,
                rope.theta,
                rope.dim,
                rope.num_axes,
            )
            table = cache.lookup(current)
            if table is None:
                table = tuple(t.to(decoder.infer_dtype) for t in original(ids))
                cache.remember(current, table)
                stats["entries"] = len(cache.entries)
                stats["bytes"] = cache.nbytes
                stats["builds"] += 1
            else:
                stats["hits"] += 1
            return table

        decoder.register_forward_pre_hook(remember_shape)
        decoder.rope.forward = rotary
        return stats
