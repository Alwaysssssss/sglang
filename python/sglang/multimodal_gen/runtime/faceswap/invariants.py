# SPDX-License-Identifier: Apache-2.0
"""Single-device H3 attention with optional per-request reuse of immutable inputs."""

from contextlib import contextmanager

import torch
from lightx2v.common.ops.attn.flash_attn import (
    FlashAttn2Weight,
    flash_attn_varlen_func_v2,
)
from lightx2v.utils.envs import GET_DTYPE


def prefix_budget(free, rows):
    # After staging blocks, reserve the rest of the request's activations,
    # allocator headroom and output workspace. Do not consume arbitrary spare VRAM.
    reserve = (4 << 30) + rows * (152 << 10)
    return max(0, min(6 << 30, free - reserve))


def _supported(model):
    config = model.config
    return (
        config.get("model_variant") == "ref2av"
        and config.get("attn_type") == "flash_attn2"
        and config.get("feature_caching", "NoCaching") == "NoCaching"
        and not any(
            config.get(key)
            for key in (
                "seq_parallel",
                "tensor_parallel",
                "lora_dynamic_apply",
                "use_compile",
                "dit_quantized",
            )
        )
    )


def install_invariants(model):
    """Opt in only for the fixed-weight, eager ref2av execution path."""
    enabled = _supported(model)
    model._faceswap_invariants = enabled
    return enabled


def _version(tensor):
    # Qwen returns an inference tensor. The runner owns it exclusively and
    # keeps it read-only throughout this loop. Track edits on ordinary tensors.
    return None if tensor.is_inference() else tensor._version


def _target_start(model):
    """Check once on CPU that every generated row is in one packed suffix."""
    if not getattr(model, "_faceswap_last_block", False):
        return None
    tr = model.transformer_infer
    if not hasattr(tr, "_faceswap_norm"):
        return None  # The optional modulation kernel was not installed.
    from .modulation import _infer_block

    # Only the FaceSwap block knows how to consume a shorter attention output.
    if getattr(tr.infer_block, "__func__", None) is not _infer_block:
        return None
    return _packed_suffix(model.pre_infer.scheduler)


def _packed_suffix(scheduler):
    layout = getattr(scheduler, "layout_cpu", None)
    if layout is None or layout.sequence_length != scheduler.layout.sequence_length:
        return None
    audio = layout.audio_indices[layout.num_condition_audio_rows :]
    video = layout.video_indices[layout.num_condition_video_rows :]
    length = layout.sequence_length
    start = length - audio.numel() - video.numel()
    if not 0 < start < length:
        return None
    if not torch.equal(
        torch.cat((audio, video)), torch.arange(start, length, device="cpu")
    ):
        return None
    return start


def _sage_on_default_stream(kernel, q, k, v, accum, project):
    # The SageAttention 2.2 wheel in the release image mixes default-stream
    # CUDA launches with torch ops. Running it on the block offload stream
    # races the conversions. Fence both directions without blocking the host.
    current = torch.cuda.current_stream(q.device)
    default = torch.cuda.default_stream(q.device)
    default.wait_stream(current)
    try:
        with torch.cuda.stream(default):
            out = kernel(
                q[None],
                k[None],
                v[None],
                tensor_layout="NHD",
                qk_quant_gran="per_warp",
                pv_accum_dtype=accum,
            )
    finally:
        current.wait_stream(default)
    # The eager projection is the sole consumer and does not alias out.
    # Return ownership to the allocation stream before releasing out. A
    # record_stream here can defer an entire step's buffers (49 x 461 MiB).
    try:
        return project(out)
    finally:
        default.wait_stream(current)


class _RequestState:
    def __init__(self, model, stats, tables=None, output=None, *, online=False):
        self.online = online
        self.pre = model.pre_infer
        self.transformer = model.transformer_infer
        self.original_attention = self.transformer._attention
        self.sage = getattr(model, "_faceswap_sage", None)
        self.pv_accum = getattr(model, "_faceswap_pv_accum", "fp16+fp32")
        self.stats = stats
        self.bmm = None
        if getattr(model, "_faceswap_qkv_bmm", False):
            from .qkv_bmm import project, supports_rows

            if supports_rows(self.pre.scheduler.layout.sequence_length):
                self.bmm = project
            stats.update(qkv_bmm_calls=0, qkv_bmm_fallbacks=0)
        self.prompt = self.positions = self.length_key = None
        self.target_start = _target_start(model)
        # Resolve both shapes once, including the short suffix when the
        # layout permits target-only queries. Fixed tiles ignore query_rows.
        policy = getattr(model, "_faceswap_sm89", None)
        self.sm89 = self.sm89_last = policy
        if policy is not None:
            stats.update(sm89_calls=0, sm89_fallbacks=0)
            if hasattr(policy, "for_rows"):
                rows = self.pre.scheduler.layout.sequence_length
                self.sm89 = self.sm89_last = policy.for_rows(rows)
                if self.target_start is not None:
                    self.sm89_last = policy.for_rows(rows, rows - self.target_start)
                stats["sm89_wide_kv"] = self.sm89.wide_kv
                stats["sm89_static"] = getattr(self.sm89, "static", False)
                stats["sm89_variant"] = getattr(self.sm89, "variant", "base")
        self.target_output = None
        if not online and getattr(model, "_faceswap_target_output", False):
            stats.update(target_output_hits=0, target_q_hits=0)
            if self.target_start is not None:
                from .target_output import TargetOutput

                self.target_output = TargetOutput.create(
                    model, self.target_start, stats
                )
        if self.target_start is not None:
            # All H3 offload modes set block_idx from the logical loop index.
            # Device slots can be reused for several distinct layers.
            self.last_index = len(model.transformer_weights.blocks) - 1
            self.layout = self.pre.scheduler.layout
            self.query_lengths = None

        self.tables = tables
        self.prefix = self.qkv = self.start = None
        self.media = self.dynamic = None
        self.qkv_limit = 1 << 30
        self.media_reserve = 0
        if tables is not None:
            stats.update(
                worker_text_hits=0,
                worker_rope_hits=0,
                prefix_hits=0,
                prefix_bytes=0,
                full_projection_fallbacks=[],
                qkv_hits=0,
                qkv_bytes=0,
                qkv_misses=0,
            )
            if output is not None and output.get("faceswap_refined") is not None:
                self.prompt = output["prompt_embeds"]
                self.prompt_version = _version(self.prompt)
                self.weights = model.pre_weight
                self.text = output["faceswap_refined"]
                stats["worker_text_hits"] = 1
            self.start = _packed_suffix(self.pre.scheduler)
            if self.start is not None:
                self.layout = self.pre.scheduler.layout
                self.lo = self.layout.text_indices.numel()
                cpu = self.pre.scheduler.layout_cpu
                size = self.start * self.pre.hidden_size * 2
                limit = 256 << 20
                static = getattr(model, "_faceswap_partial_attention", None)
                if getattr(tables, "dynamic_prefix", False):
                    free = torch.cuda.mem_get_info()[0]
                    # In a warm worker the allocator already owns some of the
                    # workspace. Count idle, releasable blocks only once.
                    idle = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
                    limit = prefix_budget(free + idle, self.layout.sequence_length)
                    stats["prefix_budget_bytes"] = limit
                    self.qkv_limit = max(0, limit - size)
                    if static is not None:
                        self.media_reserve = (self.start - self.lo) * 56 * (128 * 2 + 4)
                if static is not None:
                    from .static_attention import StaticMedia

                    self.media = StaticMedia(static)
                    stats.update(
                        static_attention_hits=0,
                        static_attention_bytes=0,
                        static_attention_builds=0,
                    )
                if (
                    not torch.equal(
                        cpu.text_indices, torch.arange(self.lo, device="cpu")
                    )
                    or size > limit
                ):
                    self.start = None

    def _check_projection(self, name, layer, latents, count, full):
        # A different GEMM row count can change the reduction kernel. Detect
        # shape-sensitive paths on real inputs before using a compact GEMM.
        if count:
            compact = layer.apply(latents[count:].float()).to(full.dtype)
            if not torch.equal(compact, full[count:]):
                self.stats["full_projection_fallbacks"].append(name)
                return False
        return True

    def prepare_inputs(self, weights, prompt_embeds):
        pre = self.pre
        scheduler = pre.scheduler
        layout = scheduler.layout
        dtype = GET_DTYPE()
        same_text = (
            self.prompt is prompt_embeds
            and self.prompt_version == _version(prompt_embeds)
            and self.weights is weights
        )
        if layout.text_indices.numel():
            if same_text:
                self.stats["text_hits"] += 1
            else:
                text = weights.context_embedder.apply(prompt_embeds.to(dtype))
                self.text = pre._refine_text(weights, text)
                self.prompt, self.prompt_version = (
                    prompt_embeds,
                    _version(prompt_embeds),
                )
                self.weights = weights
                self.stats["text_builds"] += 1

        # Only Target.rows changes during sampling. Never carry the noisy
        # reference or guide prefix across requests, even for the same image.
        cacheable = self.start is not None and layout is self.layout
        hit = cacheable and same_text and self.prefix is not None
        nv = layout.num_condition_video_rows if hit else 0
        na = layout.num_condition_audio_rows if hit else 0
        vs = nv if hit and self.compact_video else 0
        aus = na if hit and self.compact_audio else 0
        video = weights.proj_in.apply(scheduler.video_latents[vs:].float()).to(dtype)
        audio = weights.audio_proj_in.apply(scheduler.audio_latents[aus:].float()).to(
            dtype
        )
        if hit:
            self.stats["prefix_hits"] += 1
            hidden = torch.cat((self.prefix, audio[na - aus :], video[nv - vs :]))
        else:
            hidden = video.new_zeros((layout.sequence_length, pre.hidden_size))
            if layout.text_indices.numel():
                hidden.index_copy_(0, layout.text_indices, self.text)
            hidden.index_copy_(0, layout.audio_indices, audio)
            hidden.index_copy_(0, layout.video_indices, video)
            if cacheable:
                self.compact_video = self._check_projection(
                    "video",
                    weights.proj_in,
                    scheduler.video_latents,
                    layout.num_condition_video_rows,
                    video,
                )
                self.compact_audio = self._check_projection(
                    "audio",
                    weights.audio_proj_in,
                    scheduler.audio_latents,
                    layout.num_condition_audio_rows,
                    audio,
                )
                try:
                    self.prefix = hidden[: self.start].clone()
                    self.stats["prefix_bytes"] = self.prefix.nbytes
                except torch.cuda.OutOfMemoryError:
                    self.start = self.prefix = None
                    self.stats["prefix_fallback"] = "oom"

        positions = layout.position_ids
        version = _version(positions)
        if self.positions is positions and self.position_version == version:
            self.stats["rope_hits"] += 1
        else:
            reused = False
            if self.tables is None:
                self.rotary = pre._rotary_embedding(positions)
            else:
                self.rotary, reused = self.tables.rope(pre, positions)
                self.stats["worker_rope_hits"] += int(reused)
                self.stats["rope_entries"] = len(self.tables.dit.entries)
                self.stats["rope_bytes"] = self.tables.dit.nbytes
            self.positions, self.position_version = positions, version
            self.stats["rope_hits" if reused else "rope_builds"] += 1
        return hidden, self.rotary

    def _first_qkv(self, weights, x, rotary):
        # Only the media rows BEFORE the first joint attention can be static.
        # Compare after AdaLN to handle any timestep or modulation change.
        prepare = self.transformer._prepare_qkv
        lo, hi = self.lo, self.start
        self.dynamic = None
        if self.qkv is not None:
            if self.qkv_rope is rotary and torch.equal(self.condition, x[lo:hi]):
                dynamic = prepare(
                    weights, torch.cat((x[:lo], x[hi:])), self.dynamic_rope
                )
                self.stats["qkv_hits"] += 1
                if self.media is not None:
                    self.dynamic = dynamic
                    return (
                        dynamic[0],
                        *(
                            torch.cat((t[:lo], fixed, t[lo:]))
                            for t, fixed in zip(dynamic[1:], self.qkv[1:], strict=True)
                        ),
                    )
                return tuple(
                    torch.cat((t[:lo], fixed, t[lo:]))
                    for t, fixed in zip(dynamic, self.qkv, strict=True)
                )
            self.stats["qkv_misses"] += 1
            return prepare(weights, x, rotary)
        qkv = prepare(weights, x, rotary)
        size = sum(t[lo:hi].nbytes for t in (x, *qkv))
        size += sum(t[:lo].nbytes + t[hi:].nbytes for t in rotary)
        if self.media is not None and size + self.media_reserve > self.qkv_limit:
            self.media = None
            self.stats["static_attention_fallback"] = "budget"
        if size <= self.qkv_limit:
            try:
                self.qkv_rope = rotary
                self.dynamic_rope = tuple(torch.cat((t[:lo], t[hi:])) for t in rotary)
                self.condition = x[lo:hi].clone()
                self.qkv = tuple(
                    t[lo:hi].clone(memory_format=torch.contiguous_format) for t in qkv
                )
                self.stats["qkv_bytes"] = size
            except torch.cuda.OutOfMemoryError:
                self.qkv_rope = self.dynamic_rope = self.condition = self.media = None
                self.qkv_limit = 0
                self.stats["qkv_fallback"] = "oom"
        return qkv

    def attention(self, weights, hidden_states, pre_infer_out):
        # The image's FlashAttn2Weight.apply ignores caller-provided lengths
        # for batch size one. Its >256 branch constructs two identical CUDA
        # arrays per block. Use the same varlen kernel with device-side lengths.
        length = hidden_states.shape[0]
        if (
            type(weights.calculate) is not FlashAttn2Weight
            or length <= 256
            or pre_infer_out.sequence_parallel_state is not None
        ):
            return self.original_attention(weights, hidden_states, pre_infer_out)
        tr = self.transformer
        rotary = pre_infer_out.rotary_emb
        last = (
            self.target_start is not None
            and tr.block_idx == self.last_index
            and length == self.layout.sequence_length
            and pre_infer_out.video_indices is self.layout.video_indices
            and pre_infer_out.audio_indices is self.layout.audio_indices
        )
        compact = None
        if last and self.target_output is not None:
            compact = self.target_output.prepare_qkv(weights, hidden_states, rotary)
        elif self.bmm is not None and 0 < tr.block_idx < 49 and not last:
            try:
                compact = self.bmm(tr.qkv_norm_rope, weights, hidden_states, rotary)
            except torch.cuda.OutOfMemoryError:
                # A single large output allocation can fail even when three
                # independent planes fit. Use ordinary projections until exit.
                self.bmm = None
            if compact is None:
                self.stats["qkv_bmm_fallbacks"] += 1
            else:
                self.stats["qkv_bmm_calls"] += 1
        if compact is not None:
            q, k, v = compact
        elif (
            self.start is not None
            and self.tables.cache_qkv
            and tr.block_idx == 0
            and self.lo < self.start
            and length == self.layout.sequence_length
            and isinstance(hidden_states, torch.Tensor)
            and hidden_states.dtype == torch.bfloat16
            and rotary is self.rotary
            and self.layout is self.pre.scheduler.layout
        ):
            q, k, v = self._first_qkv(weights, hidden_states, rotary)
            if self.dynamic is not None:
                dynamic, self.dynamic = self.dynamic, None
                try:
                    out = self.media.apply(self.qkv, dynamic, k, v, self.lo, self.stats)
                except (torch.cuda.OutOfMemoryError, ValueError) as exc:
                    self.media = None
                    self.stats["static_attention_fallback"] = type(exc).__name__
                    self.stats["static_attention_bytes"] = 0
                else:
                    return weights.to_out.apply(out.view(length, -1).to(tr.infer_dtype))
                # K and V already contain all rows. Recover the full query in
                # original order after releasing the partial-attention buffers.
                del dynamic
                q = torch.cat((q[: self.lo], self.qkv[0], q[self.lo :]))
        else:
            q, k, v = tr._prepare_qkv(weights, hidden_states, rotary)
        key = (length, q.device)
        if self.length_key == key:
            lengths = self.lengths
            self.stats["seqlens_hits"] += 1
        else:
            # Construct the boundary directly on the compute stream. No
            # torch.tensor(host_list, device="cuda") synchronization.
            lengths = torch.arange(2, device=q.device, dtype=torch.int32) * length
            if not self.online:
                self.lengths = lengths
                self.length_key = key
            self.stats["seqlens_builds"] += 1
        query_lengths = lengths
        if last:
            # Every target query still sees the full set of keys and values.
            if compact is None:
                q = q[self.target_start :]
            query_lengths = self.query_lengths
            if query_lengths is None:
                query_lengths = lengths.clone()
                query_lengths[1:].sub_(self.target_start)
                if not self.online:
                    self.query_lengths = query_lengths
            self.stats["last_block_hits"] += 1
            self.stats["last_block_rows"] = q.shape[0]
            self.stats["last_block_skipped_rows"] = self.target_start
        if self.sage is not None and q.shape == k.shape == v.shape:
            # The verified input is one unmasked, contiguous sequence. Leave
            # the final short-query cross attention on the original backend.
            def project(out):
                return weights.to_out.apply(out.reshape(length, -1).to(tr.infer_dtype))

            self.stats["sage_hits"] = self.stats.get("sage_hits", 0) + 1
            return _sage_on_default_stream(self.sage, q, k, v, self.pv_accum, project)
        if self.sm89 is not None:
            kernel = self.sm89_last if last else self.sm89
            if last:
                self.stats["sm89_last_wide_kv"] = getattr(kernel, "wide_kv", 0)
            out = kernel(q, k, v)
            if out is not None:
                self.stats["sm89_calls"] += 1
                return weights.to_out.apply(out.view(q.shape[0], -1).to(tr.infer_dtype))
            self.stats["sm89_fallbacks"] += 1
        out = flash_attn_varlen_func_v2(
            q,
            k,
            v,
            query_lengths,
            lengths,
            q.shape[0],
            length,
            softmax_scale=None,
            causal=False,
        ).reshape(q.shape[0], -1)
        return weights.to_out.apply(out.to(tr.infer_dtype))


@contextmanager
def online_attention(model):
    """Run FA2 and the output-only last layer without retaining any tensors."""
    stats = {
        "enabled": False,
        "seqlens_builds": 0,
        "seqlens_hits": 0,
        "last_block_hits": 0,
    }
    if not _supported(model):
        yield stats
        return
    tr = model.transformer_infer
    if "_attention" in vars(tr):
        raise RuntimeError("FaceSwap attention hook already installed")
    tr._attention = _RequestState(model, stats, online=True).attention
    try:
        yield stats
    finally:
        del tr._attention


@contextmanager
def reuse_invariants(model, tables=None, output=None):
    """Bind preprocessing, attention and optional output hooks for one request."""
    stats = {
        "enabled": getattr(model, "_faceswap_invariants", False),
        "text_builds": 0,
        "text_hits": 0,
        "rope_builds": 0,
        "rope_hits": 0,
        "seqlens_builds": 0,
        "seqlens_hits": 0,
        "last_block_hits": 0,
        "last_block_rows": 0,
        "last_block_skipped_rows": 0,
    }
    if not stats["enabled"]:
        yield stats
        return

    cache = _RequestState(model, stats, tables, output)
    pre, tr = cache.pre, cache.transformer
    if "prepare_inputs" in vars(pre) or "_attention" in vars(tr):
        raise RuntimeError("FaceSwap denoising hooks already installed")
    chain = getattr(model, "_faceswap_cross_block", False)
    if chain:
        stats["cross_block_hits"] = 0
        tr._faceswap_chain = (len(model.transformer_weights.blocks) - 1, stats)
    pre.prepare_inputs = cache.prepare_inputs
    tr._attention = cache.attention
    target = cache.target_output
    try:
        if target is not None:
            target.post.infer = target.infer
        yield stats
    finally:
        if target is not None:
            del target.post.infer
        if chain:
            del tr._faceswap_chain
        del tr._attention
        del pre.prepare_inputs
