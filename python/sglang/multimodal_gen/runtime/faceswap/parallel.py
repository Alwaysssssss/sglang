# SPDX-License-Identifier: Apache-2.0
"""Single-request BF16 parallelism for the packed H3 ref2av transformer.

GPU 0 owns pre-infer, noise, the scheduler and velocity history. The optional
video VAE uses the same devices before and after denoising. All SP ranks
share the same host weights, including any repacked TP shards.
"""

import logging
from itertools import accumulate
from time import perf_counter

import torch
import torch.nn.functional as F
from flash_attn import flash_attn_func

from .fused_norm import fused_norm
from .invariants import _packed_suffix
from .modulation import modulate
from .parallel_exchange import Exchange
from .parallel_weights import (
    Placement,
    ordered_indices,
    row_slices,
    shard,
    workspace_bytes,
)
from .qk_rope import _run as norm_rope
from .qk_rope import pack_qkv
from .swiglu import _swiglu

_GIB = 1 << 30


def _tiles(x, block, tile):
    # Sequence tiling preserves the full reduction axis of each TP shard.
    y = torch.empty_like(x) if len(x) > tile else None
    for start in range(0, len(x), tile):
        rows = x[start : start + tile]
        projected = rows @ block.up
        width = projected.shape[1] // 2
        activation = x.new_empty((len(rows), width))
        _swiglu[(activation.numel() // 256,)](
            activation, projected, None, None, width, 256
        )
        del projected
        if y is None:
            return activation @ block.down
        torch.mm(activation, block.down, out=y[start : start + tile])
        del activation
    return y


def _long_sp2_ffn(x, block, tile, tables, stats):
    """Fuse only long local rows, never the reduction axis or a TP slice."""
    from .swiglu import _checked_table
    from .swiglu_epilogue import GROUP_48, _check, fused_up

    if not (
        49152 <= len(x) <= 65536
        and x.is_contiguous()
        and x.dtype == torch.bfloat16
        and block.up.shape == (5376, 28672)
        and block.up.T.is_contiguous()
        and not torch.is_autocast_enabled()
    ):
        return _tiles(x, block, tile)
    key = x.device.index, len(x) % 16 == 0
    if key not in tables:
        try:
            table = _checked_table()
            _check(block.up, table, len(x), GROUP_48)
        except Exception as exc:  # noqa: BLE001 - optional self-check
            logging.getLogger(__name__).warning("Keeping tiled SP2 FFN. %s", exc)
            stats["sp_ffn_fallback"] = "self_check"
            table = None
        tables[key] = table
    if tables[key] is None:
        return _tiles(x, block, tile)
    stats["sp_ffn_calls"] += 1
    return fused_up(x, block.up.T, tables[key], GROUP_48) @ block.down


def _qkv(x, block, rotary, *, columns=None, start=0):
    wq, wk, wv = block.q, block.k, block.v
    if columns is not None:
        wq, wk, wv = wq[:, columns], wk[:, columns], wv[:, columns]
    q_freqs = tuple(f[start:] for f in rotary) if start else rotary
    q = norm_rope((x[start:] @ wq).view(len(x) - start, -1, 128), block.nq, q_freqs)
    k = norm_rope((x @ wk).view(len(x), -1, 128), block.nk, rotary)
    return q, k, (x @ wv).view(len(x), -1, 128)


def _hidden_attention(exchange, local, blocks, rotary, start):
    """Gather modulated rows before projection, then return heads to row owners."""
    lengths = [len(x) for x in local[:: exchange.tp]]
    offsets = list(accumulate(lengths, initial=0))
    if not 0 <= start <= offsets[-1]:
        raise ValueError("query_start outside the packed sequence")
    if start == offsets[-1]:
        return [x.new_empty((0, 56 // exchange.tp, 128)) for x in local]
    targets = [max(0, i - start) for i in offsets]
    # Each TP shard already owns a contiguous head range. Partition this
    # range among its SP peers, preserving the full K/V prefix on every GPU.
    width = 7168 // exchange.world
    outputs = []
    for rank, x in enumerate(exchange.gather_rows(local)):
        first = (rank // exchange.tp) * width
        with torch.cuda.device(rank):
            q, k, v = _qkv(
                x,
                blocks[rank],
                rotary[rank],
                columns=slice(first, first + width),
                start=start,
            )
            outputs.append(flash_attn_func(q[None], k[None], v[None], causal=False)[0])
            del q, k, v
    return exchange.return_heads(outputs, targets)


def _norm_out(model, pre):
    if pre.norm_out_modulation is not None:
        return pre.norm_out_modulation
    return model.post_weight.norm_out_linear.apply(F.silu(pre.temb).bfloat16())


def _project(x, post, indices, table):
    # The FP32 heads are much narrower than the 5376-wide hidden state.
    norm, vw, vb, aw, ab = post
    shift, scale = table.chunk(2, -1)
    z = F.rms_norm(x, (5376,), norm, 1e-5)
    z = (
        z * (1 + scale.index_select(0, indices)) + shift.index_select(0, indices)
    ).float()
    return torch.addmm(vb, z, vw), torch.addmm(ab, z, aw)


class ParallelDiT:
    def __init__(
        self, model, tp, sp, *, transport="torch", algorithm="ulysses", sp_tuned=False
    ):
        if algorithm not in ("ulysses", "hidden", "kv", "ring", "usp"):
            raise ValueError(f"Unknown H3 SP algorithm: {algorithm}")
        if algorithm == "usp" and (tp, sp) != (1, 4):
            raise ValueError("H3 USP requires TP=1 and SP=4")
        if algorithm != "ulysses" and sp == 1:
            raise ValueError(f"H3 {algorithm} requires sequence parallelism")
        self.algorithm = algorithm
        self.tp, self.sp = tp, sp
        self.ranks = range(tp * sp)
        if transport == "p2p":
            from .parallel_p2p import P2PExchange

            self.exchange = P2PExchange(tp, sp)
        elif transport == "torch":
            self.exchange = Exchange(tp, sp)
        else:
            raise ValueError(f"Unknown H3 SP transport: {transport}")
        self.transport = transport
        self.sp_tuned = sp_tuned
        if sp_tuned:
            from .parallel_attention import load_kernels

            if tp != 1 or sp not in (2, 4, 8) or algorithm != "ulysses":
                raise ValueError("Tuned H3 SP requires pure Ulysses SP2, SP4 or SP8")
            self.sp_kernels = load_kernels(sp)
        self.model = model
        tr = model.transformer_infer
        blocks = model.transformer_weights.blocks
        if (
            model.config["model_variant"] != "ref2av"
            or model.config["attn_type"] != "flash_attn2"
            or not model.block_offload
            or model.pre_infer.rope_freq_dim != 16
            or any(
                float(model.config.get(key, 1e-5)) != 1e-5
                for key in ("norm_eps", "qk_norm_eps", "final_norm_eps")
            )
            or (tr.num_heads, tr.head_dim, tr.hidden_size) != (56, 128, 5376)
            or len(blocks) != 50
            or tr.infer_dtype != torch.bfloat16
        ):
            raise ValueError("Parallel FaceSwap requires dense BF16 H3 ref2av with FA2")
        self.host = [[shard(b, tp, t) for b in blocks] for t in range(tp)]
        self.cached = tr.use_adaln_cache
        self.places = []
        self.ada = []
        self.resident = [{} for _ in self.ranks]

    def release_native_buffers(self) -> int:
        """Retire the unused single-GPU slots on a dedicated parallel worker."""
        model = self.model
        tr = model.transformer_infer
        release = getattr(model, "release_block_offload_buffers", None)
        manager = getattr(tr, "offload_manager", None)
        slots = getattr(model.transformer_weights, "offload_block_cuda_buffers", None)
        if (
            self.tp * self.sp <= 1
            or getattr(model, "training", False)
            or not model.block_offload
            or not callable(release)
            or getattr(tr, "resident_blocks", None) is not None
            or not getattr(manager, "need_init_first_buffer", False)
            or slots is None
            or len(slots) != 2
            or any(
                model.config.get(key)
                for key in (
                    "dit_release_block_offload_buffers",
                    "dit_disk_streaming",
                    "cpu_offload_block_contiguous",
                    "lazy_load",
                    "lora_dynamic_apply",
                    "use_compile",
                )
            )
        ):
            return 0
        # The merged host tensors are owned by self.host. Placement uses its
        # own slots, and the native block loop will never run on this worker.
        del manager, slots
        before = torch.cuda.memory_allocated(0)
        release()
        # LightX2V sets the manager to None. Its to_cpu() teardown tests
        # hasattr and would then write need_init_first_buffer on None.
        if getattr(tr, "offload_manager", False) is None:
            del tr.offload_manager
        return max(0, before - torch.cuda.memory_allocated(0))

    def preload(self):
        # Keep the primary device available for Qwen, VAE and changing canvases.
        # Only immutable checkpoint weights survive the request.
        torch.cuda.empty_cache()
        for rank in self.ranks:
            host = self.host[rank % self.tp]
            reserve = (28 if rank == 0 else 5) * _GIB
            free = torch.cuda.mem_get_info(rank)[0]
            count = max(0, (free - reserve) // host[0].size_bytes())
            for idx in ordered_indices(len(host))[:count]:
                self.resident[rank][idx] = host[idx].device_copy(rank)
        self._sync()

    def _prepare(self, rows, stats):
        # Per-rank memory check before each denoise. A new layout can change
        # both the sequence shard and full-sequence attention workspace.
        local = (rows + self.sp - 1) // self.sp
        if local * 7168 >= 2**31:
            raise ValueError("H3 shard exceeds supported rotary index range")
        self.slices = row_slices(rows, self.tp, self.sp)
        self.attention_plan = None
        self.ffn_tables = None
        if self.sp_tuned:
            from .parallel_attention import AttentionPlan

            self.attention_plan = AttentionPlan(
                self.sp, self.transport, rows, self.sp_kernels, stats
            )
            if self.sp == 2 and self.attention_plan.kernel and local >= 49152:
                self.ffn_tables = {}
                stats["sp_ffn_calls"] = 0
        self.tile = min(32768, local)
        if not self.model.prepost_resident:
            self.model.pre_weight.to_cuda()
            self.model.post_weight.to_cuda()
        w = self.model.post_weight
        post = (
            w.norm_out._get_actual_weight(),
            w.proj_out.weight,
            w.proj_out.bias,
            w.audio_proj_out.weight,
            w.audio_proj_out.bias,
        )
        self.post = {}
        layers = self.model.transformer_weights.blocks
        torch.cuda.empty_cache()
        size = self.host[0][0].size_bytes()
        budgets = []
        workspace = workspace_bytes(rows, self.tp, self.sp, self.tile, self.algorithm)
        for rank, resident in enumerate(self.resident):
            if rank % self.tp == 0:
                self.post[rank] = tuple(t.to(rank, non_blocking=True) for t in post)
            if rank:
                torch.cuda.reset_peak_memory_stats(rank)
            free = torch.cuda.mem_get_info(rank)[0] + size * len(resident)
            # Rank 0 also owns pre-infer.
            reserve = 3 * _GIB + workspace
            if not rank:
                reserve += rows * 12288
            budgets.append(free - reserve)
        self.owners = [[] for _ in self.ranks]
        self.ada = [{} for _ in self.ranks]
        # Balance total resident bytes, assigning more modulations to GPUs
        # which do not need to share memory with the other pipeline stages.
        cost = 0
        if not self.cached:
            layer = layers[0].adaln
            cost = layer.pin_weight.nbytes + layer.pin_bias.nbytes
            for i in range(len(layers)):
                r = max(
                    self.ranks, key=lambda j: budgets[j] - len(self.owners[j]) * cost
                )
                self.owners[r].append(i)
        evicted = False
        for rank, resident in enumerate(self.resident):
            budget = budgets[rank]
            fit = max(0, (budget - 3 * size) // cost) if cost else 0
            owned = self.owners[rank][:fit]
            budget -= len(owned) * cost
            count = min(len(layers), budget // size)
            keep = count if count == len(layers) else max(0, count - 2)
            while len(resident) > keep:
                resident.popitem()
                evicted = True
            for i in owned:
                layer = layers[i].adaln
                self.ada[rank][i] = (
                    layer.pin_weight.to(rank, non_blocking=True),
                    layer.pin_bias.to(rank, non_blocking=True),
                )
            self.places.append(
                Placement(self.host[rank % self.tp], rank, budget, resident)
            )
        if evicted:
            # Small freed weight allocations cannot satisfy large contiguous
            # activations. Return unused segments before any peer transfers
            # start, instead of relying on an allocation retry mid-block.
            self._sync()
            torch.cuda.empty_cache()
        stats.update(
            tp=self.tp,
            sp=self.sp,
            algorithm=self.algorithm,
            transport=self.transport,
            rows=rows,
            shard_rows=[s.stop - s.start for s in self.slices],
            preloaded_blocks=[len(g) for g in self.resident],
            resident_blocks=[len(p.fixed) for p in self.places],
            resident_adaln=[len(g) for g in self.ada],
            streamed_block_bytes_per_forward=[
                p.misses * p.host[0].size_bytes() for p in self.places
            ],
            streamed_adaln_bytes_per_forward=[
                (len(ix) - len(g)) * cost for ix, g in zip(self.owners, self.ada)
            ],
            target_only_calls=0,
            forward_s=[],
        )
        if self.algorithm == "usp":
            stats.update(ulysses_degree=2, ring_degree=2)
        self.stats = stats

    def _tables(self, pre):
        tr = self.model.transformer_infer
        if self.cached:
            tr._prepare_adaln_cache(pre)
            tables = torch.stack([tr._get_cached_adaln(i) for i in range(50)])
            return [tables.to(rank, non_blocking=True) for rank in self.ranks]
        parts = []
        inputs = F.silu(pre.temb).bfloat16()
        blocks = self.model.transformer_weights.blocks
        local_inputs = [inputs.to(rank, non_blocking=True) for rank in self.ranks]
        for rank, own in enumerate(self.ada):
            if not self.owners[rank]:
                continue
            x = local_inputs[rank]
            outputs = []
            for i in self.owners[rank]:
                if i in own:
                    weight, bias = own[i]
                else:
                    layer = blocks[i].adaln
                    weight = layer.pin_weight.to(rank, non_blocking=True)
                    bias = layer.pin_bias.to(rank, non_blocking=True)
                outputs.append(torch.addmm(bias, x, weight).view(-1, 6 * 5376))
            parts.append((self.owners[rank], torch.stack(outputs)))
        # One packed payload per owner rather than one collective per layer.
        # Reorder the tiny table on each GPU, keeping one transfer per owner.
        order = [i for ids, _ in parts for i in ids]
        inverse = torch.tensor([order.index(i) for i in range(50)], device=0)
        return [
            torch.cat(
                [part.to(r, non_blocking=True) for _, part in parts]
            ).index_select(0, inverse.to(r, non_blocking=True))
            for r in self.ranks
        ]

    def _block(self, i, hidden, indices, rotary, tables, start):
        blocks = [place.take(i) for place in self.places]
        mods, shards = [], []
        plan = self.attention_plan if i != 49 else None
        packed = plan is not None and plan.pack_heads and not start
        for rank, x in enumerate(hidden):
            with torch.cuda.device(rank):
                shift, gate, mlp, gate_ff = tables[rank][i].split(
                    (10752, 5376, 10752, 5376), dim=1
                )
                mods.append((gate, mlp, gate_ff))
                norm = fused_norm(x, blocks[rank].n1, shift, indices[rank])[1]
                if self.algorithm == "hidden":
                    shards.append(norm)
                elif packed:
                    shards.append(
                        pack_qkv(
                            norm, blocks[rank], rotary[rank], self.sp, plan.pack_heads
                        )
                    )
                else:
                    shards.append(_qkv(norm, blocks[rank], rotary[rank]))
                del norm
        if self.algorithm == "hidden":
            heads = _hidden_attention(self.exchange, shards, blocks, rotary, start)
        elif packed:
            heads = self.exchange.attend_packed(shards, plan)
            self.stats["sp_packed_blocks"] += 1
        else:
            heads = self.exchange.attend(
                shards,
                query_start=start,
                algorithm=self.algorithm,
                plan=plan,
            )
        del shards
        updates = [h.flatten(1) @ block.out for h, block in zip(heads, blocks)]
        del heads
        self.exchange.reduce(updates)
        ff = []
        for rank, update in enumerate(updates):
            if not len(update):
                hidden[rank] = hidden[rank][:0]
                ff.append(update)
                continue
            with torch.cuda.device(rank):
                gate, mlp, _ = mods[rank]
                block = blocks[rank]
                rows = indices[rank][-len(update) :]
                hidden[rank], x = fused_norm(
                    update, block.n2, mlp, rows, hidden[rank][-len(update) :], gate
                )
                if self.ffn_tables is None:
                    ff.append(_tiles(x, block, self.tile))
                else:
                    ff.append(
                        _long_sp2_ffn(x, block, self.tile, self.ffn_tables, self.stats)
                    )
                del x
        del updates, update
        self.exchange.reduce(ff)
        for rank, y in enumerate(ff):
            with torch.cuda.device(rank):
                if len(y):
                    hidden[rank] = modulate(
                        y, mods[rank][2], indices[rank][-len(y) :], hidden[rank]
                    )
                self.places[rank].release(i, blocks[rank])

    def _finish(self, pre, hidden, start):
        table = _norm_out(self.model, pre)
        work = []
        for rank, post in self.post.items():
            x = hidden[rank]
            if not len(x):
                continue
            stop = self.slices[rank].stop
            indices = pre.timestep_indices[stop - len(x) : stop].to(
                rank, non_blocking=True
            )
            work.append((x, post, indices, table.to(rank, non_blocking=True)))
        outputs = [_project(*args) for args in work]
        video = [v.to(0, non_blocking=True) for v, _ in outputs]
        audio = [a.to(0, non_blocking=True) for _, a in outputs]

        def select(parts, indices):
            packed = torch.cat(parts)
            # Target consumes only the generated suffix of either modality.
            if start:
                result = packed.index_select(0, (indices - start).clamp_min(0))
                return result.masked_fill_((indices < start)[:, None], 0)
            return packed.index_select(0, indices)

        return select(video, pre.video_indices), select(audio, pre.audio_indices)

    def forward(self, pre, start):
        if len(pre.rotary_emb) != 2 or any(
            t.shape != (len(pre.hidden_states), 96)
            or t.dtype != torch.float32
            or not t.is_contiguous()
            for t in pre.rotary_emb
        ):
            raise ValueError(
                "Parallel H3 requires contiguous FP32 rotary tables of width 96"
            )
        tables = self._tables(pre)
        hidden, indices, rotary = [], [], []
        for rank, s in enumerate(self.slices):
            hidden.append(pre.hidden_states[s].to(rank, non_blocking=True))
            indices.append(pre.adaln_indices[s].to(rank, non_blocking=True))
            # Hidden all-gather applies RoPE to global rows after projection.
            freqs = (
                pre.rotary_emb
                if self.algorithm == "hidden"
                else (t[s] for t in pre.rotary_emb)
            )
            rotary.append(tuple(t.to(rank, non_blocking=True) for t in freqs))
            self.places[rank].begin()
        for i in range(50):
            self._block(i, hidden, indices, rotary, tables, start if i == 49 else 0)
        self.stats["target_only_calls"] += int(start > 0)
        return self._finish(pre, hidden, start)

    def infer(self, inputs):
        model = self.model
        s = model.scheduler
        a, b = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        a.record()
        pre = model.pre_infer.infer(
            model.pre_weight, inputs["text_encoder_output"]["prompt_embeds"]
        )
        s.video_noise_pred, s.audio_noise_pred = self.forward(pre, self.target)
        b.record()
        self.events.append((a, b))

    def _sync(self):
        for rank in self.ranks:
            torch.cuda.synchronize(rank)

    def denoise(self, runner, image_anchor, audio_anchor):
        from .sampling import denoise

        before = perf_counter()
        self._sync()
        self.events = []
        stats = {}
        runner.denoise_stats = {"parallel": stats}
        self.target = _packed_suffix(runner.scheduler) or 0
        try:
            self._prepare(runner.scheduler.layout.sequence_length, stats)
            self._sync()
            stats["staging_s"] = perf_counter() - before
            result = denoise(runner, image_anchor, audio_anchor, infer=self.infer)
            self._sync()
            stats["forward_s"] = [a.elapsed_time(b) / 1000 for a, b in self.events]
            stats["peak_gib"] = [
                torch.cuda.max_memory_allocated(r) / _GIB for r in self.ranks
            ]
            return result
        except BaseException:
            try:
                self._sync()
            except Exception:
                logging.getLogger(__name__).exception("Failed to drain H3 CUDA streams")
            raise
        finally:
            self.places.clear()
            self.ffn_tables = self.attention_plan = None
            self.ada.clear()
            self.post = {}
            self.events.clear()
            stats["dit_s"] = perf_counter() - before
