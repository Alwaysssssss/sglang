# SPDX-License-Identifier: Apache-2.0
"""Measure disjoint H3 operations in an extra forward of the offline block sweep."""

from collections import defaultdict
from contextlib import ExitStack
from unittest.mock import patch


def profile_step(model, inputs, *, group_ffn=False):
    import torch
    from runtime.faceswap import invariants, modulation, swiglu

    spans = defaultdict(list)
    seen = set()

    def track(obj, attr, key):
        if (id(obj), attr) in seen:
            return
        seen.add((id(obj), attr))
        original = getattr(obj, attr)

        def measured(*args, **kwargs):
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            result = original(*args, **kwargs)
            end.record()
            spans[key].append((begin, end))
            return result

        stack.enter_context(patch.object(obj, attr, measured))

    with ExitStack() as stack:
        weights = model.transformer_weights
        slots = getattr(weights, "offload_block_cuda_buffers", None) or ()
        for block in (*weights.blocks, *slots):
            for key in ("to_q", "to_k", "to_v", "to_out"):
                track(getattr(block.attn, key), "apply", "attention_projections")
            for key in ("norm_q", "norm_k"):
                track(getattr(block.attn, key), "apply", "qk_norm")
            track(block.attn.rope, "apply", "rope")
            if not group_ffn:
                for key in ("in_proj", "out_proj"):
                    track(getattr(block.ff, key), "apply", "mlp_projections")
        tr = model.transformer_infer
        if manager := getattr(tr, "_faceswap_prefetch", None):
            track(manager, "wait_ready", "wait_adaln")
            track(manager, "wait_attention", "wait_attention")
            track(manager, "wait_ffn", "wait_ffn")
        elif hasattr(getattr(tr, "offload_manager", None), "wait_ready"):
            track(tr.offload_manager, "wait_ready", "wait_block")
        if tr.use_fused_qkv_norm_rope:
            track(tr.qkv_norm_rope, "apply", "qk_rope")
        track(invariants, "flash_attn_varlen_func_v2", "flash_attention")
        track(modulation, "modulate", "modulation")
        if group_ffn:
            # Wrapping MMWeight.apply would disable the tiled FFN fast path.
            track(tr, "_ff", "ffn")
        else:
            track(swiglu, "_activate", "swiglu")
        track(model, "infer", "forward")
        torch.cuda.synchronize()
        model.infer(inputs)
        torch.cuda.synchronize()
    # The copy stream overlaps computation. Do not add H2D copy durations.
    times = {
        name: sum(a.elapsed_time(b) for a, b in pairs) for name, pairs in spans.items()
    }
    forward = times.pop("forward")
    times["other_and_waits"] = forward - sum(times.values())
    return {
        "forward_ms": forward,
        "ms": times,
        "calls": {k: len(v) for k, v in spans.items()},
    }
