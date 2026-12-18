# SPDX-License-Identifier: Apache-2.0
"""Per-request dispatch for verified, unquantized H3 BF16 matrix products."""

from contextlib import ExitStack, contextmanager
from functools import partial

import torch

from .blaslt import PROJECTIONS, BlasLt, LtError, Projection, environment, shape_key


def _matching_shapes(runner, algorithms):
    from .invariants import _packed_suffix

    rows = runner.denoise_stats["rows"]
    shapes = {(rows, k, n) for k, n in PROJECTIONS}
    if getattr(runner.model, "_faceswap_last_block", False):
        start = _packed_suffix(runner.scheduler)
        if start is not None:
            # QKV still has the original length in the last block.
            shapes.update((rows - start, k, n) for k, n in PROJECTIONS[1:])
    return {
        shape: algorithms[shape_key(shape)]
        for shape in shapes
        if shape_key(shape) in algorithms
    }


def _layers(model, gpu_ffn, algorithms):
    pairs = {(k, n) for _, k, n in algorithms}
    slots = model.transformer_infer.offload_manager.cuda_buffers
    for b in slots:
        if PROJECTIONS[0] in pairs:
            yield from (b.attn.to_q, b.attn.to_k, b.attn.to_v)
        if PROJECTIONS[1] in pairs:
            yield b.attn.to_out
    # In the GPU FFN configuration the slot's FFN module is rebound per block.
    for b in model.transformer_weights.blocks if gpu_ffn else slots:
        if PROJECTIONS[2] in pairs:
            yield b.ff.in_proj
        if PROJECTIONS[3] in pairs:
            yield b.ff.out_proj


class _Dispatcher:
    def __init__(self, lt, algorithms, stats, verify):
        self.lt = lt
        self.algorithms = algorithms
        self.rows = {m for m, _, _ in algorithms}
        self.stats = stats
        self.verify = verify
        self.plans = {}

    def reject(self, key, reason):
        self.plans[key] = None
        self.stats["rejected"][key] = reason

    def apply(self, original, input_tensor):
        x = input_tensor
        if x.ndim != 2 or x.shape[0] not in self.rows:
            return original(x)
        layer = original.__self__
        weight = layer.weight
        if (
            weight is None
            or getattr(layer, "bias", None) is not None
            or layer.has_lora_branch
            or layer.has_diff
            or hasattr(layer, "weight_diff")
            or (torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad))
        ):
            return original(x)
        shape = (x.shape[0], *weight.shape)
        if shape not in self.algorithms:
            return original(x)
        key = shape_key(shape)
        if key not in self.plans:
            try:
                plan = Projection(self.lt, shape)
                candidate = plan.candidates().get(tuple(self.algorithms[shape]))
            except (LtError, AttributeError) as exc:
                self.reject(key, str(exc))
            else:
                if candidate is None:
                    self.reject(key, "algorithm_unavailable")
                else:
                    self.plans[key] = (plan, candidate)
        item = self.plans[key]
        if item is None:
            return original(x)
        plan, candidate = item
        if not plan.supports(x, weight):
            self.stats["layout_fallbacks"] += 1
            return original(x)

        # Compare the first real output of each shape, or every output during
        # validation. A rejected shape stays on the native path for this job.
        check = self.verify or key not in self.stats["verified_shapes"]
        reference = original(x) if check else None
        try:
            out = x.new_empty((x.shape[0], weight.shape[1]))
            plan.run(candidate, x, weight, out)
            if check:
                self.stats["checks"] += 1
                if not torch.equal(reference.view(torch.int16), out.view(torch.int16)):
                    self.reject(key, "bit_mismatch")
                    return reference
                if key not in self.stats["verified_shapes"]:
                    self.stats["verified_shapes"].append(key)
        except (LtError, AttributeError, torch.cuda.OutOfMemoryError) as exc:
            out = None
            self.reject(key, type(exc).__name__)
        else:
            self.stats["calls"] += 1
            return out
        return reference if check else original(x)


@contextmanager
def projection_scope(runner):
    from lightx2v.common.ops.mm.mm_weight import MMWeight

    profile = runner.execution["gemm_plan"]
    stats = runner.denoise_stats["bf16_gemm"] = {
        "calls": 0,
        "checks": 0,
        "verified_shapes": [],
        "rejected": {},
        "layout_fallbacks": 0,
    }
    algorithms = _matching_shapes(runner, profile["algorithms"])
    with ExitStack() as stack:
        if not algorithms:
            stats["fallback"] = (
                "shape_mismatch" if profile["algorithms"] else "no_winners"
            )
        else:
            try:
                lt = BlasLt(stack)
            except (OSError, AttributeError, LtError) as exc:
                stats["fallback"] = str(exc)
            else:
                if environment(lt) != profile["environment"]:
                    stats["fallback"] = "environment_mismatch"
                else:
                    dispatch = _Dispatcher(
                        lt,
                        algorithms,
                        stats,
                        runner.execution.get("verify_bf16_gemm", False),
                    )
                    for layer in _layers(
                        runner.model,
                        runner.execution_stats.get("gpu_ffn", False),
                        algorithms,
                    ):
                        if type(layer) is MMWeight and "apply" not in vars(layer):
                            layer.apply = partial(dispatch.apply, layer.apply)
                            stack.callback(delattr, layer, "apply")
        yield
