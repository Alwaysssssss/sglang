# SPDX-License-Identifier: Apache-2.0
"""Inference-only TeaCache for the two erase checkpoints."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch


@lru_cache
def _polynomials(keys):
    data = json.loads(Path(__file__).with_name("coefficients.json").read_text())
    for key in keys:
        data = data.get(key, {})
    result = {}
    for entry in data.values():
        meta = entry["meta_data"]
        # V3 fitted these polynomials offline. Keep the coefficient rounding
        # identical, including when the threshold is near a decision boundary.
        result[meta["fit_length"]] = np.poly1d(
            np.asarray(meta["coefficients"], dtype=np.float32)
        )
    if not result:
        raise ValueError(f"No TeaCache coefficients for {keys}")
    return result


class TeaCache:
    """Cache a block residual for one prompt branch of a single temporal window."""

    def __init__(
        self, model_keys, min_skip_step, max_skip_step, threshold, max_consecutive_skip
    ):
        self.models = _polynomials(tuple(model_keys or ())) if threshold > 1e-5 else {}
        self.threshold = threshold
        self.min_step = min_skip_step
        self.max_step = max_skip_step
        self.max_skip = max_consecutive_skip
        self.calculated = 0
        self.skipped = 0
        self.clear_cache()

    def clear_cache(self):
        self.distance = 0.0
        self.previous_step = self.last_full_step = -1
        self.modulation = self.residual = None

    def current_speedup_rate(self):
        return 1 + self.skipped / max(1, self.calculated)

    def check(self, step: int, t_mod: torch.Tensor, sequence_length: int) -> bool:
        if (
            not self.models
            or self.modulation is None
            or not self.min_step <= step <= self.max_step
            or step != self.previous_step + 1
            or step - self.last_full_step > self.max_skip
        ):
            return False
        length = min(self.models, key=lambda n: abs(n - sequence_length))
        change = (t_mod - self.modulation).abs().mean() / self.modulation.abs().mean()
        self.distance += self.models[length](change.item())
        return self.distance < self.threshold

    def store_truth(self, step, t_mod, input_latent, output_latent):
        if not self.models:
            return
        self.distance = 0.0
        self.calculated += 1
        self.previous_step = self.last_full_step = step
        self.modulation = t_mod
        self.residual = output_latent - input_latent

    def update(self, t_mod, input_latent):
        output = input_latent + self.residual
        # Recompute after the BF16 addition to preserve its rounding for
        # consecutive skips, including when the input changes in between.
        self.residual = output - input_latent
        self.modulation = t_mod
        self.previous_step += 1
        self.skipped += 1
        return output
