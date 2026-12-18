# SPDX-License-Identifier: Apache-2.0
"""Shared packed H3 schedule operations. No distributed runtime is required."""

from __future__ import annotations

import torch


def expand_timesteps(
    *,
    seq_len: int,
    device: torch.device,
    base_timestep: float,
    has_base_rows: bool,
    groups: tuple[tuple[torch.Tensor, float], ...],
    inverse_indices_by_pattern: dict[tuple[int, ...], torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, tuple[int, ...]]:
    """Deduplicate in FP32 and reuse row indices within a single packed layout."""
    candidates: list[float] = []
    fill_groups: list[tuple[torch.Tensor, int]] = []
    base_slot = -1
    if has_base_rows:
        base_slot = len(candidates)
        candidates.append(float(base_timestep))
    for seq_idx, value in groups:
        if seq_idx.numel() > 0:
            fill_groups.append((seq_idx, len(candidates)))
            candidates.append(float(value))
    unique_cpu, slot_to_unique = torch.unique(
        torch.tensor(candidates, dtype=torch.float32, device="cpu"),
        sorted=True,
        return_inverse=True,
    )
    base_index = int(slot_to_unique[base_slot]) if base_slot >= 0 else 0
    pattern = tuple(slot_to_unique.tolist())
    inverse_indices = inverse_indices_by_pattern.get(pattern)
    if inverse_indices is None:
        inverse_indices = torch.full(
            (seq_len,), base_index, dtype=torch.long, device=device
        )
        for seq_idx, slot in fill_groups:
            inverse_indices.index_fill_(0, seq_idx, int(slot_to_unique[slot]))
        inverse_indices_by_pattern[pattern] = inverse_indices
    return unique_cpu, inverse_indices, pattern


@torch.inference_mode()
def update_target_rows_(
    state: torch.Tensor,
    velocity: torch.Tensor,
    *,
    sigma_t: torch.Tensor,
    sigma_curr: float,
    sigma_ratio: torch.Tensor,
    one_minus_sigma_ratio: torch.Tensor,
    denoised_scratch: torch.Tensor,
) -> None:
    torch.mul(sigma_t, velocity, out=denoised_scratch)
    torch.add(state, denoised_scratch, out=denoised_scratch)
    if sigma_curr == 0.0:
        return
    torch.mul(one_minus_sigma_ratio, denoised_scratch, out=velocity)
    torch.mul(sigma_ratio, state, out=state)
    torch.add(state, velocity, out=state)
