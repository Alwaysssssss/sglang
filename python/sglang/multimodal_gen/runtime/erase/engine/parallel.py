# SPDX-License-Identifier: Apache-2.0
"""Sequence and optional two-way guidance parallelism for erase model ranks."""

import os

import torch
import torch.distributed as dist


class EraseParallel:
    """Each rank owns a contiguous slice of the video tokens and all text tokens."""

    def __init__(self):
        self.sp_size = self.cfg_size = 1
        self.sp_rank = self.cfg_rank = 0
        self.sp_group = self.cfg_group = None
        self.quantized = os.getenv("QUANT_ATTN_PROCESSOR", "true").lower() == "true"

    def initialize(self, use_cfg=False):
        world = dist.get_world_size()
        rank = dist.get_rank()
        self.cfg_size = 2 if use_cfg else 1
        if world % self.cfg_size:
            raise ValueError("Parallel guidance requires an even number of GPUs")
        self.sp_size = world // self.cfg_size
        self.cfg_rank, self.sp_rank = divmod(rank, self.sp_size)
        self.sp_group = dist.group.WORLD
        if not use_cfg:
            return
        # All ranks must create groups in the same order. Rows share the same
        # prompt and columns share the same token range across both prompts.
        for row in range(self.cfg_size):
            start = row * self.sp_size
            group = dist.new_group(list(range(start, start + self.sp_size)))
            if self.cfg_rank == row:
                self.sp_group = group
        for col in range(self.sp_size):
            group = dist.new_group([col, col + self.sp_size])
            if self.sp_rank == col:
                self.cfg_group = group

    def split(self, x):
        if x.shape[1] % self.sp_size:
            raise ValueError(
                f"Cannot split {x.shape[1]} tokens across {self.sp_size} ranks"
            )
        return x.chunk(self.sp_size, dim=1)[self.sp_rank]

    def gather(self, x):
        if self.sp_size == 1:
            return x
        shards = [
            torch.empty_like(x, memory_format=torch.contiguous_format)
            for _ in range(self.sp_size)
        ]
        dist.all_gather(shards, x.contiguous(), group=self.sp_group)
        return torch.cat(shards, dim=1)

    def gather_cfg(self, prediction):
        if self.cfg_size != 2:
            raise RuntimeError("Guidance group not enabled")
        shards = [
            torch.empty_like(prediction, memory_format=torch.contiguous_format)
            for _ in range(2)
        ]
        dist.all_gather(shards, prediction.contiguous(), group=self.cfg_group)
        return shards

    def _exchange(self, x, scatter, gather):
        # [batch, sequence, heads, dim] -> [rank, batch, ..., dim].
        # The first axis indexes the destination on send and the source on receive.
        n = self.sp_size
        if n == 1:
            return x
        if x.shape[scatter] % n:
            raise ValueError(f"Dimension {x.shape[scatter]} must be divisible by {n}")
        send = x.unflatten(scatter, (n, -1)).movedim(scatter, 0).contiguous()
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send, group=self.sp_group)
        return recv.movedim(0, gather).flatten(gather, gather + 1).contiguous()

    def attention(self, query, key, value):
        # Compute full-sequence, non-causal attention on a local subset of heads.
        # Preserve the model's FP8 accumulation mode and BF16 output.
        q, k, v = (self._exchange(t, 2, 1) for t in (query, key, value))
        if self.quantized:
            from sageattention import sageattn_qk_int8_pv_fp8_cuda

            out = sageattn_qk_int8_pv_fp8_cuda(
                q, k, v, tensor_layout="NHD", pv_accum_dtype="fp32+fp32"
            )
        else:
            from flash_attn import flash_attn_func

            out = flash_attn_func(q, k, v)
        return self._exchange(out, 1, 2)


parallel = EraseParallel()
