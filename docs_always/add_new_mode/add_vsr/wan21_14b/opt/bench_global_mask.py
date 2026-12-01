"""Compare forward-only BlockMask representations at the Wan21 2K shape."""
import json
import statistics

import torch
from torch.nn.attention.flex_attention import BlockMask, flex_attention


@torch.no_grad()
def main():
    device = "cuda"
    heads, seq_len, head_dim, block = 40, 129600, 128, 128
    n_blocks = (seq_len + block - 1) // block
    keep = round(0.1 * n_blocks)
    torch.manual_seed(42)
    scores = torch.rand(1, heads, n_blocks, n_blocks, device=device)
    scores.diagonal(dim1=-2, dim2=-1).fill_(float("inf"))
    indices = scores.topk(keep, dim=-1).indices.sort(-1).values.int()
    del scores
    counts = torch.full(indices.shape[:-1], keep, dtype=torch.int32, device=device)
    q, k, v = [torch.randn(1, heads, seq_len, head_dim, device=device,
                           dtype=torch.bfloat16) for _ in range(3)]
    attn = torch.compile(flex_attention, dynamic=True)

    def make_mask(mode):
        ids = indices
        if mode != "compact":
            ids = torch.zeros(*counts.shape, n_blocks, dtype=torch.int32, device=device)
            ids[..., :keep].copy_(indices)
        return BlockMask.from_kv_blocks(
            counts, ids, BLOCK_SIZE=block, seq_lengths=(seq_len, seq_len),
            compute_q_blocks=mode == "baseline",
        )

    def forward(mask):
        return attn(q, k, v, block_mask=mask)

    def timed(fn):
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        result = fn()
        stop.record()
        stop.synchronize()
        return result, start.elapsed_time(stop)

    modes = ("baseline", "forward_only", "compact")
    rows = {mode: {"mask_ms": [], "attention_ms": []} for mode in modes}
    reference = None
    for mode in modes:
        mask = make_mask(mode)
        out = forward(mask)
        if reference is None:
            reference = out
        rows[mode]["bf16_bitwise_equal"] = torch.equal(
            reference.view(torch.int16), out.view(torch.int16)
        )
        del mask, out
    for r in range(5):
        for mode in modes[r % 3:] + modes[:r % 3]:
            before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            mask, build_ms = timed(lambda: make_mask(mode))
            rows[mode]["mask_peak_delta_bytes"] = max(
                rows[mode].get("mask_peak_delta_bytes", 0),
                torch.cuda.max_memory_allocated() - before,
            )
            out, attn_ms = timed(lambda: forward(mask))
            rows[mode]["mask_ms"].append(build_ms)
            rows[mode]["attention_ms"].append(attn_ms)
            del out, mask
    for row in rows.values():
        row["median_build_plus_attention_ms"] = statistics.median(
            a + b for a, b in zip(row["mask_ms"], row["attention_ms"])
        )
    print(json.dumps(dict(torch=torch.__version__, gpu=torch.cuda.get_device_name(),
                          shape=list(q.shape), seed=42, selected_blocks=keep,
                          results=rows), indent=2), flush=True)


if __name__ == "__main__":
    main()
