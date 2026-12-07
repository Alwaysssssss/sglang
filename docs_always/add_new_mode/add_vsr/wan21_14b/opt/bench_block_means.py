"""Compare R1 global-block means with the original padded reduction on one L40S."""

import json
import statistics

import torch
import torch.nn.functional as F

from sglang.multimodal_gen.runtime.wan21_vsr.sparse_attn import GLOBAL_BLOCK, _block_means


def reference(x, blocks):
    b, h, s, d = x.shape
    pad = blocks * GLOBAL_BLOCK - s
    padded = F.pad(x, (0, 0, 0, pad))
    sums = padded.view(b, h, blocks, GLOBAL_BLOCK, d).sum(3, dtype=torch.float32)
    counts = torch.full((blocks,), GLOBAL_BLOCK, device=x.device, dtype=torch.float32)
    counts[-1] -= pad
    return sums / counts[:, None]


@torch.no_grad()
def main():
    if torch.cuda.get_device_capability() != (8, 9):
        raise RuntimeError("This benchmark needs the SM89 inference path")
    torch.manual_seed(42)
    x = torch.randn((1, 40, 129600, 128), dtype=torch.bfloat16, device="cuda")
    blocks = (x.shape[2] + GLOBAL_BLOCK - 1) // GLOBAL_BLOCK
    implementations = {"original": reference, "optimized": _block_means}
    samples = {key: [] for key in implementations}
    peaks = {}
    # Include a wider exponent range to expose changes in FP32 summation order.
    for spread in (0, 20):
        if spread:
            exponents = torch.randint(-spread, spread, x.shape, device=x.device, dtype=torch.int8)
            x.mul_(torch.exp2(exponents.to(x.dtype)))
            del exponents
        expected = reference(x, blocks).view(torch.int32)
        assert torch.equal(expected, _block_means(x, blocks).view(torch.int32))
        del expected
    for trial in range(6):
        order = list(implementations)
        if trial % 2:
            order.reverse()
        for key in order:
            start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
            start.record()
            result = implementations[key](x, blocks)
            stop.record()
            stop.synchronize()
            peaks[key] = torch.cuda.max_memory_allocated() - before
            if trial:
                samples[key].append(start.elapsed_time(stop))
            del result
    print(json.dumps(dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                          shape=list(x.shape), equal_fp32_bits=True, milliseconds=samples,
                          median_ms={k: statistics.median(v) for k, v in samples.items()},
                          peak_extra_bytes=peaks), indent=2))


if __name__ == "__main__":
    main()
