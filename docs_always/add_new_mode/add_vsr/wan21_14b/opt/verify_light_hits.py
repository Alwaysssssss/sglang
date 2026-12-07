"""Count lightweight kernel calls alongside a native alignment trace."""
import argparse
from collections import Counter
import functools
import json
from pathlib import Path


def install(mode):
    from sglang.multimodal_gen.runtime.wan21_vsr import fp8_ffn, trace, transformer_wan

    counts = Counter()
    lengths = Counter()
    if mode == "fold-text":
        processor = transformer_wan.WanAttnProcessor
        original = processor.__call__

        @functools.wraps(original)
        def attention(self, attn, hidden_states, encoder_hidden_states=None, *args, **kwargs):
            result = original(self, attn, hidden_states, encoder_hidden_states, *args, **kwargs)
            if encoder_hidden_states is not None:
                kv = kwargs.get("projected_kv")
                if kv is not None and len(kv) == 5:
                    counts["folded_chunks"] += 1
                    lengths[int(kv[0].shape[1])] += 1
                else:
                    counts["unfolded_chunks"] += 1
            return result

        processor.__call__ = attention
    elif mode in ("fp8-all", "fp8-last"):
        original = fp8_ffn.prepare_ffn

        @functools.wraps(original)
        def prepare(ffn):
            run, weights = original(ffn)
            counts["fp8_blocks"] += 1

            def execute(*args):
                result = run(*args)
                counts["fp8_chunks"] += 1
                return result

            return execute, weights

        fp8_ffn.prepare_ffn = prepare
    else:
        raise ValueError(f"Unsupported light mode {mode}")

    original_emit = trace.Trace.emit

    @functools.wraps(original_emit)
    def emit(self, name, value):
        if name == "velocity":
            entry = dict(step=self.counts.get(name, 0), mode=mode,
                         counts=dict(counts), folded_text_lengths=dict(lengths))
            with (self.directory / "light-hits.jsonl").open("a") as stream:
                stream.write(json.dumps(entry) + "\n")
            counts.clear()
            lengths.clear()
        return original_emit(self, name, value)

    trace.Trace.emit = emit


def verify(path, mode, steps=15):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if steps <= 0 or len(rows) != steps or any(row["step"] != i or row["mode"] != mode
                                                for i, row in enumerate(rows)):
        raise ValueError(f"Expected {steps} ordered DiT steps from the 2K clip")
    for row in rows:
        counts = row["counts"]
        if mode == "fold-text":
            # Some layers can validly decline folding. Count those explicitly.
            valid = counts.get("folded_chunks", 0) > 0
            valid &= counts.get("unfolded_chunks", 0) + counts.get("folded_chunks", 0) == 200
        else:
            blocks = 40 if mode == "fp8-all" else 1
            valid = counts.get("fp8_blocks", 0) == blocks and counts.get("fp8_chunks", 0) == blocks * 5
        if not valid:
            raise ValueError(f"Light path did not cover the expected 2K workload: {row}")


def verify_combined(path, steps, chunks_per_block):
    """Verify actual combined execution in a fresh 2K single-worker hits file."""
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if steps <= 0 or len(rows) != steps or len({row["pid"] for row in rows}) != 1:
        raise ValueError(f"Expected {steps} completed DiT calls from one worker, got {len(rows)}")
    totals = Counter()
    for i, row in enumerate(rows):
        blocks = row["blocks"]
        if row["step"] != i or len(blocks) != 40:
            raise ValueError(f"Unexpected forward order or layer count at step {i}")
        for index, block in enumerate(blocks):
            if block["fp8_chunks"] != chunks_per_block or block["standard_ffn_chunks"] != 0:
                raise ValueError(f"FP8 coverage mismatch at step {i} layer {index}: {block}")
            # The initial patch projection is transposed; the later residuals are contiguous.
            expected_fused = index != 0
            if block["fused_norm1"] != expected_fused or block["input_contiguous"] != expected_fused:
                raise ValueError(f"Norm1 coverage mismatch at step {i} layer {index}: {block}")
            totals["fp8_blocks"] += 1
            totals["fp8_chunks"] += block["fp8_chunks"]
            totals["fused_norm1"] += int(block["fused_norm1"])
            totals["fallback_norm1"] += int(not block["fused_norm1"])
    return {"steps": steps, **totals}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["fp8-all", "fp8-last", "fold-text", "fp8-all-norm1"])
    parser.add_argument("--check", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=15)
    parser.add_argument("--chunks-per-block", type=int, choices=[3, 5, 9], default=5,
                        help="Expected combined FP8 FFN calls per block in the 2K bucket")
    args = parser.parse_args()
    if args.mode == "fp8-all-norm1":
        print(json.dumps(verify_combined(args.check, args.steps, args.chunks_per_block)))
    else:
        verify(args.check, args.mode, args.steps)
