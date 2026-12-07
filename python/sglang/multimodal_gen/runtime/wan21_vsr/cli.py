"""Native single-file/directory restore and fixed-student HTTP service."""

import argparse
import json
from pathlib import Path

from .output_format import VIDEO_SUFFIXES, metadata_path, output_suffix


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for command in ("restore", "serve"):
        s = sub.add_parser(command)
        for name in ("model_path", "lora_dir", "base_transformer"):
            s.add_argument("--" + name.replace("_", "-"), "--" + name, required=True)
        s.add_argument("--train-args", "--train_args")
        for name, default, choices in (
            ("vae_cache_offload", "auto", ["auto", "cpu", "none"]),
            ("vae_stream_tiling", "none", ["none", "decode"]),
        ):
            s.add_argument(
                "--" + name.replace("_", "-"),
                "--" + name,
                default=default,
                choices=choices,
            )
        for name, default in (
            ("vae_tile", 960),
            ("vae_tile_overlap", 128),
            ("infer_chunk_tokens", 28800),
        ):
            s.add_argument(
                "--" + name.replace("_", "-"), "--" + name, type=int, default=default
            )
        s.add_argument(
            "--dit-layerwise-offload",
            action=argparse.BooleanOptionalAction,
            default=True,
        )
        s.add_argument("--dit-offload-prefetch-size", type=float, default=1)
        s.add_argument(
            "--pin-cpu-memory", action=argparse.BooleanOptionalAction, default=True
        )
        if command == "serve":
            s.add_argument("--host", default="127.0.0.1")
            s.add_argument("--port", type=int, default=30000)
            s.add_argument("--output", default="outputs")
        else:
            s.add_argument("--input", required=True)
            s.add_argument("--output", required=True)
            s.add_argument(
                "--output-format",
                "--output_format",
                choices=("source", "mp4"),
                default="source",
                help="Output container (default: match each input)",
            )
            s.add_argument("--overwrite", action="store_true")
            s.add_argument("--target-size", "--target_size")
            s.add_argument("--scale", type=float)
            s.add_argument("--max-frames", "--max_frames", type=int)
            s.add_argument("--seed", type=int, default=42)
            s.add_argument(
                "--color-fix",
                "--color_fix",
                choices=["mean_std", "mean", "none"],
                default="mean_std",
            )
            s.add_argument(
                "--color-fix-max-gain", "--color_fix_max_gain", type=float, default=1.5
            )
            s.add_argument("--crf", type=float, default=12)
            s.add_argument("--x264-preset", "--x264_preset", default="slow")
            s.add_argument("--video-bitrate", "--video_bitrate")
            s.add_argument("--no-audio", "--no_audio", action="store_true")
    return p


def collect_jobs(input_path, output_path, output_format="source"):
    src, dst = Path(input_path).resolve(), Path(output_path).resolve()
    if src.is_file():
        if dst.is_dir():
            dst = dst / src.name
        jobs = [(src, dst.with_suffix(output_suffix(src, output_format)))]
    elif src.is_dir():
        if dst.is_file() or (not dst.is_dir() and dst.suffix.lower() in VIDEO_SUFFIXES):
            raise ValueError("Directory input requires a directory output")
        jobs = [
            (p, dst / p.relative_to(src).with_suffix(output_suffix(p, output_format)))
            for p in sorted(src.rglob("*"))
            if p.is_file()
            and p.suffix.lower() in VIDEO_SUFFIXES
            and not p.name.startswith(".")
            and dst not in p.parents
        ]
    else:
        raise ValueError(f"Input does not exist: {src}")
    seen = set()
    for source, target in jobs:
        if target in seen or metadata_path(target) in seen:
            raise ValueError(f"Output path collision: {target}")
        if source == target:
            raise ValueError("Input and output must differ")
        seen.update((target, metadata_path(target)))
    if not jobs:
        raise ValueError("No video inputs found")
    return jobs


def main(argv=None):
    args = parser().parse_args(argv)
    from sglang.multimodal_gen.configs.pipeline_configs.wan21_vsr import (
        Wan21VSRPipelineConfig,
    )
    from .api import Wan21VSR, make_server_args

    keys = (
        "lora_dir",
        "base_transformer",
        "train_args",
        "vae_cache_offload",
        "vae_stream_tiling",
        "vae_tile",
        "vae_tile_overlap",
        "infer_chunk_tokens",
    )
    config = Wan21VSRPipelineConfig(**{k: getattr(args, k) for k in keys})
    offload = dict(
        dit_layerwise_offload=args.dit_layerwise_offload,
        dit_offload_prefetch_size=args.dit_offload_prefetch_size,
        pin_cpu_memory=args.pin_cpu_memory,
    )
    if args.command == "serve":
        from sglang.multimodal_gen.runtime.launch_server import launch_server

        launch_server(
            make_server_args(
                args.model_path,
                config,
                args.output,
                host=args.host,
                port=args.port,
                **offload,
            )
        )
        return 0
    jobs = collect_jobs(args.input, args.output, args.output_format)
    kwargs = {
        k: getattr(args, k)
        for k in (
            "target_size",
            "scale",
            "max_frames",
            "seed",
            "color_fix",
            "color_fix_max_gain",
            "crf",
            "x264_preset",
            "video_bitrate",
            "overwrite",
            "output_format",
        )
    }
    kwargs["preserve_audio"] = not args.no_audio
    results, pending = [], []
    for source, target in jobs:
        if target.exists() and not args.overwrite:
            # Only committed, readable videos are skippable. A broken output is an error.
            from .video_io_ffmpeg import probe_video

            meta = probe_video(str(target))
            if meta["num_frame"] <= 0:
                raise ValueError(f"Invalid existing output: {target}")
            results.append(
                dict(input=str(source), output=str(target), status="skipped")
            )
        else:
            pending.append((source, target))
    if pending:
        with Wan21VSR(
            args.model_path, config, str(Path(args.output).parent), **offload
        ) as restorer:
            for source, target in pending:
                try:
                    result = restorer.restore(source, target, **kwargs)
                    results.append(
                        dict(input=str(source), output=result, status="completed")
                    )
                except Exception as error:
                    results.append(
                        dict(
                            input=str(source),
                            output=str(target),
                            status="failed",
                            error=str(error),
                        )
                    )
    print(json.dumps(results, indent=2))
    return int(any(item["status"] == "failed" for item in results))


if __name__ == "__main__":
    raise SystemExit(main())
