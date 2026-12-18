# SPDX-License-Identifier: Apache-2.0
"""Opt-in FaceSwap quality gate for non-bitwise runs, separate from parity.py.

Compare the final decoded YUV420P frames in native 8-bit sample units. The
intermediate video and PCM may change but must preserve stream metadata and
timing. The three input files, input and guide videos, and any final audio
must still pass strict parity. Frame numbers and patch coordinates start at 0.
For fast and faster runs identified by metrics.json, mean Y SSIM must exceed 0.99.
"""

import argparse
import json
import math
import subprocess
from pathlib import Path

if __package__:
    from . import parity
else:
    import parity

# Engineering limits for a small deviation, not a perceptual guarantee.
_MINIMUMS = {
    "y_psnr_db": 40.0,
    "y_ssim": 0.99,
    "worst_frame_y_psnr_db": 35.0,
    "worst_frame_y_ssim": 0.98,
}
_MAXIMUMS = {
    "y_mae": 1.0,
    "uv_mae": 1.0,
    "worst_patch_y_rmse": 12.0,
    "temporal_y_mae": 1.5,
}
DEFAULT_THRESHOLDS = {**_MINIMUMS, **_MAXIMUMS}
FAST_Y_SSIM = 0.99
_FINAL = "result.mp4"
_INTERMEDIATE = "headswap_24fps.mp4"


def _thresholds(overrides):
    limits = DEFAULT_THRESHOLDS.copy()
    for key, value in (overrides or {}).items():
        if key not in limits:
            raise ValueError(f"Unknown quality metric: {key}")
        if not math.isfinite(value) or value < 0 or ("ssim" in key and value > 1):
            raise ValueError(f"Invalid limit for {key}: {value}")
        limits[key] = float(value)
    return limits


def _psnr(mse):
    return 10 * math.log10(255**2 / mse) if mse else "inf"


def _ssim(a, b):
    """Mean luma SSIM, 8x8 uniform windows, stride 4, population moments."""
    import numpy as np

    a, b = a.astype(np.int32, copy=False), b.astype(np.int32, copy=False)
    size = min(8, *a.shape)

    def mean(x):
        blocks = np.lib.stride_tricks.sliding_window_view(x, (size, size))
        return blocks[::4, ::4].mean(axis=(-1, -2), dtype=np.float64)

    mx, my = mean(a), mean(b)
    vx, vy = mean(a * a) - mx * mx, mean(b * b) - my * my
    cov = mean(a * b) - mx * my
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    score = ((2 * mx * my + c1) * (2 * cov + c2)) / (
        (mx * mx + my * my + c1) * (vx + vy + c2)
    )
    return float(score.mean())


def _worst_patch(squared, size=64):
    """Maximum error over every valid square, including off-grid face details."""
    import numpy as np

    n = min(size, *squared.shape)
    # A 1024x576 frame may exceed 2**31 when summing squared 8-bit errors.
    integral = np.zeros((squared.shape[0] + 1, squared.shape[1] + 1), np.int64)
    inner = integral[1:, 1:]
    np.cumsum(squared, axis=1, dtype=np.int64, out=inner)
    np.cumsum(inner, axis=0, out=inner)
    sums = integral[n:, n:] - integral[:-n, n:] - integral[n:, :-n] + integral[:-n, :-n]
    index = int(sums.argmax())
    y, x = divmod(index, sums.shape[1])
    return math.sqrt(int(sums[y, x]) / (n * n)), [x, y, n, n]


def _decode(path):
    cmd = parity._FFMPEG + [
        "-threads", "2", "-i", str(path), "-map", "0:v:0", "-vsync", "0",
        "-pix_fmt", "yuv420p", "-f", "rawvideo", "-threads", "1", "-",
    ]  # fmt: skip
    return subprocess.Popen(cmd, stdout=subprocess.PIPE)


def _measure(reference, candidate, video):
    """Stream paired frames using O(width * height) pixel workspace."""
    import numpy as np

    w, h = video["width"], video["height"]
    luma = w * h
    length = luma + 2 * ((w + 1) // 2) * ((h + 1) // 2)
    rows = []
    previous = None
    with _decode(reference) as ref, _decode(candidate) as test:
        for index in range(video["frames"]):
            a, b = ref.stdout.read(length), test.stdout.read(length)
            if len(a) != length or len(b) != length:
                raise ValueError(f"Incomplete frame {index} from FFmpeg")
            a = np.frombuffer(a, np.uint8).astype(np.int32)
            b = np.frombuffer(b, np.uint8).astype(np.int32)
            x, y = a[:luma].reshape(h, w), b[:luma].reshape(h, w)
            delta = y - x
            # Compare motion residuals, retaining signs so flicker is visible.
            temporal = (
                None if previous is None else float(np.abs(delta - previous).mean())
            )
            previous = delta
            if delta.any():
                squared = delta * delta
                mse = float(squared.mean())
                ssim = _ssim(x, y)
                rmse, patch = _worst_patch(squared)
            else:
                mse, ssim, rmse, patch = 0.0, 1.0, 0.0, None
            rows.append(
                {
                    "frame": index,
                    "y_mse": mse,
                    "y_psnr_db": _psnr(mse),
                    "y_ssim": ssim,
                    "y_mae": float(np.abs(delta).mean()),
                    "uv_mae": float(np.abs(a[luma:] - b[luma:]).mean()),
                    "worst_patch_y_rmse": rmse,
                    "patch_xywh": patch,
                    "temporal_y_mae": temporal,
                }
            )
        for proc in (ref, test):
            if proc.stdout.read(1):
                raise ValueError("Unexpected extra frame data from FFmpeg")
            if proc.wait():
                raise subprocess.CalledProcessError(proc.returncode, proc.args)

    def average(key):
        values = [r[key] for r in rows if r[key] is not None]
        return math.fsum(values) / len(values) if values else 0.0

    worst_psnr = max(rows, key=lambda r: r["y_mse"])
    worst_ssim = min(rows, key=lambda r: r["y_ssim"])
    worst_patch = max(rows, key=lambda r: r["worst_patch_y_rmse"])
    summary = {
        "y_psnr_db": _psnr(average("y_mse")),
        "y_ssim": average("y_ssim"),
        "y_mae": average("y_mae"),
        "uv_mae": average("uv_mae"),
        "temporal_y_mae": average("temporal_y_mae"),
        "worst_frame_y_psnr_db": worst_psnr["y_psnr_db"],
        "worst_frame_y_ssim": worst_ssim["y_ssim"],
        "worst_patch_y_rmse": worst_patch["worst_patch_y_rmse"],
        "worst_psnr_frame": worst_psnr["frame"],
        "worst_ssim_frame": worst_ssim["frame"],
        "worst_patch_frame": worst_patch["frame"],
        "worst_patch_xywh": worst_patch["patch_xywh"],
    }
    return summary, rows


def _audio_metadata(streams):
    return [{k: v for k, v in s.items() if k != "pcm_hash"} for s in streams]


def compare(
    reference: Path, candidate: Path, thresholds: dict | None = None, *, profile=None
) -> dict:
    """Return JSON-safe quality results. Invalid thresholds are caller errors."""
    limits = _thresholds(thresholds)
    # Keep the original limits for full/exact and unprofiled comparisons.
    metrics_path = Path(candidate) / "metrics.json"
    if profile is None and metrics_path.is_file():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        profile = (metrics.get("denoise") or {}).get("profile") or (
            metrics.get("execution") or {}
        ).get("denoise_profile")
    predictive = profile in ("fast", "faster")
    if predictive:
        limits["y_ssim"] = max(FAST_Y_SSIM, limits["y_ssim"])
    report = parity.compare(reference, candidate)
    errors = []
    report.update(
        strict_passed=report["passed"],
        thresholds=limits,
        errors=errors,
        summary={},
        strict_minimums=(
            ["y_ssim"] if predictive and limits["y_ssim"] == FAST_Y_SSIM else []
        ),
    )
    for name, item in {**report["files"], **report["videos"]}.items():
        item["strict_passed"] = item["passed"]
        if "error" in item:
            errors.append(f"{name}: {item['error']}")
        elif name == _INTERMEDIATE:
            item["passed"] = _audio_metadata(
                item["reference_audio"]
            ) == _audio_metadata(item["candidate_audio"])
            if not item["passed"]:
                errors.append(f"{name}: Audio metadata or timeline mismatch")
        elif name == _FINAL:
            if not item["audio_equal"]:
                errors.append(f"{name}: Audio mismatch")
                continue
            try:
                summary, rows = _measure(
                    Path(reference) / name, Path(candidate) / name, item["reference"]
                )
            except (OSError, subprocess.CalledProcessError, ValueError) as exc:
                errors.append(f"{name}: {exc}")
                item["passed"] = False
                continue
            report["summary"] = summary
            item["per_frame"] = rows
            item["passed"] = True
            for key, limit in limits.items():
                value = float(summary[key])
                if key in report["strict_minimums"]:
                    within, sign = value > limit, "<="
                elif key in _MINIMUMS:
                    within, sign = value >= limit, "<"
                else:
                    within, sign = value <= limit, ">"
                if not within:
                    errors.append(f"{name}: {key} {value:.6g} {sign} {limit}")
                    item["passed"] = False
        elif not item["passed"]:
            errors.append(f"{name}: Strict input mismatch")
    report["passed"] = not errors and bool(report["summary"])
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--output", type=Path, help="Save comparison JSON")
    for key, value in DEFAULT_THRESHOLDS.items():
        bound = "min" if key in _MINIMUMS else "max"
        parser.add_argument(
            f"--{bound}-{key.replace('_', '-')}",
            dest=key,
            type=float,
            default=value,
            help=f"{bound.upper()} {key}",
        )
    args = parser.parse_args(argv)
    try:
        limits = {k: getattr(args, k) for k in DEFAULT_THRESHOLDS}
        result = compare(args.reference, args.candidate, limits)
    except ValueError as exc:
        parser.error(str(exc))
    data = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
    if args.output:
        args.output.write_text(data + "\n", encoding="utf-8")
    print(data)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
