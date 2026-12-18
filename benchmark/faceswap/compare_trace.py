# SPDX-License-Identifier: Apache-2.0
"""Check all 29 post-update H3 latent fingerprints from two files or job directories."""

import argparse
import json
import re
from pathlib import Path

_MODALITIES = ("video", "audio")


def _load(path):
    if path.is_dir():
        path = path / "latents.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    steps = data.get("steps") if isinstance(data, dict) else None
    if not isinstance(steps, list) or len(steps) != 29:
        raise ValueError(f"Expected 29 steps in {path}")
    for i, row in enumerate(steps, 1):
        if not isinstance(row, dict) or row.get("step") != i:
            raise ValueError(f"Expected step {i} in {path}")
        for key in _MODALITIES:
            entry = row.get(key)
            if (
                not isinstance(entry, dict)
                or not isinstance(entry.get("shape"), list)
                or not entry["shape"]
                or any(type(n) is not int or n <= 0 for n in entry["shape"])
                or not isinstance(entry.get("dtype"), str)
                or not entry["dtype"].startswith("torch.")
                or not isinstance(entry.get("sha256"), str)
                or not re.fullmatch("[0-9a-f]{64}", entry["sha256"])
            ):
                raise ValueError(f"Invalid {key} fingerprint at step {i} in {path}")
    return steps


def compare(reference, candidate):
    """Fail closed on missing, truncated or malformed traces."""
    try:
        expected = _load(Path(reference))
        actual = _load(Path(candidate))
    except (OSError, ValueError) as exc:
        return {"passed": False, "error": str(exc)}
    differences = {
        key: [
            a["step"] for a, b in zip(expected, actual, strict=True) if a[key] != b[key]
        ]
        for key in _MODALITIES
    }
    first = min((i for steps in differences.values() for i in steps), default=None)
    return {
        "passed": first is None,
        "steps": len(expected),
        "first_different_step": first,
        "different_steps": differences,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--output", type=Path, help="Optional JSON report")
    args = parser.parse_args()
    report = compare(args.reference, args.candidate)
    summary = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(summary + "\n", encoding="utf-8")
    print(summary)
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
