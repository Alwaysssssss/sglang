"""Export a fixed video instance seed from a saved NPZ benchmark artifact."""

import argparse
import io
from pathlib import Path
from zipfile import ZipFile

if __package__:
    from .common import file_record, read_json, sha256, utc_now, write_json
else:
    from common import file_record, read_json, sha256, utc_now, write_json


def main():
    import numpy as np
    from PIL import Image

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--frame", required=True, type=int)
    parser.add_argument("--object-id", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.suffix.lower() != ".png":
        parser.error("output must have a .png extension")
    if args.output.exists() or args.output.with_suffix(".seed.json").exists():
        raise FileExistsError("Seed output already exists; use a new path")
    manifest = read_json(args.run / "manifest.json")
    if manifest.get("status") != "completed":
        raise ValueError("Seed source run must be completed")
    artifact = (args.run / manifest["artifacts"]["npz"]).resolve(strict=True)
    if not artifact.is_relative_to(args.run.resolve()):
        raise ValueError("Artifact must be inside the source run")
    if sha256(artifact) != manifest["artifact_sha256"]:
        raise ValueError("Source artifact has changed since the run completed")
    with ZipFile(artifact) as archive:
        with np.load(
            io.BytesIO(archive.read(f"{args.frame:08d}.npz")), allow_pickle=False
        ) as arrays:
            indices = np.flatnonzero(arrays["ids"] == args.object_id)
            if len(indices) != 1:
                raise ValueError(
                    "Seed frame must contain exactly one matching object ID"
                )
            mask = arrays["masks"][indices[0]].astype(np.uint8) * 255
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask).save(args.output)
    write_json(
        args.output.with_suffix(".seed.json"),
        {
            "created_at": utc_now(),
            "source_run": str(args.run.resolve()),
            "source_artifact": file_record(artifact),
            "frame": args.frame,
            "object_id": args.object_id,
            "output": file_record(args.output),
        },
    )
    print(args.output)


if __name__ == "__main__":
    main()
