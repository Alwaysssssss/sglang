"""Output container selection shared by Wan21 restore entry points."""

from pathlib import Path

from .control import probe


VIDEO_SUFFIXES = frozenset(
    {
        ".mp4",
        ".mov",
        ".m4v",
        ".mkv",
        ".webm",
        ".avi",
        ".flv",
        ".ts",
        ".mpg",
        ".mpeg",
        ".wmv",
    }
)


def output_suffix(source, output_format):
    if output_format == "mp4":
        return ".mp4"
    if output_format != "source":
        raise ValueError("output_format must be source or mp4")
    path = Path(source)
    suffix = path.suffix.lower()
    if suffix in VIDEO_SUFFIXES:
        return suffix

    # Downloads and local inputs can have opaque names. ffprobe groups some
    # related containers under one demuxer name.
    media = probe(path)["format"]
    formats = media["format_name"].split(",")
    if "mov" in formats:
        brand = media.get("tags", {}).get("major_brand", "").strip().lower()
        return {"qt": ".mov", "m4v": ".m4v"}.get(brand, ".mp4")
    if "matroska" in formats:
        with path.open("rb") as stream:
            header = stream.read(4096)
        return ".webm" if b"\x42\x82\x84webm" in header else ".mkv"
    suffix = {"mpegts": ".ts", "mpeg": ".mpg", "asf": ".wmv"}.get(
        formats[0], "." + formats[0]
    )
    if suffix not in VIDEO_SUFFIXES:
        raise ValueError(
            f"Unsupported source container {formats[0]}; use output_format=mp4"
        )
    return suffix


def metadata_path(output):
    # Keep the existing MP4 sidecar name. Include other containers in the
    # sidecar name so e.g. a.mov and a.mp4 can coexist in a batch.
    return (
        output.with_suffix(".json")
        if output.suffix.lower() == ".mp4"
        else Path(f"{output}.json")
    )
