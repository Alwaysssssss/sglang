# SPDX-License-Identifier: Apache-2.0
"""Bounded, process-local reuse of validated H3 output streams."""

import hashlib
import json
import logging
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

from .frames import frame_buckets
from .prepare import _check_version, _check_video, _digest, _version


@dataclass(frozen=True)
class _Snapshot:
    key: bytes
    inputs: tuple
    outputs: tuple

    def check(self):
        for path, version in self.inputs:
            _check_version(path, version, "Model input")


def media_versions(request):
    return tuple((p, _version(p)) for p in (request.video, request.head))


class ResultCache:
    """Serial GPU worker only. Postprocessing may run concurrently on private copies."""

    def __init__(self, capacity, max_bytes=256 << 20):
        if type(capacity) is not int or not 1 <= capacity <= 32 or max_bytes <= 0:
            raise ValueError("Invalid FaceSwap result cache limits")
        self.capacity = capacity
        self.max_bytes = max_bytes
        self._entries = OrderedDict()
        self.retained_bytes = 0

    def snapshot(self, job, plan, config, execution):
        """Bind original media and every actual H3 input to this deployment."""
        request, row = job.request, job.row
        chunks = row.get("chunks", [row])
        if [c["num_frames"] for c in chunks] != frame_buckets(row["num_frames"]):
            return None
        if job.input_versions is None:
            return None
        inputs = list(job.input_versions)
        paths = [row["prompt_path"], row["image_path"]]
        paths.extend(c["guide_video_path"] for c in chunks)
        outputs = []
        for index, chunk in enumerate(chunks):
            root = job.out
            if len(chunks) > 1:
                root = root / "chunks" / f"{index:05d}"
            path = root / "headswap_24fps.mp4"
            if path != Path(chunk["save_result_path"]) or root.resolve() != root:
                return None
            outputs.append((path, chunk["num_frames"]))
        for name in paths:
            path = Path(name)
            if not path.is_relative_to(job.out) or path.resolve(strict=True) != path:
                return None
            inputs.append((path, _version(path)))

        # Local paths remain distinct. Staged names change on every download.
        scope = (
            ("staged", request.video.suffix.lower(), request.head.suffix.lower())
            if request.staged_dir
            else ("local", str(request.video), str(request.head))
        )
        settings = (
            config,
            execution,
            plan,
            scope,
            request.seed,
            request.num_frames,
            request.frame_strategy,
            request.preserve_audio,
            request.source_format,
            row["num_frames"],
            row["size"],
            row["fps"],
        )
        try:
            fingerprint = hashlib.sha256(json.dumps(settings, sort_keys=True).encode())
        except (ValueError, TypeError):
            # Never approximate a deployment setting we cannot serialize.
            return None
        for path, version in inputs:
            digest = _digest(path, version, self.max_bytes)
            if digest is None:
                return None
            fingerprint.update(digest)
        snapshot = _Snapshot(fingerprint.digest(), tuple(inputs), tuple(outputs))
        snapshot.check()
        return snapshot

    def restore(self, snapshot):
        streams = self._entries.get(snapshot.key)
        if streams is None:
            return False
        snapshot.check()
        for (path, _), data in zip(snapshot.outputs, streams, strict=True):
            with path.open("xb") as stream:
                stream.write(data)
        snapshot.check()
        self._entries.move_to_end(snapshot.key)
        return True

    def publish(self, snapshot, size):
        """Only immutable media bytes survive. No paths, metadata or prior metrics."""
        import batch_headswap_prepare as prep

        streams = []
        total = 0
        try:
            for path, count in snapshot.outputs:
                version = _version(path)
                total += version[2]
                if total > self.max_bytes or path.is_symlink() or not version[2]:
                    return False
                _check_video(prep, path, count, prep.FPS, size)
                streams.append(path.read_bytes())
                _check_version(path, version, "H3 output")
            snapshot.check()
        except Exception:
            # Keep the normal post pipeline responsible for validating delivery.
            logging.getLogger(__name__).warning(
                "Skipping FaceSwap result cache insertion", exc_info=True
            )
            return False

        if snapshot.key in self._entries:
            self.retained_bytes -= sum(map(len, self._entries.pop(snapshot.key)))
        while (
            len(self._entries) >= self.capacity
            or self.retained_bytes + total > self.max_bytes
        ):
            _, evicted = self._entries.popitem(last=False)
            self.retained_bytes -= sum(map(len, evicted))
        self._entries[snapshot.key] = tuple(streams)
        self.retained_bytes += total
        return True
