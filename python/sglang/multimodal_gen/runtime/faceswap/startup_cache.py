# SPDX-License-Identifier: Apache-2.0
"""Optional private on-disk cache for a fixed local H3 installation."""

import hashlib
import json
import logging
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

logger = logging.getLogger(__name__)


def _checksum(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while buf := f.read(4 << 20):
            h.update(buf)
    return h.hexdigest()


def _digests(paths):
    with ThreadPoolExecutor(max_workers=6) as pool:
        return dict(
            zip((p.name for p in paths), pool.map(_checksum, paths), strict=True)
        )


def _version(path):
    path = Path(path).resolve(strict=True)
    st = path.stat()
    return str(path), st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _identity(config, kind, spec):
    import torch
    from lightx2v.models.networks import lora_adapter
    from lightx2v.models.networks.minimax_h3 import adaln_cache, lora, model
    from lightx2v.models.networks.minimax_h3.infer import pre_infer
    from lightx2v.utils.envs import GET_DTYPE

    # Read-only bind mounts. Include inode and ctime to catch replacement even
    # when the updater preserves the original timestamp and file size.
    base = Path(config["dit_original_ckpt"])
    files = sorted(base.glob("*.safetensors"))
    if not files:
        raise ValueError("Missing H3 checkpoint shards")
    files.extend(sorted(base.glob("*.json")))
    adapters = [
        (_version(a["path"]), a.get("strength", 1.0), a.get("alpha"))
        for a in config.get("lora_configs", ())
    ]
    return {
        "format": 2,
        "kind": kind,
        "files": [_version(p) for p in files],
        "adapters": adapters,
        "spec": spec,
        "dtype": str(GET_DTYPE()),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_capability(),
        "math": torch.get_float32_matmul_precision(),
        "tf32": torch.backends.cuda.matmul.allow_tf32,
        "bf16_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        "merge": [
            config.get(k)
            for k in ("lora_merge_device", "lora_merge_force_fp32", "use_adaln_cache")
        ],
        "sources": [
            _checksum(Path(m.__file__))
            for m in (model, lora, lora_adapter, adaln_cache, pre_infer)
        ]
        + [_checksum(Path(__file__).with_name(f)) for f in ("adaln.py", "loading.py")],
    }


class StartupCache:
    """Cache misses and publication failures leave the native loader usable."""

    def __init__(self, root, identity):
        self.identity = identity
        self.key = self._key()
        self.path = Path(root) / self.key

    def _key(self):
        raw = json.dumps(self.identity(), sort_keys=True, allow_nan=False).encode()
        return hashlib.sha256(raw).hexdigest()

    @classmethod
    def open(cls, config, kind, spec=None):
        try:
            root = Path(os.environ["FACESWAP_STARTUP_DIR"])
            if not root.is_absolute() or root.is_symlink():
                raise ValueError("Expected an absolute private cache directory")
            root.mkdir(mode=0o700, parents=True, exist_ok=True)
            st = root.stat()
            if st.st_uid != os.getuid() or st.st_mode & 0o077:
                raise ValueError("Expected owner-only cache directory")
            return cls(root, lambda: _identity(config, kind, spec))
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            RuntimeError,
            ImportError,
        ) as exc:
            logger.warning("Skipping persistent %s cache. %s", kind, exc)
            return None

    def read(self):
        try:
            if self.path.is_symlink():
                raise ValueError("Unexpected link to H3 startup cache")
            meta = json.loads((self.path / "index.json").read_text())
            hashes = meta["sha256"]
            if (
                meta["key"] != self.key
                or not hashes
                or not isinstance(hashes, dict)
                or not isinstance(meta["stats"], dict)
            ):
                raise ValueError("Invalid cache index")
            paths = sorted(p for p in self.path.iterdir() if p.name != "index.json")
            if (
                any(not p.is_file() or p.is_symlink() for p in paths)
                or _digests(paths) != hashes
            ):
                raise ValueError("Cache checksum mismatch")
            if self._key() != self.key:
                raise ValueError("Model files changed during startup")
            return meta["stats"]
        except FileNotFoundError:
            return None
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.warning("Ignoring invalid H3 startup cache. %s", exc)
            return None

    def publish(self, writer, stats, size):
        import fcntl

        try:
            root = self.path.parent
            if shutil.disk_usage(root).free < size + (1 << 30):
                raise OSError("Insufficient free space for H3 startup cache")
            with TemporaryDirectory(dir=root) as temp:
                staging = Path(temp) / "staging"
                staging.mkdir(mode=0o700)
                writer(staging)
                hashes = _digests(sorted(staging.iterdir()))
                index = {"key": self.key, "sha256": hashes, "stats": stats}
                (staging / "index.json").write_text(json.dumps(index))
                with (root / ".publish.lock").open("a") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    if self._key() != self.key:
                        raise ValueError("Model files changed during startup")
                    if self.path.exists():
                        # Another process may have finished first. Keep its
                        # directory stable for workers still loading AdaLN.
                        if self.read() is not None:
                            return True
                        self.path.rename(Path(temp) / "old")
                    staging.rename(self.path)
            return True
        except Exception as exc:  # noqa: BLE001 - never fail a loaded model on disk cache write
            logger.warning("Could not publish H3 startup cache. %s", exc)
            return False

    def load_weights(self, reference):
        meta = self.read()
        if meta is None:
            return None
        from safetensors import SafetensorError, safe_open

        try:
            weights = {}
            for part in sorted(self.path.glob("*.safetensors")):
                with safe_open(str(part), framework="pt", device="cpu") as f:
                    for name in f.keys():  # noqa: SIM118 - safe_open has no iterator
                        x = f.get_tensor(name)
                        original = reference[name]
                        if (
                            name in weights
                            or x.shape != original.shape
                            or x.dtype != original.dtype
                        ):
                            raise ValueError("Incompatible cached weights")
                        weights[name] = x
            if weights.keys() != reference.keys() or type(meta["pairs"]) is not int:
                raise ValueError("Incomplete cached weights")
            return weights, meta["pairs"]
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            RuntimeError,
            SafetensorError,
        ) as exc:
            logger.warning("Falling back to native LoRA merge. %s", exc)
            return None

    def save_weights(self, weights, pairs):
        from safetensors.torch import save_file

        def write(path):
            part = {}
            size = idx = 0
            for name in weights:
                x = weights[name]
                if x.device.type != "cpu":
                    raise ValueError("Expected CPU LoRA weights")
                part[name] = x.contiguous()
                size += x.nbytes
                if size >= 1 << 30:
                    save_file(part, str(path / f"{idx:04}.safetensors"))
                    idx += 1
                    part = {}
                    size = 0
            if part:
                save_file(part, str(path / f"{idx:04}.safetensors"))

        return self.publish(
            write, {"pairs": pairs}, sum(weights[n].nbytes for n in weights)
        )
