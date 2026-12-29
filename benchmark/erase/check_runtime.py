# SPDX-License-Identifier: Apache-2.0
"""Check the built image without a GPU, network access, or source mounts."""

import argparse
import json
import os
import subprocess
from pathlib import Path

IMAGE = os.getenv("IMAGE", "hub.imgo.tv/argon/video_inpainting:0.2.7-slim-sglang")
RUNTIME = "python/sglang/multimodal_gen/runtime"
PROBE = """
import importlib.util, json, sys, platform
from importlib.metadata import version
names = ("xfuser", "xdit", "xDiT", "yunchang", "ray", "run_parallel_ray_95_erase_v3",
         "infer_base", "utils_inference", "modules", "third_party", "zuma")
if sys.argv[1] in ("model", "dmd"):
    assert importlib.util.find_spec("erase.engine") is not None
if sys.argv[1] == "dmd":
    from erase.engine.wan.dmd import WanDMD
    assert version("diffusers") == "0.35.2"
    assert version("transformers") == "4.57.3"
print(json.dumps(dict(python=platform.python_version(), torch=version("torch"),
                      found={name: importlib.util.find_spec(name) is not None for name in names})))
"""


def docker(*args):
    return subprocess.check_output(["docker", *args], text=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replay", nargs="+", help="Also inspect running replay containers by name"
    )
    args = parser.parse_args()
    image_id = docker("image", "inspect", "--format", "{{.Id}}", IMAGE).strip()
    report = {"image": image_id}
    run = ("run", "--rm", "--network", "none")
    for role, python in (
        ("controller", "/sglang/controller/bin/python3"),
        ("model", "/opt/conda/bin/python"),
        ("dmd", "/sglang/controller/bin/python3"),
    ):
        rank_path = f"/sglang/{RUNTIME}"
        if role == "dmd":
            rank_path += ":/sglang/dmd_deps"
        env = () if role == "controller" else ("-e", f"PYTHONPATH={rank_path}")
        status = json.loads(
            docker(
                *run, *env, "--entrypoint", python, image_id, "-sP", "-c", PROBE, role
            )
        )
        if any(status["found"].values()):
            raise RuntimeError(f"Unexpected package in {role}: {status}")
        report[role] = status

    # Compare all model code and TeaCache coefficients with the checkout.
    base = Path(__file__).resolve().parents[2]
    files = sorted(
        p.relative_to(base).as_posix()
        for p in (base / RUNTIME / "erase").rglob("*")
        if p.suffix in {".py", ".json"}
    )
    host = subprocess.check_output(["sha256sum", *files], text=True, cwd=base)
    packaged = docker(
        *run, "--workdir", "/sglang", "--entrypoint", "sha256sum", image_id, *files
    )
    if host != packaged:
        raise RuntimeError("Rebuild the image to include the current erase runtime")
    report["verified_files"] = len(files)
    if args.replay:
        report["replays"] = {}
        for container in json.loads(docker("container", "inspect", *args.replay)):
            name = container["Name"].lstrip("/")
            mounts = {
                item["Destination"]: "rw" if item["RW"] else "ro"
                for item in container["Mounts"]
            }
            network = container["HostConfig"]["NetworkMode"]
            if not container["State"]["Running"] or container["Image"] != image_id:
                raise RuntimeError(f"{name} is not running the checked image")
            expected = {
                "/data": "ro",
                "/weights": "ro",
                "/results": "rw",
            }
            if any(
                item in ("MODEL_VERSION=dmd", "MODEL_VERSION=dmd-try4")
                for item in container["Config"]["Env"]
            ):
                expected["/dmd"] = "ro"
            if network != "none" or mounts != expected:
                raise RuntimeError(
                    f"Unexpected replay environment for {name}: {mounts}, {network}"
                )
            report["replays"][name] = {"network": network, "mounts": mounts}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
