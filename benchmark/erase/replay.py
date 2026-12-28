# SPDX-License-Identifier: Apache-2.0
"""Submit the unmodified archived bodies to the network-isolated SGLang service."""

import json
import os
import time
from pathlib import Path

import httpx


def pending_cases():
    selected = set(filter(None, os.getenv("CASES", "").split(",")))
    folders = sorted(Path("/data").glob("[0-9][0-9]_*"))
    missing = selected.difference(folder.name[:2] for folder in folders)
    if missing or not folders:
        raise ValueError(f"Missing input cases: {sorted(missing) or 'all'}")
    expected = {
        "model": os.environ["MODEL_VERSION"],
        "engine": "sglang-erase",
        "quant_attention": os.getenv("QUANT_ATTN_PROCESSOR", "true").lower() == "true",
        "pin_memory": os.environ["PIN_MEMORY"],
        "service_seed": int(os.environ["SEED"]),
        "steps": int(os.environ["NUM_INFERENCE_STEPS"]),
        "world_size": int(os.environ["ERASE_WORLD_SIZE"]),
    }
    for folder in folders:
        if selected and folder.name[:2] not in selected:
            continue
        saved = Path("/results") / folder.name / "run.json"
        if saved.exists():
            info = json.loads(saved.read_text())
            if info.get("status") == "succeeded":
                if any(info.get(key) != value for key, value in expected.items()):
                    raise ValueError(
                        f"Incompatible settings in {saved}. Choose a new OUT directory."
                    )
                (source,) = (folder / "input").glob("input.*")
                result = saved.with_name("result" + source.suffix)
                if result.is_file() and result.stat().st_size:
                    print("EXISTS", folder.name)
                    continue
            saved.unlink()
        yield folder, saved


def replay(client):
    deadline = time.monotonic() + 900
    while time.monotonic() < deadline:
        try:
            if client.get("/healthz").json() == "OK":
                break
        except httpx.HTTPError:
            pass
        time.sleep(1)
    else:
        raise TimeoutError("SGLang did not become ready")

    for folder, saved in pending_cases():
        print("BEGIN", folder.name, time.ctime())
        payload = (folder / "request.json").read_bytes()
        deadline = time.monotonic() + int(os.getenv("REPLAY_TIMEOUT", "7200"))
        while time.monotonic() < deadline:
            resp = client.post(
                "/generate",
                content=payload,
                headers={"Content-Type": "application/json"},
            )
            resp.raise_for_status()
            response = resp.json()
            if response["code"] != 2:
                break
            time.sleep(0.25)
        else:
            raise TimeoutError(f"Server remained busy before {folder.name}")
        if response["code"] != 0:
            raise RuntimeError(response)
        while not saved.is_file():
            if time.monotonic() >= deadline:
                raise TimeoutError(f"No result published for {folder.name}")
            time.sleep(0.25)
        info = json.loads(saved.read_text())
        if info["status"] != "succeeded":
            raise RuntimeError(info)
        print("DONE", folder.name, info["seconds"], time.ctime())


if __name__ == "__main__":
    if not os.getenv("ERASE_ARCHIVE"):
        raise SystemExit("Replay requires ERASE_ARCHIVE")
    with httpx.Client(base_url="http://127.0.0.1:7785", trust_env=False) as client:
        replay(client)
