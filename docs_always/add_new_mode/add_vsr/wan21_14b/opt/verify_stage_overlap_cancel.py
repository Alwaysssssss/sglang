"""Cancel after real remote VAE work starts, then retry on the same production worker."""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import threading
import time
from pathlib import Path


def emit(path, **fields):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(dict(at_ns=time.monotonic_ns(), pid=os.getpid(), **fields)))
    pending.replace(path)


def install_probe(state_class):
    """Installed only in the disposable acceptance snapshot, prior to worker startup."""
    import torch

    directory = Path(os.environ["VSR21_STAGE_CANCEL_PROBE"])
    prepare, denoise = state_class.prepare, state_class.denoise
    decode, close = state_class._decode_window, state_class.close

    def prepared(state):
        result = prepare(state)
        emit(directory / f"{state.params.request_id}-ready.json", engine=id(state.engine),
             windows=len(state.plan), group=state.offline_group_size, pool=state.decode_pool is not None,
             dit=str(state.engine.device), vae=str(state.vae_device))
        return result

    def denoising(state):
        if state.params.request_id != "interrupt" or state.window.index != 1:
            return denoise(state)
        observed = False

        def completed_patch(_module, _inputs, output):
            nonlocal observed
            if not observed:
                observed = True
                torch.cuda.current_stream(output.device).synchronize()
                emit(directory / "second-denoise.json", thread=threading.get_native_id(),
                     device=str(output.device), shape=list(output.shape), window=state.window.index)

        hook = state.engine.transformer.patch_embedding.register_forward_hook(completed_patch)
        try:
            return denoise(state)
        finally:
            hook.remove()

    def decoding(state, window):
        if state.params.request_id != "interrupt" or window.index != 0:
            return decode(state, window)
        observed = False

        def completed_conv(_module, _inputs, output):
            nonlocal observed
            if not observed:
                observed = True
                # The first real causal convolution has finished on the peer;
                # the remainder of this tile and subsequent latents still run.
                torch.cuda.current_stream(output.device).synchronize()
                emit(directory / "peer-conv.json", thread=threading.get_native_id(),
                     device=str(output.device), shape=list(output.shape), window=window.index)

        hook = state.engine.vae.decoder.conv_in.register_forward_hook(completed_conv)
        try:
            return decode(state, window)
        except BaseException as err:
            emit(directory / "peer-error.json", error=str(err), thread=threading.get_native_id())
            raise
        finally:
            hook.remove()
            emit(directory / "peer-exit.json", thread=threading.get_native_id())

    def closed(state):
        result = close(state)
        emit(directory / f"{state.params.request_id}-closed.json", engine=id(state.engine),
             threads_stopped=all(not t.is_alive() for t in getattr(state.decode_pool, "_threads", ())),
             future_cleared=state.decode_future is None, streams_cleared=state.out_stream is None and state.lq_stream is None,
             idle_allocated_bytes=[torch.cuda.memory_allocated(d) for d in (state.engine.device, state.vae_device)],
             workdir_removed=state.work_dir is None or not Path(state.work_dir.name).exists())
        return result

    state_class.prepare, state_class.denoise = prepared, denoising
    state_class._decode_window, state_class.close = decoding, closed


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_source(inputs, reference, manifest_path=None):
    if manifest_path:
        manifest = json.loads(manifest_path.read_text())
        case = "full"
        height, width = manifest["output"]["height"], manifest["output"]["width"]
        source = manifest["input"]
        video = inputs / source["filename"]
        frozen = dict(frames=source["frames"], sha256=manifest["output"]["sha256"], seed=manifest["config"]["seed"])
        expected_source = source["sha256"]
        options = dict(seed=frozen["seed"])
        expected_windows = manifest["config"]["windows"]
    else:
        case = "caption34"
        frozen = next(r for r in json.loads((reference / "quality.json").read_text()) if r["case"] == case)
        video = inputs / (frozen["input"] + ".mp4")
        sources = {name: digest for digest, name in
                   (line.split() for line in (inputs / "inputs.sha256").read_text().splitlines())}
        expected_source = sources[video.name]
        height, width = frozen["generation_size"]
        options = dict(target_size=f"{height}x{width}", max_frames=frozen["frames"], seed=frozen["seed"])
        expected_windows = 2
    if sha(video) != expected_source or sha(reference / f"{case}.mp4") != frozen["sha256"]:
        raise ValueError("Source or frozen delivery has changed")
    expected_rgb = reference / "trace" / case / "rgb.bin"
    if expected_rgb.stat().st_size != frozen["frames"] * height * width * 3:
        raise ValueError("Incomplete frozen RGB")
    return dict(video=video, options=options, delivery=reference / f"{case}.mp4", rgb=expected_rgb,
                frozen=frozen, windows=expected_windows)


def run(args, signals):
    from sglang.multimodal_gen.configs.pipeline_configs.wan21_vsr import Wan21VSRPipelineConfig
    from sglang.multimodal_gen.runtime.request_timeout import is_task_timeout_error
    from sglang.multimodal_gen.runtime.wan21_vsr.api import Wan21VSR
    from sglang.multimodal_gen.runtime.wan21_vsr.compare import compare_light

    config = Wan21VSRPipelineConfig(lora_dir="/models/student/lora", base_transformer="/models/teacher",
                                    train_args="/models/student/train_args.json", vae_stream_tiling="decode",
                                    vae_cache_offload="cpu")
    source = load_source(args.input, args.reference, args.r1_manifest)
    expected_rgb, frozen, expected_windows = source["rgb"], source["frozen"], source["windows"]
    args.output.mkdir(exist_ok=False)
    os.environ.update(VSR21_TRACE_DIR=str(args.output / "trace"), VSR21_STAGE_CANCEL_PROBE=str(signals))
    rows = []
    marker = signals / "cancel"

    def restore(worker, name, sample=source, **extra):
        # Reuse the cancelled destination on retry to detect stale publications.
        dest = args.output / ("recovered.mp4" if name == "interrupt" else f"{name}.mp4")
        worker.restore(sample["video"], dest, request_id=name, **sample["options"], **extra)
        digest = sha(dest)
        rgb = sha(args.output / "trace" / name / "rgb.bin")
        metadata = json.loads(dest.with_suffix(".json").read_text())
        row = dict(case=name, frames=metadata["frames_written"], windows=metadata["windows"],
                   seconds=metadata["elapsed"], mp4_sha256=digest, mp4_exact=digest == sample["frozen"]["sha256"],
                   preencode_sha256=rgb, preencode_exact=rgb == sha(sample["rgb"]))
        row["passed"] = row["mp4_exact"] and row["preencode_exact"]
        if not row["passed"]:
            with tempfile.TemporaryDirectory(dir=args.output) as linkdir:
                ref = Path(linkdir)
                (ref / "trace").mkdir()
                (ref / f"{name}.mp4").symlink_to(sample["delivery"].resolve())
                (ref / "trace" / name).symlink_to(sample["rgb"].parent.resolve(), target_is_directory=True)
                report = compare_light(ref, args.output, name)
            (args.output / f"{name}-quality.json").write_text(json.dumps(report))
            row["passed"] = report["passed"]
        return row

    def observer(stop):
        expires = time.monotonic() + (420 if args.r1_manifest else 180)
        while not stop.is_set():
            active = (signals / "peer-conv.json").exists() and (signals / "second-denoise.json").exists()
            if active or time.monotonic() >= expires:
                # Record the clock immediately before the production cancel file becomes visible.
                emit(marker, observed_both=active)
                return
            stop.wait(0.005)

    def checkpoint():
        (args.output / "requests.json").write_text(json.dumps(rows, indent=2))

    with Wan21VSR("/models/wan21", config, str(args.output)) as worker:
        if args.fallback_only:
            jobs = [("fallback", source)]
            if args.switchback:
                full = load_source(*args.switchback)
                jobs.extend([("switchback", full), ("fallback_again", source)])
            proof = {}
            for name, sample in jobs:
                rows.append(restore(worker, name, sample))
                checkpoint()
                metadata = json.loads((args.output / f"{name}.json").read_text())
                proof[name + "_requested_peer"] = metadata["configured_vae_device"] == "cuda:1" and metadata["stage_overlap_requested"]
                proof[name + "_accepted"] = rows[-1]["passed"]
                if name == "switchback":
                    proof[name + "_remote_overlap"] = (
                        metadata["vae_device"] == "cuda:1" and metadata["stage_fallback_reason"] is None
                        and metadata["offline_group_size"] >= 5 and metadata["stage_overlap_active"]
                        and metadata["stage_transferred_bytes"] > 0 and not metadata["dual_tile_active"])
                else:
                    proof[name + "_local"] = (
                        metadata["vae_device"] == "cuda:0" and metadata["stage_fallback_reason"] == "unverified_geometry"
                        and metadata["offline_group_size"] == 0 and metadata["stage_transferred_bytes"] == 0
                        and not (metadata["stage_overlap_active"] or metadata["dual_tile_active"]))
                (args.output / "alignment.json").write_text(json.dumps(proof, indent=2))
                print(json.dumps(proof), flush=True)
                if not all(proof.values()):
                    return False
            marks = [json.loads((signals / f"{name}-ready.json").read_text()) for name, _ in jobs]
            proof["same_worker"] = len({(r["pid"], r["engine"]) for r in marks}) == 1
            (args.output / "alignment.json").write_text(json.dumps(proof, indent=2))
            return all(proof.values())
        if args.previous_control:
            previous = args.previous_control
            rgb = sha(previous.parent / "trace" / previous.stem / "rgb.bin")
            digest = sha(previous)
            rows.append(dict(case="control", existing=True, mp4_sha256=digest, preencode_sha256=rgb,
                             passed=digest == frozen["sha256"] and rgb == sha(expected_rgb)))
        else:
            rows.append(restore(worker, "control"))
        checkpoint()
        stop = threading.Event()
        watcher = threading.Thread(target=observer, args=(stop,))
        watcher.start()
        try:
            restore(worker, "interrupt", request_cancel_path=str(marker))
        except (RuntimeError, TimeoutError) as error:
            rows.append(dict(case="interrupt", error=str(error), returned_ns=time.monotonic_ns(),
                             cancelled=is_task_timeout_error(error),
                             destination="recovered.mp4", published=(args.output / "recovered.mp4").exists(),
                             sidecar=(args.output / "recovered.json").exists(),
                             temporary=[f.name for f in args.output.glob(".wan21-*")]))
        else:
            raise AssertionError("Interrupted request unexpectedly published")
        finally:
            stop.set()
            watcher.join()
        checkpoint()
        rows.append(restore(worker, "recovered"))
        checkpoint()

    def load(name):
        return json.loads((signals / name).read_text())

    cancel = load("cancel")
    marks = {f.stem: load(f.name) for f in sorted(signals.glob("*.json"))}
    (args.output / "observations.json").write_text(json.dumps(dict(cancel=cancel, **marks), indent=2))
    jobs = ("interrupt", "recovered") if args.previous_control else ("control", "interrupt", "recovered")
    ready = [marks[f"{key}-ready"] for key in jobs]
    closed = [marks[f"{key}-closed"] for key in jobs]
    concurrent = (max(marks["peer-conv"]["at_ns"], marks["second-denoise"]["at_ns"]) <= cancel["at_ns"]
                  <= marks["peer-error"]["at_ns"] <= marks["peer-exit"]["at_ns"])
    proof = dict(
        concurrent_cancel=concurrent and cancel["observed_both"] and marks["peer-conv"]["device"] == marks["interrupt-ready"]["vae"]
                          and marks["second-denoise"]["device"] == marks["interrupt-ready"]["dit"]
                          and marks["peer-conv"]["thread"] != marks["second-denoise"]["thread"],
        same_worker=len({(r["pid"],r["engine"]) for r in ready + closed}) == 1,
        grouped_peer_decode=all(r["pool"] and r["windows"] == expected_windows and r["group"] >= 2 and r["dit"] != r["vae"] for r in ready),
        closed=all(all(r[k] for k in ("threads_stopped", "future_cleared", "streams_cleared", "workdir_removed")) for r in closed),
        no_partial=rows[1]["cancelled"] and not (rows[1]["published"] or rows[1]["sidecar"] or rows[1]["temporary"]),
        accepted_outputs=rows[0]["passed"] and rows[2]["passed"] and rows[0]["mp4_sha256"] == rows[2]["mp4_sha256"]
                         and rows[0]["preencode_sha256"] == rows[2]["preencode_sha256"],
    )
    (args.output / "alignment.json").write_text(json.dumps(proof, indent=2))
    print(json.dumps(proof), flush=True)
    return all(proof.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-snapshot", nargs=2, type=Path, metavar=("RUNTIME", "NEW_COPY"),
                        help="Copy the Wan21 runtime and add worker-side observations for this regression")
    for key in ("input", "reference", "output"):
        parser.add_argument("--"+key, type=Path)
    parser.add_argument("--r1-manifest", type=Path)
    parser.add_argument("--fallback-only", action="store_true", help="Verify a dual-configured worker routes caption34 to the primary GPU")
    parser.add_argument("--previous-control", type=Path, help="A previously verified MP4 with trace/<stem>/rgb.bin")
    parser.add_argument("--switchback", nargs=3, type=Path, metavar=("INPUT", "REFERENCE", "MANIFEST"),
                        help="After the small fallback, restore the five-window bucket and then the small one on the same worker")
    args = parser.parse_args()
    if args.prepare_snapshot:
        source, destination = [p.resolve() for p in args.prepare_snapshot]
        if destination.is_relative_to(source) or not (source / "session.py").is_file():
            parser.error("A Wan21 runtime source and a separate new destination are required")
        shutil.copytree(source, destination, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        shutil.copy2(__file__, destination / "_stage_cancel_probe.py")
        with (destination / "session.py").open("a") as module:
            module.write('\nif os.getenv("VSR21_STAGE_CANCEL_PROBE"):\n'
                         '    from ._stage_cancel_probe import install_probe\n'
                         '    install_probe(RequestState)\n')
        raise SystemExit(0)
    if not all((args.input, args.reference, args.output)):
        parser.error("Run with --input, --reference and --output against the prepared runtime snapshot")
    with tempfile.TemporaryDirectory(prefix="wan21-overlap-cancel-", dir="/dev/shm") as local:
        signals = Path(local)
        os.environ["VSR21_STAGE_CANCEL_PROBE"] = local
        try:
            passed = run(args, signals)
        finally:
            if args.output.is_dir():
                raw = {p.name: json.loads(p.read_text()) for p in signals.iterdir() if p.suffix != ".tmp"}
                (args.output / "raw-events.json").write_text(json.dumps(raw, indent=2))
        raise SystemExit(0 if passed else 1)
