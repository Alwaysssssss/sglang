"""Docker lifecycle and idle GPU leasing; the host imports no model packages."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

OWNER_LABEL = "sglang.sam3.evaluation"
RUNTIME_ENV_KEYS = (
    "PATH",
    "PYTHONPATH",
    "LD_LIBRARY_PATH",
    "VIRTUAL_ENV",
    "CONDA_PREFIX",
)


def command(args, *, check=True):
    result = subprocess.run(
        args, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30
    )
    if check and result.returncode:
        raise RuntimeError(
            f"Command failed ({result.returncode}): {args[0]}\n{result.stderr.strip()}"
        )
    return result


def inspect_image(image):
    result = command(["docker", "image", "inspect", "--format", "{{.Id}}", image])
    return result.stdout.strip()


def gpu_observations():
    result = command(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ]
    )
    return {
        int(index): {"memory_mib": int(memory), "utilization": int(util)}
        for index, memory, util in (
            line.split(",") for line in result.stdout.splitlines()
        )
    }


class GpuLease:
    """Avoid two evaluators choosing the same still-empty card during startup."""

    def __init__(self, repo, candidates, wait_seconds=0):
        self.repo, self.candidates, self.wait_seconds = (
            Path(repo),
            candidates,
            wait_seconds,
        )
        self.stream = None
        self.gpu = None

    def __enter__(self):
        if sys.platform != "linux":
            raise RuntimeError("Run Docker GPU evaluation on the Linux GPU server")
        import fcntl

        directory = self.repo / "resources/sam3/benchmarks/.gpu_locks"
        directory.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + self.wait_seconds
        while True:
            observed = gpu_observations()
            for gpu in self.candidates:
                if gpu not in (6, 7):
                    raise ValueError("Only GPU6 or GPU7 may be selected")
                state = observed.get(gpu)
                if (
                    state is None
                    or state["memory_mib"] > 100
                    or state["utilization"] != 0
                ):
                    continue
                stream = (directory / f"gpu{gpu}.lock").open("a+")
                try:
                    fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    stream.close()
                    continue
                # Check twice while holding this evaluator's lease.
                time.sleep(2)
                state = gpu_observations().get(gpu)
                if state and state["memory_mib"] <= 100 and state["utilization"] == 0:
                    self.stream, self.gpu = stream, gpu
                    print(f"Selected idle GPU {gpu}", flush=True)
                    return gpu
                stream.close()
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"GPU6/7 are busy or reserved by another evaluation: {observed}"
                )
            print("Waiting for an idle GPU6/7...", flush=True)
            time.sleep(min(15, max(0, deadline - time.monotonic())))

    def __exit__(self, *exc):
        if self.stream is not None:
            self.stream.close()


def stream_command(args, log):
    """Tee case progress to the terminal and a persistent log."""
    with Path(log).open("a", encoding="utf-8") as output:
        process = subprocess.Popen(
            args,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                output.write(line)
                output.flush()
            return process.wait()
        except BaseException:
            process.terminate()
            process.wait()
            raise


def mount_arguments(profile, root):
    repo, root = Path(profile["repo_root"]), Path(root)
    bindings = [
        (repo / "python", "/work/python", True),
        (repo / "resources/sam3", "/work/resources/sam3", True),
        (Path(profile["assets_root"]), "/inputs", True),
        (Path(profile["checkpoint"]), "/checkpoints/sam3.pt", True),
        (root, "/evaluation", False),
        (root / "service_outputs", "/results", False),
    ]
    result = []
    for host, inside, readonly in bindings:
        result += ["-v", f"{host}:{inside}" + (":ro" if readonly else "")]
    return result


class DockerService:
    def __init__(self, profile, root, suite_id, image_id, gpu):
        self.profile, self.root = profile, Path(root)
        self.suite_id, self.image_id, self.gpu = suite_id, image_id, gpu
        self.name = "sam3-eval-" + suite_id[:12]
        self.container_id = None
        self.runtime_env = {}

    def start(self):
        for directory in (self.root / "service_outputs", self.root / "tmp"):
            directory.mkdir(parents=True, exist_ok=True)
        config = self.profile["docker"]
        environment = {
            **config["environment"],
            "SGLANG_SAM3_BENCHMARK_METRICS": "1",
            "SGLANG_SAM3_OUTPUT_DIR": "/results/jobs",
            "SGLANG_SAM3_CALLBACK_TEMPLATE": "",
            "HOME": "/results",
            "USER": "sam3-eval",
            "LOGNAME": "sam3-eval",
            "XDG_CACHE_HOME": "/results/.cache",
            "TORCHINDUCTOR_CACHE_DIR": "/results/.cache/torchinductor",
            "TRITON_CACHE_DIR": "/results/.cache/triton",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        args = [
            "docker",
            "run",
            "-d",
            "--name",
            self.name,
            "--label",
            f"{OWNER_LABEL}={self.suite_id}",
            "--gpus",
            f"device={self.gpu}",
            "--shm-size",
            config["shm_size"],
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "--network",
            "none",
            "-w",
            "/work",
        ]
        for key, value in environment.items():
            args += ["-e", key + "=" + value]
        args += mount_arguments(self.profile, self.root)
        args += [
            self.image_id,
            *[x.replace("{port}", str(config["port"])) for x in config["service_args"]],
        ]
        self.container_id = command(args).stdout.strip()
        return {
            "name": self.name,
            "id": self.container_id,
            "image_id": self.image_id,
            "gpu": self.gpu,
            "argv": args,
        }

    def inspect(self):
        result = command(["docker", "inspect", self.name], check=False)
        if result.returncode == 0:
            return json.loads(result.stdout)[0]
        message = result.stderr.lower()
        if "no such object" in message or "no such container" in message:
            return None
        raise RuntimeError(f"Cannot inspect managed container: {result.stderr.strip()}")

    def wait_ready(self):
        config = self.profile["docker"]
        deadline = time.monotonic() + config["startup_timeout"]
        code = f"import urllib.request; urllib.request.urlopen('http://127.0.0.1:{config['port']}/healthz',timeout=3).read()"
        while time.monotonic() < deadline:
            state = self.inspect()
            if state is None or not state["State"]["Running"]:
                raise RuntimeError(
                    "The evaluation service exited during startup; see service.log"
                )
            result = command(
                ["docker", "exec", self.name, config["client_python"], "-c", code],
                check=False,
            )
            if result.returncode == 0:
                # Run the CPU client with the service's Python and library paths.
                code = (
                    "import json; print(json.dumps(dict(x.split('=',1) for x in open('/proc/1/environ','rb').read().decode().split(chr(0)) if x and x.split('=',1)[0] in "
                    + repr(RUNTIME_ENV_KEYS)
                    + ")))"
                )
                result = command(
                    ["docker", "exec", self.name, config["client_python"], "-c", code]
                )
                self.runtime_env = json.loads(result.stdout)
                return self.runtime_env
            time.sleep(2)
        raise TimeoutError(
            f"Service startup exceeded {config['startup_timeout']} seconds"
        )

    def measure(self):
        return self.run_client(
            [
                "-u",
                "/work/python/sglang/multimodal_gen/runtime/sam3/evaluation/suite_worker.py",
                "measure",
                "--root",
                "/evaluation",
            ]
        )

    def run_client(self, python_args):
        args = [
            "docker",
            "exec",
            "-e",
            "CUDA_VISIBLE_DEVICES=",
            "-e",
            "TMPDIR=/evaluation/tmp",
        ]
        for key, value in self.runtime_env.items():
            args += ["-e", key + "=" + value]
        args += [
            self.name,
            self.profile["docker"]["client_python"],
            *python_args,
        ]
        return stream_command(args, self.root / "measure.log")

    def close(self):
        state = self.inspect()
        if state is None:
            return
        if (state["Config"].get("Labels") or {}).get(OWNER_LABEL) != self.suite_id:
            raise RuntimeError("Refusing to stop a container belonging to another run")
        if state["State"]["Running"]:
            command(["docker", "stop", "--timeout", "15", self.name])
        logs = command(["docker", "logs", self.name], check=False)
        with (self.root / "service.log").open("a", encoding="utf-8") as output:
            output.write(f"\n--- {self.name} ---\n" + logs.stdout + logs.stderr)
        command(["docker", "rm", self.name])


def render_cpu(profile, root, image_id, runtime_env):
    """The GPU service is already stopped when this CPU-only phase starts."""
    args = [
        "docker",
        "run",
        "--rm",
        "--network",
        "none",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "--entrypoint",
        profile["docker"]["client_python"],
        "-e",
        "CUDA_VISIBLE_DEVICES=",
        "-e",
        "NVIDIA_VISIBLE_DEVICES=void",
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        "-e",
        "HOME=/evaluation",
        "-w",
        "/work",
    ]
    for key, value in runtime_env.items():
        args += ["-e", key + "=" + value]
    args += mount_arguments(profile, root)
    args += [
        image_id,
        "-u",
        "/work/python/sglang/multimodal_gen/runtime/sam3/evaluation/suite_worker.py",
        "render",
        "--root",
        "/evaluation",
    ]
    return stream_command(args, Path(root) / "render.log")
