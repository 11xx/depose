from __future__ import annotations

import json
import os
import select
import signal
import subprocess
import tempfile
import threading
import time
from contextlib import ExitStack, contextmanager, nullcontext, suppress
from pathlib import Path

from ..native_timing import measuring
from ..request import TABLE
from .admission import admit_gpu
from .assets import LocalError, LocalPaths, read_json, verification_scratch
from .preflight import preflight
from .runtime import isolated_environment, load_lock, runtime_lock, worker_package
from .worker import WorkerRequest
from .families import compute_types, window_seconds
from .transformer_worker import parse_request


def worker_environment(runtime: dict, hub_cache: Path, *, gpu_uuid: str | None = None) -> dict[str, str]:
    env = isolated_environment()
    if gpu_uuid is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpu_uuid
    env.update(HF_HOME=str(hub_cache), HF_HUB_CACHE=str(hub_cache / "hub"),
               HUGGINGFACE_HUB_CACHE=str(hub_cache / "hub"),
               TRANSFORMERS_CACHE=str(hub_cache / "transformers"))
    env.update(HF_MODULES_CACHE=str(hub_cache / "modules"),
               TORCHINDUCTOR_CACHE_DIR=str(hub_cache / "torchinductor"),
               NUMBA_CACHE_DIR=str(hub_cache / "numba"), TORCH_HOME=str(hub_cache / "torch"))
    site_packages = Path(runtime["path"]) / runtime["record"]["site_packages"]
    libraries = sorted((site_packages / "nvidia").glob("*/lib"))
    env["LD_LIBRARY_PATH"] = os.pathsep.join(str(path) for path in libraries if path.is_dir())
    return env


@contextmanager
def following(output_path: Path, observe, *, interval: float = 0.1):
    """Pass each complete row the worker flushes to `observe` until the block exits, reading only."""
    stop = threading.Event()

    def follow():
        offset, pending = 0, b""
        while not stop.wait(interval):
            try:
                with output_path.open("rb") as stream:
                    stream.seek(offset)
                    data = stream.read()
            except OSError:
                continue
            offset += len(data)
            *lines, pending = (pending + data).split(b"\n")
            for line in lines:
                with suppress(Exception):
                    observe(json.loads(line))

    thread = threading.Thread(target=follow, name="worker-output-follower", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()


@contextmanager
def worker_runtime_lease(profile, paths, engine):
    try:
        _, lock_digest, _ = load_lock(profile, engine=engine)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise LocalError("engine-not-installed", str(exc),
                         f"depose local runtime install {engine} --profile {profile}") from exc
    with runtime_lock(paths.runtimes / engine / lock_digest) as lease:
        yield lock_digest, lease


def launch_worker(request_path: Path, output_path: Path, *, profile: str, model_digest: str,
                  compute_type: str, paths: LocalPaths | None = None, log_path: Path | None = None,
                  model_name: str | None = None, gpu_memory_margin_mb: int | None = None,
                  admission_observer=None, engine: str = "faster-whisper", warm=None, verified=None) -> int:
    """Run one verified attempt in the owned interpreter and a fresh hub cache."""
    paths = paths or LocalPaths()
    with (nullcontext(verified[1]) if verified else worker_runtime_lease(profile, paths, engine)) as (lock_digest, lease):
        assets = verified[0] if verified else preflight(profile, model_digest, paths=paths, engine=engine)
        if assets.runtime["record"]["lock_digest"] != lock_digest:
            raise LocalError("runtime-lock-invalid", "runtime lock changed during preflight",
                             "Retry the transcription with the current packaged lock.")
        if compute_type not in compute_types(engine, profile):
            raise ValueError("unsupported precision for the selected runtime family")
        if engine == "faster-whisper":
            WorkerRequest.from_dict(read_json(request_path))
        else:
            request, _ = parse_request(read_json(request_path), engine)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if output_path.exists():
            raise FileExistsError(output_path)
        with tempfile.TemporaryDirectory(prefix=".worker-hub-", dir=output_path.parent) as temporary, ExitStack() as stack:
            hub_cache = Path(temporary)
            worker = "worker" if engine == "faster-whisper" else "transformer_worker"
            module = f"{worker_package(assets.runtime['record'])}.local.{worker}"
            command = [str(assets.python), "-I", "-B", "-m", module,
                       "--request", str(request_path.resolve()), "--output", str(output_path.resolve()),
                       "--model", str(assets.model_path.resolve()), "--model-manifest-digest",
                       assets.model["manifest_digest"], "--hub-cache", str(hub_cache.resolve()),
                       "--verification-dir", str(paths.verifications.absolute()),
                       "--device", profile, "--compute-type", compute_type]
            if (scratch := verification_scratch.get()) is not None:
                command.extend(["--verification-scratch", str(scratch)])
            if engine != "faster-whisper":
                command.extend(["--engine", engine, "--manifest",
                                assets.model.get("manifest_path", str(assets.model_path / "model-manifest.json")),
                                "--approved-hub", str(paths.hub.resolve())])
            if warm is not None and engine == "faster-whisper" and profile == "cpu":
                admit_gpu(profile, model_name or model_digest, compute_type,
                          gpu_memory_margin_mb if gpu_memory_margin_mb is not None else
                          TABLE["local.gpu_memory_margin_mb"].default, observer=admission_observer)
                return warm.run(command, assets.runtime, lease, request_path, output_path, scratch)
            try:
                streams = {}
                if log_path is not None:
                    log = stack.enter_context(log_path.open("xb"))
                    streams = {"stdout": log, "stderr": log}
                margin = (TABLE["local.gpu_memory_margin_mb"].default if gpu_memory_margin_mb is None
                          else gpu_memory_margin_mb)
                memory_model = engine if engine != "faster-whisper" else model_name or model_digest
                duration = {"input_seconds": window_seconds(request.chunks)} if engine == "qwen3-align" else {}
                admission = admit_gpu(profile, memory_model, compute_type, margin,
                                      observer=admission_observer, **duration)
                command[command.index("--device"):command.index("--device")] = ["--gpu-memory-margin-mb", str(margin)]
                environment = worker_environment(assets.runtime, hub_cache, gpu_uuid=admission.get("device_uuid"))
                with measuring("worker_start_ms"):
                    process = subprocess.Popen(command, env=environment, start_new_session=True,
                                               pass_fds=(lease,), **streams)
            except OSError as exc:
                raise LocalError("engine-not-installed", f"worker cannot start: {exc}",
                                 f"depose local runtime install {engine} --profile {profile}") from exc
            try:
                return process.wait()
            except KeyboardInterrupt:
                process.send_signal(signal.SIGINT)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                return 130


class WarmWorker:
    """Reuse one verified CPU worker while its setup remains active."""

    def __init__(self, seconds):
        self.seconds = seconds
        self.process = self.response = self.cache = self.identity = None
        self.last_finished = 0.0

    def __call__(self, *args, **kwargs):
        return launch_worker(*args, **kwargs, warm=self)

    def close(self):
        if self.process is not None:
            with suppress(OSError):
                self.process.stdin.close()
            try:
                self.process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
            self.response.close()
            self.cache.cleanup()
            self.process = self.response = self.cache = self.identity = None

    def run(self, command, runtime, lease, request, output, scratch):
        # The fresh preflight ran above. The command suffix contains model/runtime/device identity.
        for option in ("--request", "--output", "--verification-scratch"):
            if option in command:
                index = command.index(option)
                del command[index:index + 2]
        hub = command.index("--hub-cache") + 1
        identity = (*command[:hub], *command[hub + 1:])
        if self.process is not None and (self.identity != identity or self.process.poll() is not None
                or time.monotonic() - self.last_finished >= self.seconds):
            self.close()
        if self.process is None:
            self._start(command, hub, runtime, lease, identity)
        try:
            self.process.stdin.write(json.dumps([str(request), str(output), str(scratch) if scratch else None]) + "\n")
            self.process.stdin.flush()
            if not select.select([self.response], [], [], 120)[0]:
                raise OSError("Warm worker timed out")
            code = int(self.response.readline())
            self.last_finished = time.monotonic()
            return code
        except (OSError, ValueError):
            self.close()
            return 3
        except KeyboardInterrupt:
            self.close()
            return 130

    def _start(self, command, hub, runtime, lease, identity):
        with ExitStack() as stack:
            cache = tempfile.TemporaryDirectory(prefix="depose-warm-")
            stack.callback(cache.cleanup)
            read, write = os.pipe()
            response = stack.enter_context(os.fdopen(read, "r", encoding="ascii"))
            command[hub] = cache.name
            command.extend(["--warm-seconds", str(self.seconds), "--control-fd", str(write)])
            try:
                environment = worker_environment(runtime, Path(cache.name))
                with measuring("worker_start_ms"):
                    process = subprocess.Popen(command, env=environment, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL, start_new_session=True, pass_fds=(lease, write), text=True)
            finally:
                os.close(write)
            self.process, self.response, self.cache, self.identity = process, response, cache, identity
            stack.pop_all()
