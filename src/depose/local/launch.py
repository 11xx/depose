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
from ..private_state import private_directory
from ..request import TABLE
from .admission import admit_gpu
from .assets import LocalError, LocalPaths, read_json, verification_scratch
from .preflight import preflight
from .runtime import isolated_environment, load_lock, runtime_lock, worker_package
from .worker import WorkerRequest
from .families import FAST_DECODING, FAST_ENGINE, compute_types, window_seconds, worker_module
from .gpu import selected_device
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


def worker_command(assets, paths, profile, compute_type, hub_cache, module):
    package = worker_package(assets.runtime["record"])
    return [str(assets.python), "-I", "-B", "-m", f"{package}.local.{module}",
            "--model", str(assets.model_path.resolve()), "--model-manifest-digest", assets.model["manifest_digest"],
            "--hub-cache", str(hub_cache.resolve()), "--verification-dir", str(paths.verifications.absolute()),
            "--device", profile, "--compute-type", compute_type]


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
        module = worker_module(engine)
        if module != "transformer_worker":
            decoding = FAST_DECODING if engine == FAST_ENGINE else None
            request = WorkerRequest.from_dict(read_json(request_path), decoding_options=decoding)
        else:
            request, _ = parse_request(read_json(request_path), engine)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if output_path.exists():
            raise FileExistsError(output_path)
        with tempfile.TemporaryDirectory(prefix=".worker-hub-", dir=output_path.parent) as temporary, ExitStack() as stack:
            hub_cache = Path(temporary)
            command = worker_command(assets, paths, profile, compute_type, hub_cache, module)
            device_index = command.index("--device")
            command[device_index:device_index] = [
                "--request", str(request_path.resolve()), "--output", str(output_path.resolve())]
            if (scratch := verification_scratch.get()) is not None:
                command.extend(["--verification-scratch", str(scratch)])
            if module == "transformer_worker":
                command.extend(["--engine", engine, "--manifest",
                                assets.model.get("manifest_path", str(assets.model_path / "model-manifest.json")),
                                "--approved-hub", str(paths.hub.resolve())])
            margin = (TABLE["local.gpu_memory_margin_mb"].default if gpu_memory_margin_mb is None
                      else gpu_memory_margin_mb)
            if warm is not None and module != "transformer_worker":
                duration = sum(chunk.input_end - chunk.input_start for chunk in request.chunks)
                return warm.run(command, assets, lease, request_path, output_path, scratch, paths,
                                profile=profile, model=model_name or model_digest, compute_type=compute_type,
                                margin=margin, duration=duration, observer=admission_observer)
            try:
                streams = {}
                if log_path is not None:
                    log = stack.enter_context(log_path.open("xb"))
                    streams = {"stdout": log, "stderr": log}
                memory_model = engine if module == "transformer_worker" else model_name or model_digest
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
    """Lease a verified transcription process on CPU or an admitted CUDA device."""

    def __init__(self, seconds, *, cache_root=None):
        self.cache_root = cache_root
        self.seconds = seconds
        self.process = self.response = self.cache = self.identity = None
        self.device_uuid = self.log_thread = None
        self.last_admission = {}
        self.last_finished = 0.0

    def __call__(self, *args, **kwargs):
        return launch_worker(*args, **kwargs, warm=self)

    def close(self):
        if self.process is None:
            return
        with suppress(OSError):
            self.process.stdin.close()
        try:
            self.process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.response.close()
        if self.log_thread:
            self.log_thread.join()
        self.cache.cleanup()
        self.process = self.response = self.cache = self.identity = None
        self.device_uuid = self.log_thread = None

    def ready(self, command, assets, lease, paths, *, profile, model, compute_type, margin, observer):
        command = list(command)
        for option in ("--request", "--output", "--verification-scratch"):
            if option in command:
                index = command.index(option)
                del command[index:index + 2]
        command.extend(["--gpu-memory-margin-mb", str(margin)])
        hub = command.index("--hub-cache") + 1
        identity = (*command[:hub], *command[hub + 1:], assets.runtime["record"]["identity_digest"],
                    assets.runtime.get("verification", {}).get("hashed_at"),
                    assets.model.get("verification", {}).get("hashed_at"), selected_device() if profile == "cuda" else None)
        if self.process is not None and (self.identity != identity or self.process.poll() is not None
                or self.seconds is not None and time.monotonic() - self.last_finished >= self.seconds):
            self.close()
        resident = self.process.pid if self.process is not None and profile == "cuda" else None
        def observed(observation):
            self.last_admission = {key: observation[key] for key in (
                "status", "device", "free_mb", "required_mb", "resident_mb", "residual_mb", "device_uuid")
                if key in observation}
            if observer:
                observer(observation)

        admission = admit_gpu(profile, model, compute_type, margin, observer=observed, resident_pid=resident,
                              device_uuid=self.device_uuid)
        device_uuid = admission.get("device_uuid")
        if profile == "cuda" and (not device_uuid or admission.get("free_mb") is None):
            raise LocalError("local-resources-unavailable", "CUDA residency requires a measured GPU",
                             "Verify that nvidia-smi can inspect the pinned device, or use a zero idle lease.")
        if self.process is None:
            self._start(command, hub, assets.runtime, lease, identity, paths=paths, gpu_uuid=device_uuid)

    def run(self, command, assets, lease, request, output, scratch, paths, *, profile, model, compute_type,
            margin, duration, observer):
        self.ready(command, assets, lease, paths, profile=profile, model=model, compute_type=compute_type,
                   margin=margin, observer=observer)
        return self._exchange([str(request), str(output), str(scratch) if scratch else None], max(120, 30 + 4 * duration))

    def preload(self, *, engine, profile, model_digest, compute_type, paths, model_name, margin):
        with worker_runtime_lease(profile, paths, engine) as (lock_digest, lease):
            assets = preflight(profile, model_digest, paths=paths, engine=engine)
            if assets.runtime["record"]["lock_digest"] != lock_digest:
                raise LocalError("engine-not-installed", "runtime lock changed during preload", "Retry model preload.")
            command = worker_command(assets, paths, profile, compute_type, paths.cache, worker_module(engine))
            self.ready(command, assets, lease, paths, profile=profile, model=model_name,
                       compute_type=compute_type, margin=margin, observer=None)
            return self._exchange({"action": "preload"}, 120)

    def _exchange(self, command, timeout):
        try:
            self.process.stdin.write(json.dumps(command) + "\n")
            self.process.stdin.flush()
            if not select.select([self.response], [], [], timeout)[0]:
                raise OSError("Warm worker timed out")
            code = int(self.response.readline())
            self.last_finished = time.monotonic()
            if code:
                self.close()
            return code
        except (OSError, ValueError):
            self.close()
            return 3
        except KeyboardInterrupt:
            self.close()
            return 130

    def _start(self, command, hub, runtime, lease, identity, *, paths, gpu_uuid):
        root = self.cache_root or paths.cache / "warm-workers"
        with private_directory(root, create=True), ExitStack() as stack:
            cache = tempfile.TemporaryDirectory(prefix="lease-", dir=root)
            stack.callback(cache.cleanup)
            cache_path = Path(cache.name)
            hub_path = cache_path / "hub"
            hub_path.mkdir(mode=0o700)
            read, write = os.pipe()
            response = stack.enter_context(os.fdopen(read, "r", encoding="ascii"))
            command[hub] = str(hub_path)
            command.extend(["--control-fd", str(write)])
            if self.seconds is not None:
                command.extend(["--warm-seconds", str(self.seconds)])
            try:
                environment = worker_environment(runtime, hub_path, gpu_uuid=gpu_uuid)
                environment.update(HOME=cache.name, TMPDIR=cache.name, TMP=cache.name, TEMP=cache.name,
                                   XDG_CACHE_HOME=cache.name, XDG_DATA_HOME=cache.name,
                                   XDG_CONFIG_HOME=cache.name, XDG_STATE_HOME=cache.name,
                                   CUDA_CACHE_PATH=str(cache_path / "cuda"))
                with measuring("worker_start_ms"):
                    process = subprocess.Popen(command, env=environment, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                        stderr=subprocess.PIPE, start_new_session=True, pass_fds=(lease, write), text=True,
                        encoding="utf-8", errors="replace")
            finally:
                os.close(write)
            self.process, self.response, self.cache, self.identity = process, response, cache, identity
            self.device_uuid = gpu_uuid
            self.log_thread = threading.Thread(target=_capture_warm_log,
                                               args=(process.stderr, cache_path / "stderr.log"), daemon=True)
            self.log_thread.start()
            stack.pop_all()


def _capture_warm_log(stream, path):
    limit = 64 * 1024
    with stream:
        try:
            with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as log:
                while block := stream.buffer.read(4096):
                    if limit:
                        limit -= log.write(block[:limit])
        except OSError:
            # Continue draining the pipe if private scratch fills.
            while stream.buffer.read(4096):
                pass
