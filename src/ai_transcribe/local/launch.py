from __future__ import annotations

import os
import signal
import subprocess
import tempfile
from contextlib import ExitStack
from pathlib import Path

from ..settings import effective_policy
from .admission import admit_gpu
from .assets import LocalError, LocalPaths, read_json
from .preflight import preflight
from .runtime import isolated_environment, load_lock, runtime_lock
from .worker import WorkerRequest


def worker_environment(runtime: dict, hub_cache: Path, *, gpu_uuid: str | None = None) -> dict[str, str]:
    env = isolated_environment()
    if gpu_uuid is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpu_uuid
    env.update(HF_HOME=str(hub_cache), HF_HUB_CACHE=str(hub_cache / "hub"),
               HUGGINGFACE_HUB_CACHE=str(hub_cache / "hub"),
               TRANSFORMERS_CACHE=str(hub_cache / "transformers"))
    site_packages = Path(runtime["path"]) / runtime["record"]["site_packages"]
    libraries = [site_packages / "nvidia" / package / "lib"
                 for package in ("cuda_runtime", "cublas", "cudnn", "cuda_nvrtc")]
    env["LD_LIBRARY_PATH"] = os.pathsep.join(str(path) for path in libraries if path.is_dir())
    return env


def launch_worker(request_path: Path, output_path: Path, *, profile: str, model_digest: str,
                  compute_type: str, paths: LocalPaths | None = None, log_path: Path | None = None,
                  model_name: str | None = None, gpu_memory_margin_mb: int | None = None,
                  admission_observer=None) -> int:
    """Run one verified attempt in the owned interpreter and a fresh hub cache."""
    paths = paths or LocalPaths()
    try:
        _, lock_digest, _ = load_lock(profile)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise LocalError("engine-not-installed", str(exc),
                         f"ai-transcribe local install faster-whisper --profile {profile}") from exc
    root = paths.runtimes / "faster-whisper" / lock_digest
    with runtime_lock(root) as lease:
        assets = preflight(profile, model_digest, paths=paths)
        if assets.runtime["record"]["lock_digest"] != lock_digest:
            raise LocalError("runtime-lock-invalid", "runtime lock changed during preflight",
                             "Retry the transcription with the current packaged lock.")
        WorkerRequest.from_dict(read_json(request_path))
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if output_path.exists():
            raise FileExistsError(output_path)
        with tempfile.TemporaryDirectory(prefix=".worker-hub-", dir=output_path.parent) as temporary, ExitStack() as stack:
            hub_cache = Path(temporary)
            command = [str(assets.python), "-I", "-B", "-m", "ai_transcribe.local.worker",
                       "--request", str(request_path.resolve()), "--output", str(output_path.resolve()),
                       "--model", str(assets.model_path.resolve()), "--model-manifest-digest",
                       assets.model["manifest_digest"], "--hub-cache", str(hub_cache.resolve()),
                       "--device", profile, "--compute-type", compute_type]
            try:
                streams = {}
                if log_path is not None:
                    log = stack.enter_context(log_path.open("xb"))
                    streams = {"stdout": log, "stderr": log}
                margin = (effective_policy().values["gpu_memory_margin_mb"] if gpu_memory_margin_mb is None
                          else gpu_memory_margin_mb)
                admission = admit_gpu(profile, model_name or model_digest, compute_type, margin,
                                      observer=admission_observer)
                process = subprocess.Popen(command, env=worker_environment(assets.runtime, hub_cache,
                                           gpu_uuid=admission.get("device_uuid")),
                                           start_new_session=True, pass_fds=(lease,), **streams)
            except OSError as exc:
                raise LocalError("engine-not-installed", f"worker cannot start: {exc}",
                                 f"ai-transcribe local install faster-whisper --profile {profile}") from exc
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
