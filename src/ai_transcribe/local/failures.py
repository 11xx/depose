"""Typed pre-inference failures and operator-selected recovery."""
from __future__ import annotations

import re

from ..domain import ErrorCode, Problem, Recovery

COMPUTE_TYPES = {"cuda": ("float16", "int8_float16"), "cpu": ("int8",)}
_RESOURCE_ERROR = re.compile(
    r"\b(?:out[\s_-]+of[\s_-]+memory|CUDA_ERROR_OUT_OF_MEMORY|cudaErrorMemoryAllocation|"
    r"CUBLAS_STATUS_ALLOC_FAILED|CUDNN_STATUS_ALLOC_FAILED|std::bad_alloc|"
    r"(?:failed to|cannot) allocate (?:device |GPU |CUDA )?memory)\b", re.I)


def load_problem(error, route, compute_type, policy, *, cpu_available=False, preset="balanced"):
    message = error.get("message") or error.get("detail") or "Local worker could not complete preflight or load"
    arguments = {"route": route.id, "requested_device": route.profile,
                 "requested_compute_type": compute_type, "worker_error": error}
    code = error.get("code")
    if code in ("model-not-verified", "engine-not-installed", "language-required"):
        return Problem.make(ErrorCode(code), message, arguments=arguments)
    if (code != "local-resources-unavailable" and error.get("type") not in ("MemoryError", "bad_alloc", "std::bad_alloc")
            and not _RESOURCE_ERROR.search(message)):
        return Problem.make(ErrorCode.PREFLIGHT_UNAVAILABLE, message, arguments=arguments)

    local = {"engine": route.engine, "model": route.model_digest or route.model, "preset": None}
    recovery = []

    def retry(changes):
        recovery.append(Recovery("submit", {**arguments, "request_changes": changes,
                                             "operation_key": "mint", "bundle_dir": "fresh"}))

    if route.engine == "faster-whisper" and route.profile == "cuda" and compute_type != "int8_float16":
        retry({**local, "profile": "cuda", "compute_type": "int8_float16"})
    if route.profile != "cpu" and cpu_available:
        retry({**local, "profile": "cpu", "compute_type": "int8" if route.engine == "faster-whisper" else "float32"})
    gpu_memory = route.profile == "cuda" and error.get("type") != "MemoryError"
    recovery.append(Recovery("manual", {**arguments,
        "action": "free GPU memory" if gpu_memory else "free system memory",
        "then": "submit a new job with a fresh bundle directory and operation key"}))
    if policy.allow_cloud and not policy.offline:
        retry({"engine": None, "model": None, "profile": None, "compute_type": None,
               "preset": preset, "backend": "auto", "prefer": "cloud", "fallback": False, "max_cost_usd": policy.max_cost_usd,
               "price_max_age_days": policy.price_max_age_days, "offline": False})
    return Problem(ErrorCode.LOCAL_RESOURCES_UNAVAILABLE, message, "worker.load", tuple(recovery))
