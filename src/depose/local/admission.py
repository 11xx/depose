"""Parent-side CUDA admission without importing an engine or allocating GPU memory."""
from __future__ import annotations

import time
from dataclasses import asdict

from ..catalog import gpu_memory_requirement, aligner_memory_scaling
from ..native_timing import local_admitted, timed
from .assets import LocalError
from .gpu import measure_gpu, resident_memory



@timed("gpu_admit_ms")
def admit_gpu(profile, model, compute_type, margin_mb, *, observer=None, input_seconds=None,
              resident_pid=None, device_uuid=None):
    if type(margin_mb) is not int or margin_mb < 0:
        raise ValueError("GPU memory margin must be a nonnegative integer")
    observation = {"status": "not-applicable", "device": profile, "model": model,
                   "compute_type": compute_type, "margin_mb": margin_mb, "observed_at": time.time(),
                   "free_mb": None, "required_mb": None, "model_peak_mb": None, "units": "MiB"}
    if input_seconds is not None:
        observation["input_seconds"] = input_seconds
    if profile == "cuda":
        requirement = gpu_memory_requirement(model, compute_type, input_seconds=input_seconds)
        if model == "qwen3-align":
            observation["window_scaling"] = aligner_memory_scaling(input_seconds)
        measured = measure_gpu(environ={"CUDA_VISIBLE_DEVICES": device_uuid}) if device_uuid else measure_gpu()
        held_mb = resident_memory(device_uuid, resident_pid) if resident_pid is not None and device_uuid else None
        residual_mb = max(0, requirement.peak_mb - (held_mb or 0))
        observation.update(measured, requirement=asdict(requirement), model_peak_mb=requirement.peak_mb,
                           required_mb=residual_mb + margin_mb)
        if resident_pid is not None:
            observation.update(resident_mb=held_mb, residual_mb=residual_mb, phase="resident")
        observation["status"] = ("unmeasured" if observation["free_mb"] is None else
                                 "admitted" if observation["free_mb"] >= observation["required_mb"] else "refused")
    if observer:
        observer(observation)
    if observation["status"] == "refused":
        from .families import FAST_MODEL
        recovery = ("Free GPU memory and try again." if model == FAST_MODEL else
                    "Select verified CPU assets, free GPU memory, or use cloud." if compute_type == "bfloat16" else
                    "Select a smaller compute type, --profile cpu, free GPU memory, or use cloud.")
        raise LocalError("local-resources-unavailable",
            f"CUDA device {observation['device_index']} ({observation['device_uuid']}): "
            f"required {observation['required_mb']} MB "
            f"({observation.get('residual_mb', observation['model_peak_mb'])} model headroom + {margin_mb} margin), "
            f"free {observation['free_mb']} MB",
            recovery)
    local_admitted()
    return observation
