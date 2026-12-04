"""Parent-side CUDA admission without importing an engine or allocating GPU memory."""
from __future__ import annotations

import time
from dataclasses import asdict

from ..catalog import gpu_memory_requirement, aligner_memory_scaling
from ..native_timing import local_admitted, timed
from .assets import LocalError
from .gpu import measure_gpu, selected_device



@timed("gpu_admit_ms")
def admit_gpu(profile, model, compute_type, margin_mb, *, observer=None, input_seconds=None):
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
        observation.update(measure_gpu(), requirement=asdict(requirement), model_peak_mb=requirement.peak_mb,
                           required_mb=requirement.peak_mb + margin_mb)
        observation["status"] = ("unmeasured" if observation["free_mb"] is None else
                                 "admitted" if observation["free_mb"] >= observation["required_mb"] else "refused")
    if observer:
        observer(observation)
    if observation["status"] == "refused":
        recovery = ("Select verified CPU assets, free GPU memory, or use cloud." if compute_type == "bfloat16" else
                    "Select a smaller compute type, --profile cpu, free GPU memory, or use cloud.")
        raise LocalError("local-resources-unavailable",
            f"CUDA device {observation['device_index']} ({observation['device_uuid']}): "
            f"required {observation['required_mb']} MB "
            f"({observation['model_peak_mb']} model + {margin_mb} margin), free {observation['free_mb']} MB",
            recovery)
    local_admitted()
    return observation
