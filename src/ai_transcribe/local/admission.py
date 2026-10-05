"""Parent-side CUDA admission without importing an engine or allocating GPU memory."""
from __future__ import annotations

import csv
import os
import subprocess
import time
from dataclasses import asdict

from ..catalog import gpu_memory_requirement, aligner_memory_scaling
from .assets import LocalError


def selected_device(environ=None):
    environ = os.environ if environ is None else environ
    visible = environ.get("CUDA_VISIBLE_DEVICES")
    return "0" if visible is None else visible.split(",", 1)[0].strip()


def measure_gpu(*, runner=None, environ=None):
    device = selected_device(environ)
    unknown = {"device_selector": device, "free_mb": None, "total_mb": None,
               "device_index": None, "device_uuid": None}
    if not device or device == "-1":
        return {**unknown, "reason": "no visible CUDA device"}
    if device.startswith("MIG-"):
        return {**unknown, "reason": "MIG partition memory query unavailable"}
    try:
        result = (runner or subprocess.run)(
            ["nvidia-smi", f"--id={device}", "--query-gpu=index,uuid,memory.free,memory.total",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5, check=True)
        rows = list(csv.reader(result.stdout.splitlines(), skipinitialspace=True))
        if len(rows) != 1 or len(rows[0]) != 4:
            raise ValueError("expected one GPU observation")
        index, uuid, free, total = (item.strip() for item in rows[0])
        index, free, total = int(index), int(free), int(total)
        if index < 0 or not uuid.startswith("GPU-") or not 0 <= free <= total or total <= 0:
            raise ValueError("invalid GPU observation")
        return {"device_selector": device, "device_index": index, "device_uuid": uuid,
                "free_mb": free, "total_mb": total, "reason": None}
    except (OSError, subprocess.SubprocessError, ValueError, UnicodeError) as exc:
        return {**unknown, "reason": f"GPU memory query unavailable ({type(exc).__name__})"}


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
                    "Select a smaller compute type, --device cpu, free GPU memory, or use cloud.")
        raise LocalError("local-resources-unavailable",
            f"CUDA device {observation['device_index']} ({observation['device_uuid']}): "
            f"required {observation['required_mb']} MB "
            f"({observation['model_peak_mb']} model + {margin_mb} margin), free {observation['free_mb']} MB",
            recovery)
    return observation
