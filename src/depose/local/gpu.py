"""Allocation-free CUDA observations and chunk-boundary pressure checks."""
from __future__ import annotations

import csv
import os
import subprocess
import time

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


def check_chunk_margin(device, margin_mb, writer, chunk):
    if type(margin_mb) is not int or margin_mb < 0:
        raise ValueError("GPU memory margin must be a nonnegative integer")
    if device != "cuda":
        return
    observation = measure_gpu()
    free = observation["free_mb"]
    status = "unmeasured" if free is None else "admitted" if free >= margin_mb else "yielded"
    writer.emit("gpu-memory", chunk=chunk, observation={**observation, "status": status,
        "margin_mb": margin_mb, "units": "MiB", "observed_at": time.time(), "phase": "between-chunks"})
    if status == "yielded":
        raise LocalError("local-resources-unavailable",
            f"CUDA chunk boundary: free {free} MiB is below the {margin_mb} MiB margin",
            "Retain completed evidence; free GPU memory or select CPU/cloud for a fresh job.")


def resident_memory(device_uuid, pid, *, runner=None):
    """Observe the pinned process's CUDA allocation, if the driver exposes it."""
    try:
        result = (runner or subprocess.run)(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_gpu_memory", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=True)
        for row in csv.reader(result.stdout.splitlines(), skipinitialspace=True):
            if len(row) != 3 or row[0].strip() != device_uuid or row[1].strip() != str(pid):
                continue
            size = int(row[2].strip())
            return size if size >= 0 else None
    except (OSError, subprocess.SubprocessError, ValueError, UnicodeError):
        return None
    return None
