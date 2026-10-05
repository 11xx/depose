"""Sampled memory observations including other resident GPU applications."""
from __future__ import annotations

import os
import shutil
import subprocess
import threading
from pathlib import Path


def tree_rss(root):
    processes = {}
    for path in Path("/proc").iterdir():
        if not path.name.isdigit():
            continue
        try:
            fields = dict(line.split(":", 1) for line in (path / "status").read_text().splitlines())
            processes[int(path.name)] = (int(fields["PPid"]), int(fields.get("VmRSS", "0 kB").split()[0]) * 1024)
        except (OSError, ValueError, KeyError):
            continue
    if root not in processes:
        raise OSError("process RSS unavailable")
    selected = {root}
    while True:
        children = {pid for pid, (parent, _) in processes.items() if parent in selected}
        expanded = selected | children
        if expanded == selected:
            return sum(processes[pid][1] for pid in selected)
        selected = expanded


def gpu_memory(command):
    completed = subprocess.run([command, "--query-gpu=index,memory.used,memory.total",
                                "--format=csv,noheader,nounits"], capture_output=True, text=True,
                               check=True, timeout=2)
    result = {}
    for line in completed.stdout.splitlines():
        index, used, total = (int(value.strip()) for value in line.split(","))
        result[str(index)] = {"used_bytes": used * 1024 ** 2, "total_bytes": total * 1024 ** 2}
    if not result:
        raise ValueError("nvidia-smi returned no GPU memory observations")
    return result


class ResourceSampler:
    def __init__(self, interval=.5, *, rss_reader=None, gpu_reader=None):
        self.interval = interval
        self.rss_reader = rss_reader or (lambda: tree_rss(os.getpid()))
        command = shutil.which("nvidia-smi") if gpu_reader is None else None
        self.gpu_reader = gpu_reader or ((lambda: gpu_memory(command)) if command else None)
        self.stop = threading.Event()
        self.rss = {"scope": "benchmark-process-and-descendants", "peak_bytes": None,
                    "samples": 0, "unavailable_reason": None}
        self.vram = {"scope": "total-device-including-resident-applications", "devices": {},
                     "samples": 0, "unavailable_reason": None if self.gpu_reader else "nvidia-smi absent"}

    def sample(self):
        try:
            value = self.rss_reader()
            self.rss["peak_bytes"] = max(value, self.rss["peak_bytes"] or 0)
            self.rss["samples"] += 1
        except (OSError, ValueError) as exc:
            self.rss["unavailable_reason"] = str(exc)
        if self.gpu_reader:
            try:
                observations = self.gpu_reader()
                if not observations:
                    raise ValueError("GPU memory observations unavailable")
                for index, value in observations.items():
                    device = self.vram["devices"].setdefault(index, {
                        "baseline_bytes": value["used_bytes"], "peak_bytes": 0,
                        "total_bytes": value["total_bytes"]})
                    device["peak_bytes"] = max(device["peak_bytes"], value["used_bytes"])
                self.vram["samples"] += 1
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                self.vram["unavailable_reason"] = str(exc)

    def _poll(self):
        while not self.stop.wait(self.interval):
            self.sample()

    def __enter__(self):
        self.sample()
        self.thread = threading.Thread(target=self._poll, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join()
        self.sample()

    def report(self):
        for metric in (self.rss, self.vram):
            metric["status"] = ("partial" if metric["unavailable_reason"] else "available") if metric["samples"] else "unavailable"
        return {"sampling_interval_seconds": self.interval, "rss": self.rss, "vram": self.vram}
