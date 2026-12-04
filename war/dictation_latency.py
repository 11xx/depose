"""Time native dictation with generated Opus fixtures and a stub paste target."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import socket
import subprocess
import tempfile
import time
from pathlib import Path

from depose.intake_controller import Controller
from depose.intake_store import History
from depose.intake_worker import RecordingEngine
from war.local_resources import ResourceSampler


class FixtureCapture:
    def __init__(self, fixture, path, **callbacks):
        self.fixture = fixture
        self.path = path

    def start(self):
        shutil.copyfile(self.fixture, self.path)
        self.path.chmod(0o600)

    def finish(self):
        return self.path


class Indicator:
    def update(self, *args, **kwargs):
        pass

    def close(self):
        pass


def cache_pages(model):
    with model.open("rb") as stream:
        os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    return int(subprocess.check_output(["fincore", "--bytes", "--noheadings", "-o", "RES", str(model)],
                                       text=True).strip())


def benchmark(args, directory):
    config = directory / "config.toml"
    config.write_text(f'[setups.dictation.routing]\nbackend = "local"\n'
                      f'model = "local:faster-whisper:{args.profile}:large-v3"\noffline = true\n'
                      f'[setups.dictation.service]\nwarm_seconds = {args.lease}\n')
    observed = []
    engine = RecordingEngine({}, config=config)

    def capture(path, **callbacks):
        return FixtureCapture(args.fixture, path, **callbacks)

    def timing(take, outcome, stages):
        observed.append((outcome, stages))

    service = Controller(History(directory / "takes"), capture, lambda path: path, engine, Indicator(),
                         lambda: None, lambda *_: None, lambda: False, timing)
    try:
        for index in range(args.runs):
            if index and args.idle_gap:
                time.sleep(args.idle_gap)
            resident_bytes = cache_pages(args.evict_model) if args.evict_model else None
            with ResourceSampler(interval=.05) as sampler:
                service.start()
                if args.capture_gap:
                    time.sleep(args.capture_gap)
                service.stop()
                service.processing.submit(lambda: None).result(timeout=180)
                outcome, stages = observed.pop()
            print(json.dumps({"run": index + 1, "outcome": outcome, "stages": stages,
                              "warm_model": bool(engine.warm_until),
                              "model_resident_bytes_after_eviction": resident_bytes,
                              "resources": sampler.report()}), flush=True)
            if outcome != "paste-dispatched":
                return 1
    finally:
        service.close()
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--sandbox", type=Path, required=True, help="Root containing the private HOME and XDG directories")
    parser.add_argument("--profile", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--lease", type=int, default=0)
    parser.add_argument("--idle-gap", type=float, default=0)
    parser.add_argument("--capture-gap", type=float, default=0, help="Seconds between synthetic key-down and key-up")
    parser.add_argument("--evict-model", type=Path, help="Use a private model copy and observe its resident file bytes")
    args = parser.parse_args()
    if {name for _, name in socket.if_nameindex()} != {"lo"}:
        parser.error("run in an isolated network namespace")
    if args.runs < 1 or not 0 <= args.lease <= 3600 or min(args.idle_gap, args.capture_gap) < 0:
        parser.error("invalid run count, lease or idle gap")
    sandbox = args.sandbox.resolve(strict=True)
    for name in ("HOME", "XDG_STATE_HOME", "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "TMPDIR"):
        if not os.environ.get(name) or not Path(os.environ[name]).resolve().is_relative_to(sandbox):
            parser.error(f"{name} must be under the benchmark sandbox")
    if args.evict_model and (not args.evict_model.resolve().is_relative_to(
            Path(os.environ["XDG_CACHE_HOME"]).resolve()) or args.evict_model.stat().st_nlink != 1):
        parser.error("the eviction target must be a private model copy under XDG_CACHE_HOME")
    print(json.dumps({"fixture_sha256": hashlib.sha256(args.fixture.read_bytes()).hexdigest(),
                      "profile": args.profile, "lease_seconds": args.lease, "idle_gap_seconds": args.idle_gap, "capture_gap_seconds": args.capture_gap}),
          flush=True)
    with tempfile.TemporaryDirectory(prefix="dictation-latency-") as name:
        return benchmark(args, Path(name))


if __name__ == "__main__":
    raise SystemExit(main())
