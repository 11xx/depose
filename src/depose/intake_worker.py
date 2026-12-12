"""An inference process shared by consecutive takes and resident models."""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time
from contextlib import ExitStack
from functools import partial

from .native_timing import collect


class WorkerError(RuntimeError):
    def __init__(self, code, detail=None):
        super().__init__(code)
        self.code = code
        self.detail = detail if isinstance(detail, dict) else None


def _send(stream, data):
    stream.write(json.dumps(data, ensure_ascii=False).encode("utf-8") + b"\n")
    stream.flush()


def _receive(stream):
    line = stream.readline()
    if not line:
        raise EOFError
    return json.loads(line)


def _checked_edits(edits, text):
    """Only exact, ordered substitutions may accompany the private worker reply."""
    if not isinstance(edits, list):
        return []
    previous = growth = 0
    for edit in edits:
        if not isinstance(edit, dict) or edit.keys() != {"before", "after", "span", "output_span"}:
            return []
        before, after = edit["before"], edit["after"]
        if not all(isinstance(s, str) and s and s.isprintable() for s in (before, after)):
            return []
        for span in (edit["span"], edit["output_span"]):
            if not isinstance(span, list) or len(span) != 2 or any(type(n) is not int for n in span):
                return []
        a, b = edit["span"]
        x, y = edit["output_span"]
        if (a < previous or b - a != len(before) or x != a + growth or y - x != len(after)
                or text[x:y] != after or before == after):
            return []
        previous, growth = b, y - b
    return edits


class _Worker:
    def __init__(self, credentials, *, config=None):
        env = None if config is None else {**os.environ, "DEPOSE_CONFIG": str(config)}
        parent, child = socket.socketpair()
        try:
            with child:
                self.process = subprocess.Popen(
                    [sys.executable, "-I", "-m", "depose.intake_worker", str(child.fileno())],
                    pass_fds=(child.fileno(),), stdin=subprocess.DEVNULL, env=env)
            self.stream = parent.makefile("rwb")
        finally:
            parent.close()
        try:
            _send(self.stream, credentials)
        except BaseException:
            self.stream.close()
            self.process.wait()
            raise


class RecordingEngine:
    # A request cannot leave the worker until the controller acknowledges reserve.
    guards_upload = True
    # Keep the stateless relay worker (and its HTTP/2 connection pool) warm between
    # cloud takes without caching credentials or keeping local ASR models alive.
    RELAY_IDLE_SECONDS = 300.0

    def __init__(self, credentials, *, spawn=_Worker, config=None):
        self.credentials = credentials
        self.spawn = spawn if config is None else partial(spawn, config=config)
        self.worker = None
        self.draining = None
        self.timer = None
        self.lock = threading.Lock()
        self.closed = False
        self.warm_until = 0
        self.relay_until = 0.0
        self.last_edits = []
        self.timing = {}
        self.model = {"state": "unloaded"}
        self.idle = True

    def warm(self):
        with self.lock:
            if self.closed:
                raise WorkerError("closed")
            self.idle = False
            if self.timer:
                self.timer.cancel()
                self.timer = None
            if self.worker is None or self.worker.process.poll() is not None:
                if self.worker:
                    self.worker.stream.close()
                self.worker = self.spawn(self.credentials)
                self.warm_until = 0
                self.model = {"state": "unloaded"}
            return self.worker

    def transcribe(self, path, mark_exposed, *, routing=None, sealed_peak=None):
        self.last_edits = []
        self.timing = {}
        worker = self.warm()
        try:
            request = {"path": str(path)}
            if routing is not None:
                request["routing"] = routing.wire()
            if sealed_peak is not None:
                request["sealed_peak"] = sealed_peak.wire()
            _send(worker.stream, request)
            while True:
                reply = _receive(worker.stream)
                if "reserve" not in reply:
                    self._model_reply(reply)
                    self.timing = reply.get("timing", {})
                if "error" in reply:
                    raise WorkerError(reply["error"], detail=reply.get("detail"))
                if "text" in reply:
                    self.last_edits = _checked_edits(reply.get("edits"), reply["text"])
                    return reply["text"]
                if reply != {"reserve": True}:
                    raise WorkerError("transcription-failed")
                try:
                    mark_exposed()
                except Exception:
                    _send(worker.stream, False)
                else:
                    _send(worker.stream, True)
        except (OSError, EOFError, ValueError):
            raise WorkerError("worker-interrupted") from None

    def _model_reply(self, reply):
        with self.lock:
            self.warm_until = reply.get("warm_until", 0)
            self.model = reply.get("model", {"state": "unloaded"})

    def model_status(self):
        with self.lock:
            if self.draining is not None and self.worker is None:
                return {"state": "pending_unload"}
            if self.worker is None or self.worker.process.poll() is not None:
                return {"state": "unloaded"}
            if self.warm_until is None:
                return {**self.model, "idle_remaining_ms": None}
            remaining = self.warm_until - time.monotonic()
            if remaining <= 0:
                return {"state": "unloaded"}
            return {**self.model, "idle_remaining_ms": round(remaining * 1000)}

    def control_model(self, action, *, routing=None):
        with self.lock:
            current, draining = self.worker, self.draining
            if current is not None and current.process.poll() is None:
                self.idle = False
                if self.timer:
                    self.timer.cancel()
                    self.timer = None
                worker = current
            else:
                worker = None
        if worker is None:
            if action == "unload":
                if draining:
                    draining.process.wait()
                self._model_reply({})
                return
            worker = self.warm()
        request = {"model_action": action}
        if routing is not None:
            request["routing"] = routing.wire()
        try:
            _send(worker.stream, request)
            reply = _receive(worker.stream)
            self._model_reply(reply)
            if "error" in reply:
                raise WorkerError(reply["error"])
        except (OSError, EOFError, ValueError):
            raise WorkerError("worker-interrupted") from None

    def release(self):
        with self.lock:
            self.last_edits = []
            self.idle = True
            self.relay_until = time.monotonic() + self.RELAY_IDLE_SECONDS if self.warm_until == 0 else 0.0
            self._schedule_retirement()

    def _retirement_deadline(self):
        if self.warm_until is None:
            return None
        if self.warm_until == 0 and self.relay_until > 0:
            return self.relay_until
        return self.warm_until

    def _schedule_retirement(self):
        deadline = self._retirement_deadline()
        if (deadline is not None and self.idle and self.worker is not None
                and self.timer is None and not self.closed):
            grace = max(2, deadline - time.monotonic())
            self.timer = threading.Timer(grace, self._retire)
            self.timer.daemon = True
            self.timer.start()

    def _retire(self):
        with self.lock:
            self.timer = None
            deadline = self._retirement_deadline()
            if (deadline is None or not self.idle or self.closed
                    or self.worker is None or self.draining is not None):
                return
            if deadline > time.monotonic():
                self._schedule_retirement()
                return
            worker, self.worker = self.worker, None
            self.draining = worker
            worker.stream.close()
        worker.process.wait()
        with self.lock:
            self.draining = None
            self._schedule_retirement()

    def close(self):
        with self.lock:
            self.last_edits = []
            self.closed = True
            if self.timer:
                self.timer.cancel()
            current, draining = self.worker, self.draining
            self.worker = None
        if current:
            try:
                _send(current.stream, {"stop": True})
            except OSError:
                pass
            current.stream.close()
        for worker in (current, draining):
            if worker:
                try:
                    worker.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    worker.process.kill()
                    worker.process.wait()


def run(stream):
    from pathlib import Path
    from . import keys
    keys.adopt_one_off(_receive(stream))
    from .intake_audio import SealedPeak
    from .intake_engine import NativeEngine, NativeTranscriptionError
    from .intake_route import RouteSnapshot
    engine = None
    with ExitStack() as stack:
        try:
            try:
                engine = NativeEngine()
            except NativeTranscriptionError as exc:
                _send(stream, {"error": exc.code})
                return
            if pool := getattr(engine, "connection_pool", None):
                stack.enter_context(pool())
            while True:
                try:
                    request = _receive(stream)
                except EOFError:
                    engine.finish_metadata()
                    return
                if request == {"stop": True}:
                    return
                if "model_action" in request:
                    try:
                        routing = RouteSnapshot.parse(request["routing"]) if "routing" in request else None
                        model = engine.control_model(request["model_action"], routing)
                    except NativeTranscriptionError as exc:
                        reply = {"error": exc.code, "model": engine.model_status()}
                    except (TypeError, ValueError):
                        reply = {"error": "settings", "model": engine.model_status()}
                    else:
                        reply = {"model": model}
                    reply["warm_until"] = engine.warm_until
                    _send(stream, reply)
                    continue

                def reserve():
                    _send(stream, {"reserve": True})
                    if _receive(stream) is not True:
                        raise WorkerError("exposure")

                with collect() as timing:
                    try:
                        options = {"routing": RouteSnapshot.parse(request["routing"])} if "routing" in request else {}
                        if "sealed_peak" in request:
                            options["sealed_peak"] = SealedPeak.parse(request["sealed_peak"])
                        text = engine.transcribe(Path(request["path"]), reserve, **options)
                    except (TypeError, ValueError):
                        reply = {"error": "settings"}
                    except NativeTranscriptionError as exc:
                        reply = {"error": exc.code}
                        if exc.detail:
                            reply["detail"] = exc.detail
                    else:
                        reply = {"text": text}
                        if edits := _checked_edits(getattr(engine, "last_edits", None), text):
                            reply["edits"] = edits
                if timing:
                    reply["timing"] = timing
                if (deadline := engine.warm_until) != 0:
                    reply["warm_until"] = deadline
                if status := getattr(engine, "model_status", None):
                    reply["model"] = status()
                _send(stream, reply)
                # The controller owns the trace while the inference process sits idle.
                if "edits" in reply:
                    reply["edits"].clear()
        finally:
            if engine:
                engine.close()


if __name__ == "__main__":
    try:
        with socket.socket(fileno=int(sys.argv[1])) as control, control.makefile("rwb") as stream:
            run(stream)
    except (BrokenPipeError, ConnectionResetError, EOFError):
        pass
