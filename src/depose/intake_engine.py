"""Native file dictation for a serial background worker."""
from __future__ import annotations

import hashlib
import re
import time
from collections.abc import Callable
from contextlib import nullcontext
from functools import partial
from pathlib import Path

from . import keys, settings
from .adapters.local import supports_model_residency
from .dictation import DictationEngine, resolve, service_options
from .domain import ErrorCode, ProviderFailure
from .intake_client import IntakeError
from .intake_route import resolve_snapshot
from .local.assets import LocalError, LocalPaths
from .local.families import compute_types
from .native_timing import elapsed, measuring, timed
from .resolution import RoutePlan, resolve_pass
from .surface import pass_selections
from .pipeline.usage import NATIVE_DICTATION
from .stage_tools import invalid, run

_PEAK = re.compile(rb"max_volume: (-?[0-9.]+) dB")
_STORE_KINDS = frozenset({"pass", "secret-service", "file", "command", "environment"})
_KEY_REASONS = frozenset({
    "store-locked",
    "store-timeout",
    "absent",
    "store-missing",
    "store-empty",
    "store-refused",
    "store-mismatch",
})
_MESSAGES = {
    "settings": "Check the dictation setup and service limits",
    "closed": "The dictation engine is closed",
    "local-resources-unavailable": "The local model does not have enough available device memory",
    "silence": "The recording is silent",
    "empty": "Transcription returned no text",
    "partial": "Transcription did not cover the complete recording",
    "cancelled": "Transcription was cancelled",
    "exposure": "Possible cloud exposure could not be recorded",
    ErrorCode.INVALID_REQUEST.value: "Check that the recording is readable audio and the dictation setup is valid",
    ErrorCode.COST_CEILING_EXCEEDED.value: "The dictation spend limit was reached",
    ErrorCode.COST_UNVERIFIABLE.value: "Dictation spend could not be verified",
    ErrorCode.CREDENTIAL_UNAVAILABLE.value: "Check the dictation provider credential",
    "credential-store-locked": "Unlock the dictation key store and retry",
    "credential-rejected": "The dictation provider rejected the configured credential",
    ErrorCode.DISPATCH_INDETERMINATE.value: "The cloud attempt may have been sent without a usable response",
    ErrorCode.STORAGE_FAILURE.value: "Dictation could not store its usage receipt or use private scratch",
}


class NativeTranscriptionError(Exception):
    """A dictation failure safe to report without recording input or provider details."""

    def __init__(self, code: str, detail: dict | None = None):
        self.code = code
        self.detail = dict(detail) if detail else None
        super().__init__(_MESSAGES.get(code, "The dictation route could not transcribe the recording"))


def _store_label(source: dict) -> str | None:
    kind = source.get("kind")
    detail = source.get("detail")
    if kind not in _STORE_KINDS or not isinstance(detail, str) or not detail or keys.looks_like_key(detail):
        return None
    if kind == "pass":
        return f"pass:{detail}"
    if kind == "command":
        return f"command: {detail}"
    if kind == "environment":
        return f"environment: {detail}"
    if kind == "file":
        return "file"
    return "secret-service"


def _credential_failure(problem) -> tuple[str, dict | None]:
    args = problem.recovery[0].arguments if problem.recovery else {}
    if not isinstance(args, dict):
        return ErrorCode.CREDENTIAL_UNAVAILABLE.value, None
    detail = {}
    backend = args.get("backend")
    if backend not in keys.BACKENDS:
        route = args.get("route")
        if isinstance(route, str) and ":" in route:
            prefix = route.split(":", 1)[0]
            backend = prefix if prefix in keys.BACKENDS else None
        else:
            backend = None
    if backend:
        detail["backend"] = backend
    source = args.get("source")
    if isinstance(source, dict):
        if source.get("kind") in _STORE_KINDS:
            detail["store_kind"] = source["kind"]
        if label := _store_label(source):
            detail["store_label"] = label
    reason = args.get("reason")
    http_status = args.get("http_status")
    if reason in _KEY_REASONS:
        detail["reason"] = reason
    if reason in ("store-locked", "store-timeout"):
        return "credential-store-locked", detail or None
    if http_status in (401, 403):
        detail["reason"] = f"http-{http_status}"
        detail["http_status"] = http_status
        return "credential-rejected", detail
    return ErrorCode.CREDENTIAL_UNAVAILABLE.value, detail or None


@timed("audio_check_ms")
def _check_audio(path, runner, *, sealed_peak=None):
    if sealed_peak is not None:
        with path.open("rb") as audio:
            captured = hashlib.file_digest(audio, "sha256").hexdigest() == sealed_peak.sha256
        if captured:
            # A peak of one PCM unit is below -90 dBFS in signed 16-bit PCM.
            if sealed_peak.peak <= 1:
                raise invalid("source.silence", "The recording is silent")
            return
    # Measure near-digital silence in dBFS without exporting decoded audio.
    measured = run(runner, ["ffmpeg", "-hide_banner", "-nostdin", "-xerror", "-nostats", "-v", "info",
                            "-i", str(path), "-map", "0:a:0", "-af", "volumedetect", "-f", "null", "-"])
    peak = _PEAK.search(measured.stderr)
    if peak is None:
        raise invalid("source", "The recording contains no decodable audio")
    if float(peak[1]) <= -90:
        raise invalid("source.silence", "The recording is silent")


def _failure_info(result) -> tuple[str, dict | None]:
    if result.status == "cancelled":
        return "cancelled", None
    for problem in result.problems:
        if problem.field == "source.exposure":
            return "exposure", None
        if problem.field == "source.silence":
            return "silence", None
        if problem.field == "result.text":
            return "empty", None
    if not result.text and result.problems:
        problem = result.problems[0]
        if problem.code is ErrorCode.CREDENTIAL_UNAVAILABLE:
            return _credential_failure(problem)
        return problem.code.value, None
    if result.partial or result.status == "partial":
        return "partial", None
    if result.problems:
        problem = result.problems[0]
        if problem.code is ErrorCode.CREDENTIAL_UNAVAILABLE:
            return _credential_failure(problem)
        return problem.code.value, None
    return ("empty" if result.status == "succeeded" else "failed"), None


def _failure(result):
    return _failure_info(result)[0]


class NativeEngine:
    """Transcribe closed local recordings and return only complete, nonempty text.

    The caller owns the recording. Its callback durably marks possible exposure
    before each cloud POST and must tolerate repeated calls for chunks or retries.
    Failures raise NativeTranscriptionError with a content-free code and message.
    Calls to transcribe and close must be serialized.
    """

    def __init__(self):
        try:
            self._engine = DictationEngine(**service_options(settings.read()))
        except (OSError, ValueError, TypeError, ProviderFailure):
            raise NativeTranscriptionError("settings") from None
        self._closed = False
        self.last_edits = []

    def transcribe(self, path: Path, mark_exposed: Callable[[], None], *, routing=None, sealed_peak=None) -> str:
        self.last_edits = []
        if self._closed:
            raise NativeTranscriptionError("closed")
        if not callable(mark_exposed):
            raise NativeTranscriptionError("exposure")
        try:
            with measuring("route_resolve_ms"):
                source = str(path.absolute())
                request, policy, seconds = resolve_snapshot(routing, source) if routing is not None else (
                    resolve({}, self._engine.request_usd, source=source))
        except (OSError, ValueError, TypeError, ProviderFailure, IntakeError):
            raise NativeTranscriptionError("settings") from None
        try:
            worker = (None if routing is not None and routing.network_eligible
                      else self._engine.warm_worker(request, seconds))
            edits = []
            result = self._engine.run(request, policy, surface=NATIVE_DICTATION, mark_exposed=mark_exposed,
                                      worker=worker, check_audio=partial(_check_audio, sealed_peak=sealed_peak),
                                      keep_ogg_opus=True, require_text=True, _native_edits=edits)
        except Exception:
            raise NativeTranscriptionError("failed") from None
        if (prepare := result.timings.get("prepare")) is not None:
            elapsed("prepare_ms", prepare)
        if result.status != "succeeded" or result.partial or not (result.text or "").strip():
            code, detail = _failure_info(result)
            raise NativeTranscriptionError(code, detail=detail)
        self.last_edits = edits
        return result.text

    @property
    def warm_until(self):
        local = self._engine.warm
        if local and local.process is not None and local.process.poll() is None:
            return None if local.seconds is None else local.last_finished + local.seconds
        return 0

    def model_status(self):
        worker = self._engine.warm
        deadline = self.warm_until
        if deadline is not None and deadline <= time.monotonic():
            return {"state": "unloaded"}
        return {"state": "resident", "setup": self._engine.warm_setup[0], "pid": worker.process.pid,
                "lease_until": deadline, "admission": worker.last_admission}

    def control_model(self, action, routing=None):
        if action == "unload":
            self._engine.close_warm()
            return self.model_status()
        if action != "preload" or routing is None or routing.network_eligible or routing.pinned_route is None:
            raise NativeTranscriptionError("settings")
        try:
            request, policy, seconds = resolve_snapshot(routing, "-")
            if seconds == 0:
                raise NativeTranscriptionError("settings")
            selector, pinned, observed = next(pass_selections(policy, 0))
            resolved, _ = resolve_pass(pinned, 0, route=selector, observed=observed)
            if not resolved.data or not resolved.data["routes"]:
                raise NativeTranscriptionError("settings")
            route = RoutePlan.from_dict(resolved.data).routes[0].route
            if route.backend != "local" or not supports_model_residency(route.engine):
                raise NativeTranscriptionError("settings")
            worker = self._engine.warm_worker(request, seconds)
            compute = request["routing.compute_type"] or compute_types(route.engine, route.profile)[0]
            if worker.preload(engine=route.engine, profile=route.profile, model_digest=route.model_digest,
                              compute_type=compute,
                              paths=policy.paths or LocalPaths(), model_name=route.model,
                              margin=policy.gpu_memory_margin_mb):
                raise NativeTranscriptionError("failed")
        except LocalError as exc:
            if exc.code in ("engine-not-installed", "model-not-verified"):
                self._engine.close_warm()
            code = exc.code if exc.code == "local-resources-unavailable" else "settings"
            raise NativeTranscriptionError(code) from None
        except (IntakeError, OSError, ValueError, TypeError, ProviderFailure):
            raise NativeTranscriptionError("settings") from None
        return self.model_status()

    def connection_pool(self):
        pool = getattr(self._engine.transport, "connection_pool", None)
        return pool() if pool else nullcontext()

    def finish_metadata(self):
        self._engine.metadata.finish_pending()

    def close(self) -> None:
        if not self._closed:
            self.last_edits = []
            self._closed = True
            self._engine.close()
