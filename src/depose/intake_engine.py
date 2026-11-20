"""Native file dictation for a serial background worker."""
from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

from . import settings
from .dictation import DictationEngine, resolve, service_options
from .domain import ErrorCode, ProviderFailure
from .pipeline.usage import NATIVE_DICTATION
from .stage_tools import invalid, run

_PEAK = re.compile(rb"max_volume: (-?[0-9.]+) dB")
_MESSAGES = {
    "settings": "Check the dictation setup and service limits",
    "closed": "The dictation engine is closed",
    "silence": "The recording is silent",
    "empty": "Transcription returned no text",
    "partial": "Transcription did not cover the complete recording",
    "cancelled": "Transcription was cancelled",
    "exposure": "Possible cloud exposure could not be recorded",
    ErrorCode.INVALID_REQUEST.value: "Check that the recording is readable audio and the dictation setup is valid",
    ErrorCode.COST_CEILING_EXCEEDED.value: "The dictation spend limit was reached",
    ErrorCode.COST_UNVERIFIABLE.value: "Dictation spend could not be verified",
    ErrorCode.CREDENTIAL_UNAVAILABLE.value: "Check the dictation provider credential",
    ErrorCode.DISPATCH_INDETERMINATE.value: "The cloud attempt may have been sent without a usable response",
    ErrorCode.STORAGE_FAILURE.value: "Dictation could not store its usage receipt or use private scratch",
}


class NativeTranscriptionError(Exception):
    """A dictation failure safe to report without recording input or provider details."""

    def __init__(self, code: str):
        self.code = code
        super().__init__(_MESSAGES.get(code, "The dictation route could not transcribe the recording"))


def _check_audio(path, runner):
    # Measure near-digital silence in dBFS without exporting decoded audio.
    measured = run(runner, ["ffmpeg", "-hide_banner", "-nostdin", "-xerror", "-nostats", "-v", "info",
                            "-i", str(path), "-map", "0:a:0", "-af", "volumedetect", "-f", "null", "-"])
    peak = _PEAK.search(measured.stderr)
    if peak is None:
        raise invalid("source", "The recording contains no decodable audio")
    if float(peak[1]) <= -90:
        raise invalid("source.silence", "The recording is silent")


def _failure(result):
    if result.status == "cancelled":
        return "cancelled"
    for problem in result.problems:
        if problem.field == "source.exposure":
            return "exposure"
        if problem.field == "source.silence":
            return "silence"
        if problem.field == "result.text":
            return "empty"
    if not result.text and result.problems:
        return result.problems[0].code.value
    if result.partial or result.status == "partial":
        return "partial"
    if result.problems:
        return result.problems[0].code.value
    return "empty" if result.status == "succeeded" else "failed"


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

    def transcribe(self, path: Path, mark_exposed: Callable[[], None]) -> str:
        if self._closed:
            raise NativeTranscriptionError("closed")
        if not callable(mark_exposed):
            raise NativeTranscriptionError("exposure")
        try:
            request, policy, seconds = resolve({}, self._engine.request_usd, source=str(path.absolute()))
        except (OSError, ValueError, TypeError, ProviderFailure):
            raise NativeTranscriptionError("settings") from None
        try:
            worker = self._engine.warm_worker(request, seconds)
            result = self._engine.run(request, policy, surface=NATIVE_DICTATION, mark_exposed=mark_exposed,
                                      worker=worker, check_audio=_check_audio, keep_ogg_opus=True, require_text=True)
        except Exception:
            raise NativeTranscriptionError("failed") from None
        if result.status != "succeeded" or result.partial or not (result.text or "").strip():
            raise NativeTranscriptionError(_failure(result))
        return result.text

    @property
    def warm_until(self):
        local = self._engine.warm
        if local and local.process is not None and local.process.poll() is None:
            return local.last_finished + local.seconds
        return 0

    def finish_metadata(self):
        self._engine.metadata.finish_pending()

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._engine.close()
