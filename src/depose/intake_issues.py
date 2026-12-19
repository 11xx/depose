"""Fixed, content-free reasons shared by the indicator and recording history."""
from __future__ import annotations

PASTE_FAILURES = {
    "paste-settings-invalid": "Check paste settings, text saved",
    "paste-emacs-unavailable": "Emacs server unavailable, text saved",
    "paste-emacs-no-focus": "Focus an Emacs editing window, text saved",
    "paste-emacs-read-only": "Emacs buffer is read-only, text saved",
    "paste-emacs-unibyte": "Emacs buffer needs Unicode, text saved",
    "paste-command-unavailable": "Insertion command unavailable, text saved",
    "paste-focus-changed": "Focus changed, transcript saved",
    "paste-clipboard-unavailable": "Clipboard unavailable, text saved",
    "paste-dispatch-refused": "Paste refused, transcript saved",
    "paste-unconfirmed": "Paste unconfirmed, text saved",
}


CAPTURE_FAILURES = {
    "capture-no-samples": "No microphone samples",
    "capture-start-timeout": "Microphone did not start",
    "capture-source-unavailable": "Configured microphone unavailable",
    "capture-source-ended": "Microphone disconnected, audio saved",
    "capture-source-stop-timeout": "Microphone stalled, audio saved",
    "capture-encoder-drain-timeout": "Encoder stalled, audio saved",
    "capture-encoder-finalize-timeout": "Encoder stalled, audio saved",
    "capture-encoder-failed": "Encoder failed, inspect audio",
    "capture-output-incomplete": "Incomplete capture, audio saved",
    "capture-partial-sample": "Incomplete sample, audio saved",
    "capture-storage-failed": "Recording storage failed",
    "capture-worker-unavailable": "Audio tools unavailable",
    "capture-cleanup-timeout": "Recorder stalled, inspect audio",
    "capture-failed": "Capture interrupted, inspect audio",
}


CREDENTIAL_ISSUES = frozenset({
    "credential-unavailable",
    "credential-store-locked",
    "credential-rejected",
})


# Each transcription label leaves room for the indicator's audio-saved suffix.
_TRANSCRIPTION = {
    "live-session-limit": "Live session deadline reached",
    "live-reservation-timeout": "Live reservation expired",
    "live-request-budget": "Live request budget too low",
    "live-daily-budget": "Daily budget too low",
    "live-buffer-full": "Local audio buffer full",
    "live-invalid-audio": "Invalid live audio frame",
    "live-connect-timeout": "Live connection timed out",
    "live-connect-failed": "Live connection failed",
    "live-start-timeout": "Scribe startup timed out",
    "live-final-timeout": "Final transcript timed out",
    "live-segment-timeout": "Segment transcript timed out",
    "live-gateway-timeout": "Live connection timed out (504)",
    "live-upgrade-refused": "Live connection refused",
    "live-request-rejected": "Live request rejected (400)",
    "live-balance": "Check OpenRouter balance (402)",
    "live-access-denied": "Check Realtime access (403)",
    "live-rate-limited": "Live rate limit (429)",
    "live-bad-gateway": "Live gateway error (502)",
    "live-service-unavailable": "Live service unavailable (503)",
    "live-unavailable": "Live connection failed (502/503)",
    "live-protocol": "Unexpected Scribe response",
    "live-provider-error": "Scribe reported an error",
    "live-disconnected": "Live connection lost",
    "live-provider-duration": "Remote session limit reached",
    "live-provider-budget": "Remote budget reached",
    "live-idle-timeout": "Remote session idle timeout",
    "live-provider-closed": "Provider ended live session",
    "live-frame-rejected": "Live frame rejected",
    "live-access-revoked": "Live access revoked",
    "live-provider-rate": "Provider rate limit",
    "live-hold-expired": "Remote spend hold expired",
    "live-relay-error": "OpenRouter relay failed",
    "live-relay-buffer": "OpenRouter buffer full",
    "live-relay-restart": "OpenRouter restarted",
    "live-auth-unavailable": "Remote authorization unavailable",
    "live-provider-auth": "Scribe authentication failed",
    "live-provider-quota": "Scribe quota reached",
    "live-commit-throttled": "Scribe throttled transcript requests",
    "live-terms": "Scribe terms require acceptance",
    "live-provider-queue": "Scribe queue full",
    "live-provider-capacity": "Scribe capacity exhausted",
    "live-input": "Scribe input error",
    "live-invalid-request": "Scribe rejected request",
    "live-chunk-size": "Scribe audio chunk too large",
    "live-insufficient-audio": "Scribe detected too little audio",
    "live-transcriber": "Scribe transcription failed",
    "live-early-commit": "Unexpected transcript boundary",
    "live-empty-segment": "Empty transcript segment",
    "live-text-too-large": "Transcript segment too large",
    "live-metadata-unavailable": "Live metadata unavailable",
    "live-metadata-invalid": "Invalid live metadata",
    "live-zdr-unverified": "Zero retention unverified",
    "live-endpoint-unverified": "Live endpoint unverified",
    "live-setup-failed": "Live setup failed",
    "live-processing-failed": "Live processing failed",
    "empty": "No words returned",
    "empty-transcript": "No words returned",
    "silence": "Silent take",
    "partial": "Incomplete transcript",
    "exposure": "Upload accounting failed",
    "cancelled": "Cancelled",
    "latched-silence": "Stopped on silence",
    "settings": "Check dictation settings",
    "dispatch-indeterminate": "Upload outcome unknown",
    "cost-ceiling-exceeded": "Dictation spend limit",
    "cost-unverifiable": "Cannot verify cost",
    "worker-interrupted": "Transcription worker stopped",
    "local-resources-unavailable": "Local resources unavailable",
    "authority-missing": "Authorization missing",
    "storage-failure": "Transcription storage failed",
    "invalid-request": "Invalid transcription request",
    "cloud-unavailable": "Cloud transcription unavailable",
    "file-connect-timeout": "Cloud connection timed out",
    "file-connect-failed": "Cloud connection failed",
    "route-exhausted": "No usable transcription route",
    "engine-not-installed": "Engine not installed",
    "model-not-verified": "Model verification failed",
    "worker-start-failed": "Worker startup failed",
    "preflight-unavailable": "Local preflight unavailable",
    "language-required": "Choose a language",
    "language-unsupported": "Language unsupported",
    "generation-truncated": "Transcript truncated",
    "executable-changed": "Transcription executable changed",
    "executable-invalid": "Invalid transcription executable",
    "regions-unavailable": "Audio segmentation unavailable",
    "regions-failed": "Audio segmentation failed",
    "alignment-failed": "Transcript alignment failed",
    "alignment-unavailable": "Transcript alignment unavailable",
    "transcription-failed": "Transcription failed",
}
_HTTP_LABELS = {
    400: "Request rejected", 402: "Billing refused", 403: "Access denied",
    404: "Endpoint unavailable", 408: "Request timed out", 413: "Upload too large",
    415: "Audio type unsupported", 422: "Request rejected", 429: "Rate limited",
    500: "Server error", 502: "Gateway error", 503: "Service unavailable", 504: "Gateway timeout",
}
for _status, _label in _HTTP_LABELS.items():
    _TRANSCRIPTION[f"file-http-{_status}"] = f"{_label} ({_status})"
    _TRANSCRIPTION[f"partial-http-{_status}"] = f"Chunk failed ({_status})"

TRANSCRIPTION_FAILURES = _TRANSCRIPTION.keys() | CREDENTIAL_ISSUES

_OTHER = {
    "audio-export-failed": "Voice note export failed, audio saved",
    "audio-ready-to-paste": "Voice note saved, check destination",
    "recording-incomplete": "Capture interrupted, inspect audio",
    "capture-checkpoint-failed": "Recording storage failed, inspect audio",
    "paste-dispatched": "Pasted, archive update failed",
    "paste-archive-failed": "Pasted, archive update failed",
    "transcript-storage-failed": "Transcript save failed, inspect take",
    "text-ready-to-paste": "Transcript saved, check destination",
    "transcript-unavailable": "Transcript unavailable",
    "service-interrupted": "Service interrupted",
    "service-stopped": "Service stopped",
    "metadata-unavailable": "Recording details unavailable",
    "microphone-start-failed": "Microphone unavailable",
    "credential-store-locked": "Key store locked",
    "credential-unavailable": "Key unavailable",
    "credential-rejected": "Key rejected",
}


def http_failure(status, *, partial):
    if type(status) is int and status in _HTTP_LABELS:
        return f"partial-http-{status}" if partial else f"file-http-{status}"
    return None


# Joins a failure to what was kept, as in "Focus changed, transcript saved".
DETAIL = ", "


def failure_message(issue):
    if issue in _TRANSCRIPTION:
        return _TRANSCRIPTION[issue] + DETAIL + "audio saved"
    return PASTE_FAILURES.get(issue) or CAPTURE_FAILURES.get(issue) or _OTHER.get(issue, "Check saved take")


def history_label(issue):
    if issue in ("paste-dispatched", "paste-archive-failed"):
        return "Paste sent, archive failed"
    return failure_message(issue).partition(DETAIL)[0]
