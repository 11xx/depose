"""Coordinate microphone custody, serial inference and delivery to the originating window."""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from .intake_client import IntakeError


_PASTE_FAILURES = {
    "paste-focus-changed": "Focus changed · transcript saved",
    "paste-clipboard-unavailable": "Clipboard unavailable · text saved",
    "paste-dispatch-refused": "Paste refused · transcript saved",
    "paste-unconfirmed": "Paste unconfirmed · text saved",
}


_CAPTURE_FAILURES = {
    "capture-no-samples": "No microphone samples",
    "capture-start-timeout": "Microphone did not start",
    "capture-source-ended": "Microphone disconnected · audio saved",
    "capture-source-stop-timeout": "Microphone stalled · audio saved",
    "capture-encoder-drain-timeout": "Encoder stalled · audio saved",
    "capture-encoder-finalize-timeout": "Encoder stalled · audio saved",
    "capture-encoder-failed": "Encoder failed · inspect audio",
    "capture-output-incomplete": "Incomplete capture · audio saved",
    "capture-partial-sample": "Incomplete sample · audio saved",
    "capture-storage-failed": "Recording storage failed",
    "capture-worker-unavailable": "Audio tools unavailable",
    "capture-cleanup-timeout": "Recorder stalled · inspect audio",
    "capture-failed": "Capture interrupted · inspect audio",
}


@dataclass
class _RetiredTranscript:
    id: str
    text: str
    unconfirmed: bool = False


class Controller:
    def __init__(self, history, capture, salvage, engine, indicator, focus, paste, keep, timing=None):
        self.history = history
        self.capture = capture
        self.salvage = salvage
        self.engine = engine
        self.indicator = indicator
        self.focus = focus
        self.paste = paste
        self.keep = keep
        self.active = None
        self.visible_take = None
        self.timing = timing
        self.clocks = {}
        self.jobs = set()
        self.retired_transcript = None
        self.last_paste = None
        self.lock = threading.RLock()
        self.last_key = (-1, "")
        self.processing = ThreadPoolExecutor(1, thread_name_prefix="dictation-delivery")
        self.finalizing = ThreadPoolExecutor(1, thread_name_prefix="dictation-seal")
        self.checkpoints = ThreadPoolExecutor(1, thread_name_prefix="dictation-checkpoint")

    def _show(self, state, **kwargs):
        try:
            self.indicator.update(state, **kwargs)
        except (OSError, RuntimeError, ValueError):
            pass

    def _level(self, identifier, level):
        with self.lock:
            if self.active and self.active[0].id == identifier:
                self._show("recording", level=level)

    def key(self, action, tick):
        with self.lock:
            previous, edge = self.last_key
            if tick < previous or (tick == previous and edge == "stop" and action == "start"):
                return self.status()
            self.last_key = (tick, action)
            return self.start() if action == "start" else self.stop()

    def _lost_capture(self, identifier):
        with self.lock:
            if self.active and self.active[0].id == identifier:
                self.stop()

    def start(self):
        with self.lock:
            if self.active:
                return self.active[0].describe()
            received = time.monotonic_ns()
            self.visible_take = None
            self._show("starting")
            target = self.focus()
            try:
                keep = self.keep()
            except Exception as exc:
                self._show("failed", text="Check dictation settings")
                raise IntakeError("Check dictation settings before recording") from exc
            try:
                take = self.history.new(keep)
            except OSError as exc:
                self._show("failed", text="Recording storage unavailable")
                raise IntakeError("Recording storage is unavailable") from exc
            self.visible_take = take.id
            capture = self.capture(take.audio, on_level=lambda v: self._level(take.id, v),
                                   on_error=lambda: self._lost_capture(take.id))
            try:
                capture.start()
            except Exception as exc:
                code = getattr(exc, "code", None)
                issue = code if code in _CAPTURE_FAILURES else "microphone-start-failed"
                take.update(state="failed", issue=issue)
                self._show("failed", text=_CAPTURE_FAILURES.get(issue, "Microphone unavailable"))
                raise IntakeError("Microphone unavailable; inspect the saved take") from exc
            self.clocks[take.id] = {"start": received, "audio": time.monotonic_ns()}
            stopped = threading.Event()
            checkpoint = self.checkpoints.submit(self.history.checkpoint, take, stopped)
            self.active = (take, capture, target, stopped, checkpoint)
            self._show("recording")
            if warm := getattr(self.engine, "warm", None):
                try:
                    warm()
                except OSError:
                    pass
            return take.describe()

    def stop(self):
        with self.lock:
            if not self.active:
                return {"state": "idle"}
            take, capture, target, stopped, checkpoint = self.active
            self.active = None
            self.jobs.add(take.id)
            self.clocks[take.id]["release"] = time.monotonic_ns()
            if request_stop := getattr(capture, "request_stop", None):
                request_stop()
            stopped.set()
            self._show("processing")
            clock = self.clocks[take.id]

            def seal():
                path = capture.finish()
                clock["sealed"] = time.monotonic_ns()
                return path

            sealing = self.finalizing.submit(seal)
            self.processing.submit(self._work, take, target, sealing, checkpoint)
            return {"id": take.id, "state": "finishing"}

    def submit(self, identifier, *, paste_only, accept_charge):
        with self.lock:
            if identifier in self.jobs or (self.active and identifier == self.active[0].id):
                raise IntakeError("This take is already active")
            take = self.history.read(identifier)
            text = take.text()
            if paste_only:
                if not text or not text.strip():
                    raise IntakeError("This take has no saved transcript; use retry")
                return self._queue_paste(identifier, self.focus())
            if text and take.state in ("pasting", "dispatched"):
                raise IntakeError("Paste may already have been dispatched; use paste to insert again")
            if not text and take.exposed and not accept_charge:
                raise IntakeError("A previous upload may have incurred a charge; use --accept-possible-charge")
            target = self.focus()
            self._begin_delivery(identifier)
            self.processing.submit(self._work, take, target, None)
            return {"id": identifier, "state": "queued"}

    def paste_last(self):
        with self.lock:
            if self.jobs:
                raise IntakeError("Already processing dictation; wait for delivery to finish")
            target = self.focus()
            retired = self.retired_transcript
            take = self.history.latest_text_take(after=retired.id if retired else "")
            if take is not None:
                if take.state == "pasting":
                    raise IntakeError(f"Paste unconfirmed for {take.id}; use paste {take.id} to insert again")
                return self._queue_paste(take.id, target, implicit=True)
            if retired is None:
                raise IntakeError("No transcript available to reinsert")
            if retired.unconfirmed:
                raise IntakeError("Paste unconfirmed for the last transcript")
            return self._queue_paste(retired.id, target, retired=retired)

    def _begin_delivery(self, identifier):
        self.jobs.add(identifier)
        self.clocks[identifier] = {}
        if not self.active:
            self.visible_take = identifier
            self._show("processing")

    def _queue_paste(self, identifier, target, *, implicit=False, retired=None):
        self._begin_delivery(identifier)
        self.processing.submit(self._paste_saved, identifier, target, implicit, retired)
        return {"id": identifier, "state": "queued"}

    def _paste_saved(self, identifier, target, implicit, retired):
        clock = self.clocks[identifier]
        issue = "transcript-unavailable"
        dispatched = False
        try:
            if retired is None:
                take = self.history.read(identifier)
                text = take.text()
                if not text or not text.strip():
                    return
                if implicit and take.state == "pasting":
                    issue = "paste-unconfirmed"
                    return
                issue = "transcript-storage-failed"
                pasting = take.update(state="pasting", issue="")
            else:
                text = retired.text
            try:
                self.paste(text, target)
            except Exception as exc:
                code = getattr(exc, "code", None)
                issue = code if code in _PASTE_FAILURES else "paste-unconfirmed"
                if retired is not None:
                    retired.unconfirmed = issue == "paste-unconfirmed"
                elif issue == "paste-unconfirmed":
                    pasting.update(issue=issue)
                else:
                    state = take.state if take.state in ("pasting", "dispatched") else "ready"
                    pasting.update(state=state, issue=take.issue if state == "pasting" else issue)
                return
            clock["paste"] = time.monotonic_ns()
            dispatched = True
            if retired is None:
                issue = "paste-archive-failed"
                self._record_delivery(take, text)
            issue = "paste-dispatched"
            self._show_delivered(identifier, text)
        except (OSError, ValueError, KeyError, TypeError):
            pass
        finally:
            with self.lock:
                self.last_paste = {"id": identifier, "state": "dispatched" if dispatched else "failed", "issue": issue}
                if issue != "paste-dispatched" and not self.active and self.visible_take == identifier:
                    message = _PASTE_FAILURES.get(issue, {
                        "transcript-storage-failed": "Transcript storage unavailable",
                        "paste-archive-failed": "Pasted · archive update failed",
                    }.get(issue, "Transcript unavailable"))
                    if retired is not None:
                        message = message.partition(" · ")[0]
                    self._show("failed", text=message)
            self._finish(identifier, clock, issue)

    def _record_delivery(self, take, text):
        take.delivered()
        if not take.keep:
            with self.lock:
                if self.retired_transcript is None or self.retired_transcript.id < take.id:
                    self.retired_transcript = _RetiredTranscript(take.id, text)

    def _show_delivered(self, identifier, text):
        with self.lock:
            if not self.active and self.visible_take == identifier:
                if self.jobs - {identifier}:
                    self._show("processing")
                else:
                    self._show("delivered", text=text)

    def _work(self, take, target, sealing, checkpoint=None):
        issue = "recording-incomplete"
        clock = self.clocks[take.id]
        try:
            audio = sealing.result() if sealing is not None else None
            if checkpoint:
                issue = "capture-checkpoint-failed"
                checkpoint.result()
            text = take.text() if sealing is None else None
            if not text:
                if audio is None:
                    issue = "recording-incomplete"
                    audio = self.salvage(take.audio)
                    if audio is None:
                        raise IntakeError("No playable Opus pages")
                if sealing is None:
                    take = take.update(state="processing", issue="", paste_on_text=True)
                issue = "transcription-failed"

                def exposed():
                    nonlocal take
                    if not take.exposed:
                        take = take.update(state="processing", exposed=True, issue="")
                    clock.setdefault("admitted", time.monotonic_ns())

                text = self.engine.transcribe(audio, exposed)
                clock["text"] = time.monotonic_ns()
                if not text or not text.strip():
                    raise IntakeError("empty-transcript")
                issue = "transcript-storage-failed"
                # The durable manifest already requests paste on publication of this text.
                take.save_text(text)
            else:
                take = take.update(state="pasting", issue="")
            issue = "text-ready-to-paste"
            self.paste(text, target)
            clock["paste"] = time.monotonic_ns()
            issue = "paste-dispatched"
            self._show_delivered(take.id, text)
            self._record_delivery(take, text)
        except Exception as exc:
            # A committed transcript always takes precedence over another inference attempt.
            code = getattr(exc, "code", None)
            allowed = {"empty", "silence", "partial", "exposure", "cancelled", "settings",
                       "dispatch-indeterminate", "cost-ceiling-exceeded", "cost-unverifiable",
                       "worker-interrupted", "authority-missing", "credential-unavailable", "storage-failure", "invalid-request"}
            if issue == "transcription-failed" and (code in allowed or str(exc) == "empty-transcript"):
                issue = code if code in allowed else "empty-transcript"
            if issue == "recording-incomplete" and code in _CAPTURE_FAILURES:
                issue = code
            if issue == "text-ready-to-paste" and code in _PASTE_FAILURES:
                issue = code
            try:
                state = "pasting" if issue in ("paste-dispatched", "paste-unconfirmed") else "ready" if take.text() else "failed"
                take.update(state=state, issue=issue)
            finally:
                with self.lock:
                    if not self.active and self.visible_take == take.id:
                        self._show("failed", text={**_PASTE_FAILURES, **_CAPTURE_FAILURES,
                                   "recording-incomplete": "Capture interrupted · audio saved",
                                   "capture-checkpoint-failed": "Recording storage failed · inspect audio",
                                   "paste-dispatched": "Pasted · archive update failed",
                                   "worker-interrupted": "Transcription interrupted · audio saved",
                                   "transcription-failed": "Transcription failed · audio saved",
                                   "transcript-storage-failed": "Transcript save failed · inspect take",
                                   "credential-unavailable": "Provider credential unavailable · audio saved",
                                   "dispatch-indeterminate": "Provider reply missing · audio saved",
                                   "settings": "Check dictation settings · audio saved", "text-ready-to-paste": "Transcript saved · paste again",
                                   "empty": "No words returned · audio saved",
                                   "silence": "Silent take · audio saved", "partial": "Incomplete · audio saved",
                                   "cost-ceiling-exceeded": "Spend limit · audio saved"}.get(issue, "Check saved take"))
        finally:
            self._finish(take.id, clock, issue)

    def _finish(self, identifier, clock, issue):
        with self.lock:
            self.jobs.discard(identifier)
            self.clocks.pop(identifier, None)
            if not self.jobs and not self.active and (release := getattr(self.engine, "release", None)):
                release()
        if self.timing:
            pairs = (("start", "audio"), ("release", "sealed"), ("release", "admitted"),
                     ("admitted", "text"), ("text", "paste"), ("release", "paste"))
            milliseconds = {f"{a}_to_{b}_ms": round((clock[b] - clock[a]) / 1e6, 1)
                            for a, b in pairs if a in clock and b in clock}
            self.timing(identifier, issue, milliseconds)

    def status(self):
        with self.lock:
            return {"state": "recording" if self.active else "processing" if self.jobs else "idle",
                    "recording": self.active[0].id if self.active else None, "pending": sorted(self.jobs),
                    "last_paste": self.last_paste}

    def close(self):
        with self.lock:
            active, self.active = self.active, None
        if active:
            take, capture, _, stopped, checkpoint = active
            stopped.set()
            self.clocks.pop(take.id, None)
            try:
                capture.finish()
                checkpoint.result()
            except (OSError, RuntimeError):
                pass
            take.update(state="interrupted", issue="service-stopped")
        self.checkpoints.shutdown(wait=True)
        self.finalizing.shutdown(wait=True)
        self.processing.shutdown(wait=True)
        self.engine.close()
        self.indicator.close()
