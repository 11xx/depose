"""Coordinate microphone custody, serial inference and delivery to the originating window."""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

from .cloud_attempts import summary as attempt_summary
from .intake_client import IntakeError
from .intake_credentials import credential_backend, unlock_command
from .native_timing import admission, stages


_PASTE_FAILURES = {
    "paste-settings-invalid": "Check paste settings · text saved",
    "paste-emacs-unavailable": "Emacs server unavailable · text saved",
    "paste-emacs-no-focus": "Focus an Emacs editing window · text saved",
    "paste-emacs-read-only": "Emacs buffer is read-only · text saved",
    "paste-emacs-unibyte": "Emacs buffer needs Unicode · text saved",
    "paste-command-unavailable": "Insertion command unavailable · text saved",
    "paste-focus-changed": "Focus changed · transcript saved",
    "paste-clipboard-unavailable": "Clipboard unavailable · text saved",
    "paste-dispatch-refused": "Paste refused · transcript saved",
    "paste-unconfirmed": "Paste unconfirmed · text saved",
}


_CAPTURE_FAILURES = {
    "capture-no-samples": "No microphone samples",
    "capture-start-timeout": "Microphone did not start",
    "capture-source-unavailable": "Configured microphone unavailable",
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


_LIVE_FAILURES = {
    "live-session-limit": "Live session limit",
    "live-connect-timeout": "Live connection timed out",
    "live-connect-failed": "Live connection failed",
    "live-start-timeout": "Scribe startup timed out",
    "live-final-timeout": "Scribe final text timed out",
    "live-gateway-timeout": "OpenRouter timeout (504)",
    "live-upgrade-refused": "Live connection refused",
    "live-request-rejected": "Live request rejected (400)",
    "live-balance": "Check OpenRouter balance (402)",
    "live-access-denied": "Check Realtime access (403)",
    "live-rate-limited": "Live rate limit (429)",
    "live-unavailable": "Live provider unavailable",
    "live-protocol": "Unexpected Scribe response",
    "live-provider-error": "Scribe reported an error",
    "live-disconnected": "Live connection lost",
}


_CREDENTIAL_ISSUES = frozenset({
    "credential-unavailable",
    "credential-store-locked",
    "credential-rejected",
})


def _credential_pill_text(issue, detail):
    info = detail if isinstance(detail, dict) else {}
    if issue == "credential-store-locked":
        kind = info.get("store_kind")
        if info.get("live"):
            command = unlock_command(credential_backend(info))
            label = {"pass": "GPG locked", "secret-service": "Keyring locked"}.get(kind, "Store locked")
            if info.get("reason") == "store-timeout":
                return f"Store timed out. Saved. {command}"
            return f"{label}. Audio saved. {command}"
        if kind == "pass":
            return "GPG key locked · audio saved"
        if kind == "secret-service":
            return "Keyring locked · audio saved"
        return "Key store locked · audio saved"
    if issue == "credential-rejected":
        return "Provider rejected key · audio saved"
    if info.get("reason") in ("absent", "store-empty"):
        return "Provider key missing · audio saved"
    return "Provider credential unavailable · audio saved"


@dataclass(frozen=True)
class _RetiredTranscript:
    id: str
    text: str


class Controller:
    def __init__(self, history, capture, salvage, engine, indicator, focus, paste, keep, timing=None, notifier=None,
                 routes=None, source=None, source_available=None, live_http=None):
        from .adapters.openrouter_live import PublicClientPool

        self.history = history
        self.capture = capture
        self.salvage = salvage
        self.engine = engine
        self.indicator = indicator
        self.focus = focus
        self.paste = paste
        self.keep = keep
        self.routes = routes
        self.source = source
        self.source_available = source_available
        self.live_http = live_http if live_http is not None else PublicClientPool()
        self.model_pending = None
        self.model_issue = None
        self.active = None
        self.live = {}
        self.visible_take = None
        self.timing = timing
        self.notifier = notifier
        self.clocks = {}
        self.jobs = set()
        self.failed_targets = {}
        self.retired_transcript = None
        self.last_paste = None
        self.sources = self.helper = self.recovery = None
        self.lock = threading.RLock()
        self.last_key = (-1, "")
        self.processing = ThreadPoolExecutor(1, thread_name_prefix="dictation-delivery")
        self.finalizing = ThreadPoolExecutor(1, thread_name_prefix="dictation-seal")
        self.checkpoints = ThreadPoolExecutor(1, thread_name_prefix="dictation-checkpoint")

    def enable_teaching(self):
        try:
            from .intake_teaching import Sources

            self.sources = Sources(self)
            self.sources.warm()
            from .teaching import Helper
            self.helper = Helper(self.sources)
            self.helper.warm()
        except Exception:
            # A missing helper must leave dictation and reinsertion usable.
            pass

    def open_recovery(self):
        from .teaching import Helper

        with self.lock:
            if self.recovery is None:
                self.recovery = Helper(None, recovery=self)
                self.recovery.warm()
            self.recovery.open()
        return {"state": "queued"}

    def retry_for_review(self, selected, route):
        """Queue only the confirmed recording and file route. Delivery is a separate action."""
        with self.lock:
            if self.active or self.jobs:
                raise IntakeError("Wait for the current dictation to finish.")
            take = self.history.read(selected.id)
            if take != selected or take.state not in ("failed", "interrupted") or take.text():
                raise IntakeError("Recording changed. Refresh and select it again.")
            actual = self.routes.retry(take, route.selector, accept_network=route.network_eligible)
            if actual != route:
                raise IntakeError("Setup changed. Review the new route before retrying.")
            self._begin_delivery(take.id)
            self.processing.submit(self._work, take, None, None, routing=route, review=True)

    def paste_review(self, selected, text, target):
        with self.lock:
            if self.active or self.jobs or target is None or self.focus() != target:
                raise IntakeError("Focus changed or dictation is busy.")
            retired = self.retired_transcript
            if retired is not None and selected == retired and retired.text == text:
                return self._queue_paste(retired.id, target, retired=retired)
            take = self.history.read(selected.id)
            if take != selected or not text or take.text() != text:
                raise IntakeError("Transcript changed. Select it again.")
            return self._queue_paste(take.id, target)

    def teach(self, action):
        if action == "collect" and self.sources:
            self.sources.collect()
            return {"state": "queued"}
        if action == "dictionary" and self.helper:
            try:
                self.helper.open()
                return {"state": "queued"}
            except Exception:
                pass
        with self.lock:
            if not self.active and not self.jobs:
                self._show("failed", text="Dictionary unavailable")
        raise IntakeError("Dictation dictionary unavailable")

    def _show(self, state, **kwargs):
        try:
            self.indicator.update(state, **kwargs)
        except (OSError, RuntimeError, ValueError):
            pass

    def _level(self, identifier, level):
        with self.lock:
            if self.active and self.active[0].id == identifier:
                self._show("recording", level=level)

    def _revision(self, identifier, text):
        with self.lock:
            if (self.active and self.active[0].id == identifier
                    and getattr(self.indicator, "theme", {}).get("live_transcript")):
                self._show("recording", text=text)

    def key(self, action, tick):
        with self.lock:
            previous, edge = self.last_key
            if tick < previous or (tick == previous and edge == "stop" and action != "stop"):
                return self.status()
            self.last_key = (tick, action)
            return self.stop() if action == "stop" else self.start(fast=action == "start-fast")

    def _lost_capture(self, identifier):
        with self.lock:
            if self.active and self.active[0].id == identifier:
                self.stop()

    def start(self, *, fast=False):
        with self.lock:
            if self.active:
                if fast and (self.active[0].routing is None or self.active[0].routing.setup != "fast"):
                    raise IntakeError("Finish the current recording before starting a fast take")
                return self.active[0].describe()
            if fast and not self.routes:
                raise IntakeError("Fast dictation requires local routing support")
            received = time.monotonic_ns()
            self.visible_take = None
            self._show("starting")
            target = self.focus()
            try:
                keep = True if self.routes else self.keep()
                device = self.source() if self.source is not None else None
            except Exception as exc:
                self._show("failed", text="Check dictation settings")
                raise IntakeError("Check dictation settings before recording") from exc
            try:
                take = self.history.new(keep)
            except OSError as exc:
                self._show("failed", text="Recording storage unavailable")
                raise IntakeError("Recording storage is unavailable") from exc
            self.visible_take = take.id
            if device is not None and self.source_available is not None and not self.source_available(device):
                take.update(state="failed", issue="capture-source-unavailable")
                self._show("failed", text=_CAPTURE_FAILURES["capture-source-unavailable"])
                raise IntakeError("Configured microphone is unavailable; check `depose dictation mic show`")
            capture_kwargs = {"device": device} if device is not None else {}
            capture = self.capture(take.audio, on_level=lambda v: self._level(take.id, v),
                                   on_error=lambda: self._lost_capture(take.id), **capture_kwargs)
            from .live import AudioBuffer, LiveSession, live_model

            audio = None
            if self.routes and not fast and hasattr(capture, "on_pcm"):
                audio = AudioBuffer()
                capture.on_pcm = audio.feed
            try:
                capture.start()
            except Exception as exc:
                code = getattr(exc, "code", None)
                issue = code if code in _CAPTURE_FAILURES else "microphone-start-failed"
                take.update(state="failed", issue=issue)
                self._show("failed", text=_CAPTURE_FAILURES.get(issue, "Microphone unavailable"))
                raise IntakeError("Microphone unavailable; inspect the saved take") from exc
            self.clocks[take.id] = {"start": received, "audio": time.monotonic_ns()}
            self._show("recording")
            if self.routes:
                try:
                    route, keep = self.routes.fast() if fast else self.routes.current()
                    if live_model(route) and audio is None:
                        raise IntakeError("Live dictation needs streaming capture")
                    take = take.stage_capture(keep=keep, routing=route)
                except (IntakeError, OSError):
                    take = replace(take, keep=True, issue="settings")
                    try:
                        take = take.stage_capture()
                    except OSError:
                        pass
            stopped = threading.Event()
            if live_model(take.routing):
                session = LiveSession(take, audio, self.routes, lambda text: self._revision(take.id, text),
                                      http_pool=self.live_http)
                self.live[take.id] = session
                checkpoint = self.checkpoints.submit(session.checkpoint, self.history, stopped)
                session.start()
            else:
                if audio is not None:
                    capture.on_pcm = None
                checkpoint = self.checkpoints.submit(self.history.checkpoint, take, stopped)
            self.active = (take, capture, target, stopped, checkpoint)
            if warm := getattr(self.engine, "warm", None):
                try:
                    warm()
                except OSError:
                    pass
            if take.routing is not None and self.routes and self.routes.auto_preload(take.routing):
                if self.engine.model_status().get("setup") != take.routing.setup:
                    self._queue_model("preload", take.routing)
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

            live = self.live.get(take.id)

            def seal():
                try:
                    path = capture.finish()
                    if live:
                        live.audio.seal()
                    clock["sealed"] = time.monotonic_ns()
                    return path, getattr(capture, "sealed_peak", None)
                except Exception:
                    if live:
                        live.cancel()
                    raise
                finally:
                    for name in ("encoded", "synced"):
                        moment = getattr(capture, name + "_ns", None)
                        if type(moment) is int and moment >= clock["release"]:
                            clock[name] = moment

            sealing = self.finalizing.submit(seal)
            prepare = None
            if not live and take.routing and getattr(self.engine, "guards_upload", False):
                prepare = getattr(capture, "wait_encoded", None)
            self.processing.submit(self._work, take, target, sealing, checkpoint, prepare=prepare, live=live)
            return {"id": take.id, "state": "finishing"}

    def cancel(self):
        with self.lock:
            if not self.active:
                return {"state": "idle"}
            session = self.live.get(self.active[0].id)
            if session is None:
                raise IntakeError("Cancel applies to an active live recording")
            session.cancel()
            return self.stop()

    def submit(self, identifier, *, paste_only, accept_charge, setup=None, accept_network=False):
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
            routing = self.routes.retry(take, setup, accept_network=accept_network) if self.routes and not text else None
            target = self.focus()
            self._begin_delivery(identifier)
            self.processing.submit(self._work, take, target, None, routing=routing)
            return {"id": identifier, "state": "queued"}

    def paste_last(self):
        with self.lock:
            if self.active or self.jobs:
                raise IntakeError("Already processing dictation; wait for delivery to finish")
            target = self.focus()
            retired = self.retired_transcript
            take = self.history.latest_text_take(after=retired.id if retired else "")
            if take is not None:
                return self._queue_paste(take.id, target)
            if retired is None:
                self._show("failed", text="No transcript to reinsert")
                raise IntakeError("No transcript available to reinsert")
            return self._queue_paste(retired.id, target, retired=retired)

    def _begin_delivery(self, identifier):
        self.jobs.add(identifier)
        self.clocks[identifier] = {}
        if not self.active:
            self.visible_take = identifier
            self._show("processing")

    def _queue_paste(self, identifier, target, *, retired=None):
        self._begin_delivery(identifier)
        self.processing.submit(self._paste_saved, identifier, target, retired)
        return {"id": identifier, "state": "queued"}

    def _paste_saved(self, identifier, target, retired):
        clock = self.clocks[identifier]
        issue = "transcript-unavailable"
        dispatched = False
        try:
            if retired is None:
                take = self.history.read(identifier)
                text = take.text()
                if not text or not text.strip():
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
                if retired is None:
                    state = take.state if take.state in ("pasting", "dispatched") else "ready"
                    pasting.update(state="pasting" if issue == "paste-unconfirmed" else state, issue=issue)
                return
            clock["paste"] = time.monotonic_ns()
            dispatched = True
            if retired is None:
                issue = "paste-archive-failed"
                self._record_delivery(take, text)
            issue = "paste-dispatched"
            self._show_delivered(identifier, text)
            if self.sources:
                self.sources.delivered(identifier, target, text, clock["paste"],
                                       retained=retired is None and take.keep)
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

    def retry_after_unlock(self, identifier):
        """Retry an unexposed failed take against its original window after the user unlocked a key store."""
        with self.lock:
            if identifier in self.jobs or (self.active and identifier == self.active[0].id):
                return False
            try:
                take = self.history.read(identifier)
                text = take.text()
            except (OSError, ValueError, KeyError, TypeError):
                return False
            if text or take.exposed or take.state not in ("failed", "interrupted"):
                return False
            try:
                routing = self.routes.retry(take) if self.routes else None
            except IntakeError:
                return False
            original = self.failed_targets.pop(identifier, None)
            target = original if original is not None else self.focus()
            self._begin_delivery(identifier)
            self.processing.submit(self._work, take, target, None, None, True, routing=routing)
            return True

    def _notify_credential(self, identifier, issue, detail):
        if self.notifier is not None:
            try:
                self.notifier.credential_failed(identifier, issue, detail)
            except Exception:
                pass

    def _clear_credential_notice(self):
        if self.notifier is not None:
            try:
                self.notifier.clear_credential()
            except Exception:
                pass

    def _notify_unlocked_saved(self):
        if self.notifier is not None:
            try:
                self.notifier.unlocked_saved_for_paste()
            except Exception:
                pass

    def _work(self, take, target, sealing, checkpoint=None, from_unlock=False, *, routing=None, prepare=None,
              live=None, review=False):
        issue = "recording-incomplete"
        detail = None
        edits = None
        clock = self.clocks[take.id]
        clock["worker"] = time.monotonic_ns()

        def custody():
            nonlocal issue
            if sealing is None:
                return None, None
            previous = issue
            issue = "recording-incomplete"
            recording = sealing.result()
            if checkpoint:
                issue = "capture-checkpoint-failed"
                checkpoint.result()
            issue = previous
            return recording

        try:
            # File uploads and delivery require the full seal. Live audio has
            # its own initial checkpoint before the paid connection.
            prepared = prepare() if prepare else None
            try:
                audio, peak = prepared or custody()
            except Exception:
                if live:
                    live.cancel()
                raise
            finally:
                if live:
                    take = live.wait()
            text = take.text() if sealing is None else None
            if review and text:
                raise IntakeError("Transcript already available")
            if not text:
                if audio is None:
                    issue = "recording-incomplete"
                    audio = self.salvage(take.audio)
                    if audio is None:
                        raise IntakeError("No playable Opus pages")
                if sealing is None:
                    take = take.update(state="processing", issue="", paste_on_text=not review, routing=take.routing or routing)
                if self.routes and sealing is not None and take.routing is None:
                    issue = "settings"
                    raise IntakeError("No route was validated for this recording")
                issue = "transcription-failed"

                def exposed():
                    nonlocal take
                    if not take.exposed:
                        clock.setdefault("requested", time.monotonic_ns())
                        custody()
                        clock["authorized"] = time.monotonic_ns()
                        take = take.update(state="processing", exposed=True, issue="")
                    clock.setdefault("admitted", time.monotonic_ns())

                started = clock["engine"] = time.monotonic_ns()
                try:
                    options = {}
                    if (snapshot := routing or take.routing) is not None:
                        options["routing"] = snapshot
                    if peak is not None:
                        options["sealed_peak"] = peak
                    if live:
                        text = live.result()
                        if peak is not None and peak.peak <= 1:
                            issue = "silence"
                            raise IntakeError("Silent recording")
                    else:
                        text = self.engine.transcribe(audio, exposed, **options)
                finally:
                    if prepared:
                        custody()
                    timing = None if live else getattr(self.engine, "timing", None)
                    admission(timing, clock, started)
                    clock["stages"] = stages(timing)
                    if isinstance(timing, dict):
                        clock["attempts"] = attempt_summary(timing)
                clock["text"] = time.monotonic_ns()
                if not text or not text.strip():
                    raise IntakeError("empty-transcript")
                issue = "transcript-storage-failed"
                take.save_text(text)
                clock["saved"] = time.monotonic_ns()
                if review:
                    take.update(state="ready", issue="")
                    issue = "transcript-ready"
                    if self.sources and take.keep:
                        self.sources.available(take.id)
                    self._clear_credential_notice()
                    with self.lock:
                        if not self.active and self.visible_take == take.id:
                            self._show("delivered", text="Transcript ready · review before pasting")
                    return
                if self.sources and not live:
                    try:
                        edits = getattr(self.engine, "last_edits", None)
                    except Exception:
                        pass
            else:
                take = take.update(state="pasting", issue="")
            issue = "text-ready-to-paste"
            if live and live.cancelled.is_set():
                issue = "cancelled"
                raise IntakeError("Live recording cancelled")
            self.paste(text, target)
            clock["paste"] = time.monotonic_ns()
            issue = "paste-dispatched"
            with self.lock:
                self.failed_targets.pop(take.id, None)
            self._clear_credential_notice()
            self._show_delivered(take.id, text)
            self._record_delivery(take, text)
            if self.sources:
                self.sources.delivered(take.id, target, text, clock["paste"], retained=take.keep, edits=edits)
        except Exception as exc:
            # A committed transcript always takes precedence over another inference attempt.
            if self.sources and issue == "text-ready-to-paste" and take.keep:
                self.sources.available(take.id)
            code = getattr(exc, "code", None)
            detail = getattr(exc, "detail", None)
            allowed = {*_LIVE_FAILURES, "empty", "silence", "partial", "exposure", "cancelled", "settings",
                       "dispatch-indeterminate", "cost-ceiling-exceeded", "cost-unverifiable",
                       "worker-interrupted", "local-resources-unavailable", "authority-missing", "credential-unavailable",
                       "credential-store-locked", "credential-rejected", "storage-failure", "invalid-request"}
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
                    if issue in _CREDENTIAL_ISSUES and target is not None and not live:
                        self.failed_targets[take.id] = target
                        while len(self.failed_targets) > 16:
                            oldest = next(iter(self.failed_targets))
                            del self.failed_targets[oldest]
                    if not self.active and self.visible_take == take.id:
                        if issue in _LIVE_FAILURES:
                            message = _LIVE_FAILURES[issue] + " · audio saved"
                        elif issue in _CREDENTIAL_ISSUES:
                            message = _credential_pill_text(issue, detail)
                        else:
                            message = {**_PASTE_FAILURES, **_CAPTURE_FAILURES,
                                       "recording-incomplete": "Capture interrupted · audio saved",
                                       "capture-checkpoint-failed": "Recording storage failed · inspect audio",
                                       "paste-dispatched": "Pasted · archive update failed",
                                       "worker-interrupted": "Transcription interrupted · audio saved",
                                       "transcription-failed": "Transcription failed · audio saved",
                                       "local-resources-unavailable": "Local memory unavailable · audio saved",
                                       "transcript-storage-failed": "Transcript save failed · inspect take",
                                       "dispatch-indeterminate": "Provider reply missing · audio saved",
                                       "settings": "Check dictation settings · audio saved",
                                       "text-ready-to-paste": "Transcript saved · paste again",
                                       "empty": "No words returned · audio saved",
                                       "cost-unverifiable": "Cannot verify cost · audio saved",
                                       "cancelled": "Cancelled · audio saved",
                                       "silence": "Silent take · audio saved", "partial": "Incomplete · audio saved",
                                       "cost-ceiling-exceeded": "Spend limit · audio saved"}.get(issue, "Check saved take")
                        self._show("failed", text=message)
                if issue in _CREDENTIAL_ISSUES:
                    if review:
                        detail = {**(detail or {}), "review": True}
                    self._notify_credential(take.id, issue, detail)
                elif from_unlock and issue == "paste-focus-changed":
                    self._notify_unlocked_saved()
        finally:
            self._finish(take.id, clock, issue)

    def _finish(self, identifier, clock, issue):
        with self.lock:
            if self.sources and issue != "paste-dispatched":
                self.sources.invalidate()
            self.live.pop(identifier, None)
            self.jobs.discard(identifier)
            self.clocks.pop(identifier, None)
            if not self.jobs and not self.active and (release := getattr(self.engine, "release", None)):
                release()
        if self.timing:
            pairs = (("start", "audio"), ("release", "worker"), ("release", "encoded"),
                     ("encoded", "synced"), ("release", "sealed"), ("release", "engine"),
                     ("engine", "requested"), ("requested", "authorized"), ("authorized", "admitted"),
                     ("text", "saved"), ("saved", "paste"), ("release", "admitted"),
                     ("admitted", "text"), ("release", "text"), ("text", "paste"), ("release", "paste"))
            milliseconds = {f"{a}_to_{b}_ms": round((clock[b] - clock[a]) / 1e6, 1)
                            for a, b in pairs if a in clock and b in clock}
            self.timing(identifier, issue, {**milliseconds, **clock.get("stages", {}), **clock.get("attempts", {})})

    def model_status(self):
        with self.lock:
            status = self.engine.model_status()
            if self.model_pending:
                status["state"] = self.model_pending
            if self.model_issue:
                status["issue"] = self.model_issue
            return status

    def preload_model(self, *, fast=False):
        with self.lock:
            if not self.routes:
                raise IntakeError("Dictation setup controls are unavailable")
            route, _ = self.routes.fast() if fast else self.routes.current()
            if route.network_eligible or route.pinned_route is None:
                raise IntakeError("Select a pinned local dictation setup to preload")
            return self._queue_model("preload", route)

    def unload_model(self):
        with self.lock:
            return self._queue_model("unload")

    def _queue_model(self, action, routing=None):
        pending = "pending_unload" if action == "unload" else "loading"
        if self.model_pending in (pending, "pending_unload"):
            return self.model_status()
        self.model_pending, self.model_issue = pending, None
        self.processing.submit(self._model_work, action, pending, routing)
        return self.model_status()

    def _model_work(self, action, pending, routing):
        issue = None
        try:
            self.engine.control_model(action, routing=routing)
        except (IntakeError, OSError, RuntimeError) as exc:
            code = getattr(exc, "code", None)
            issue = code if code in ("settings", "local-resources-unavailable") else "model-control-failed"
        finally:
            with self.lock:
                if self.model_pending == pending:
                    self.model_pending, self.model_issue = None, issue
                if not self.jobs and not self.active and (release := getattr(self.engine, "release", None)):
                    release()

    def status(self):
        with self.lock:
            status = {"state": "recording" if self.active else "processing" if self.jobs else "idle",
                      "recording": self.active[0].id if self.active else None, "pending": sorted(self.jobs),
                      "last_paste": self.last_paste}
            if self.routes:
                status["route"] = self.routes.show()
                if self.active and (route := self.active[0].routing):
                    status["active_setup"] = route.setup
                status["model"] = self.model_status()
            if self.source is not None:
                try:
                    configured = self.source()
                except Exception:
                    status["source"] = {"configured": None, "issue": "settings"}
                else:
                    status["source"] = configured
            return status

    def close(self):
        with self.lock:
            active, self.active = self.active, None
            for session in self.live.values():
                session.cancel()
        if active:
            take, capture, _, stopped, checkpoint = active
            stopped.set()
            self.clocks.pop(take.id, None)
            try:
                capture.finish()
                checkpoint.result()
            except (OSError, RuntimeError):
                pass
            if live := self.live.get(take.id):
                take = live.wait()
            take.update(state="interrupted", issue="service-stopped")
        self.checkpoints.shutdown(wait=True)
        self.finalizing.shutdown(wait=True)
        self.processing.shutdown(wait=True)
        if self.recovery:
            self.recovery.close()
        if self.helper:
            try:
                self.helper.close()
            except Exception:
                pass
        if self.sources:
            self.sources.close()
        self.engine.close()
        self.live_http.close()
        self.indicator.close()
