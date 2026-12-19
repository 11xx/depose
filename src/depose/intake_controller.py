"""Coordinate microphone custody, serial inference and delivery to the originating window."""
from __future__ import annotations

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

from .cloud_attempts import summary as attempt_summary
from .intake_client import IntakeError
from .intake_credentials import credential_backend, unlock_command
from .intake_issues import (CAPTURE_FAILURES, CREDENTIAL_ISSUES, DETAIL, PASTE_FAILURES, TRANSCRIPTION_FAILURES,
                            failure_message, history_label)
from .native_timing import admission, stages

# A coalesced capture peak at or above this level counts as voice for the latched silence stop.
_VOICE_LEVEL = 0.05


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
            return "GPG key locked, audio saved"
        if kind == "secret-service":
            return "Keyring locked, audio saved"
        return "Key store locked, audio saved"
    if issue == "credential-rejected":
        return "Provider rejected key, audio saved"
    if info.get("reason") in ("absent", "store-empty"):
        return "Provider key missing, audio saved"
    return "Provider credential unavailable, audio saved"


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
        self.trigger = None
        self.tick_hz = os.sysconf("SC_CLK_TCK")
        self.silence_poll = 1.0
        self.pressed = None
        self.latched = False
        self.ignore_release = False
        self.last_voice = 0.0
        self.halted = {}
        self.audio_takes = set()
        self.uploading = set()
        self.recent = None
        self.audio_transcript = None
        self.transcript_allowed = None
        self.export_audio = None
        self.paste_file = None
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
                if level >= _VOICE_LEVEL:
                    self.last_voice = time.monotonic()
                self._show("recording", level=level)

    def _revision(self, identifier, text):
        with self.lock:
            if (self.active and self.active[0].id == identifier and identifier not in self.audio_takes
                    and getattr(self.indicator, "theme", {}).get("live_transcript")):
                live = self.live.get(identifier)
                if live and live.error:
                    text = f"{history_label(live.error)}, still recording locally"
                self._show("recording", text=text)

    def key(self, action, tick):
        """Interpret one physical edge.

        `start` is a key press and `stop` its release; `start-audio` is a press that delivers the take as
        audio; `audio` switches the take held at that moment to audio; `flip` switches the held take
        between stopping on release and staying latched; `cancel` discards delivery.
        """
        with self.lock:
            if action == "audio":
                return self._audio_edge(tick)
            previous, edge = self.last_key
            if tick < previous or (tick == previous and edge == "stop" and action != "stop"):
                return self.status()
            self.last_key = (tick, action)
            if action == "cancel":
                return self.cancel()
            if action == "flip":
                return self._flip(tick)
            if action == "stop":
                return self._release(tick)
            return self._press(tick, fast=action == "start-fast", audio=action == "start-audio")

    def _policy(self):
        from .settings import DictationTrigger

        if self.trigger is None:
            return DictationTrigger("hold")
        try:
            return self.trigger()
        except Exception as exc:
            self._show("failed", text="Check dictation settings")
            raise IntakeError("Check dictation settings before recording") from exc

    def _press(self, tick, *, fast, audio=False):
        if self.active:
            if self.latched:
                self.ignore_release = True
                if audio:
                    self._mark_audio()
                return self.stop()
            if audio:
                return self._mark_audio()
            return self.start(fast=fast)
        policy = self._policy()
        self.ignore_release = False
        result = self.start(fast=fast, audio_note=audio)
        if self.active:
            self.pressed = (tick, policy)
            self.last_voice = time.monotonic()
            if audio:
                self._mark_audio()
            if policy.mode == "toggle":
                self._latch()
        return result

    def _mark_audio(self):
        """Deliver the active take as audio: no file upload, and a live session ends at once."""
        take, capture = self.active[0], self.active[1]
        if take.id not in self.audio_takes:
            self.audio_takes.add(take.id)
            if session := self.live.get(take.id):
                session.cancel()
                if hasattr(capture, "on_pcm"):
                    capture.on_pcm = None
        self._show("recording", text="Audio note")
        return self.status()

    def _audio_edge(self, tick):
        if self.active and (self.pressed is None or tick >= self.pressed[0]):
            return self._mark_audio()
        # A switch pressed during the previous take can arrive after its release.
        if self.recent is not None:
            identifier, pressed, released = self.recent
            if pressed <= tick < released and identifier in self.jobs and identifier not in self.uploading:
                self.audio_takes.add(identifier)
                return {"id": identifier, "state": "audio"}
        return self.status()

    def _release(self, tick):
        if self.ignore_release:
            self.ignore_release = False
            return self.status()
        if not self.active or self.pressed is None:
            return self.stop()
        if self.latched:
            return self.status()
        pressed, policy = self.pressed
        if policy.mode == "auto" and (tick - pressed) * 1000 < policy.tap_ms * self.tick_hz:
            self._latch()
            return self.status()
        return self.stop()

    def _flip(self, tick):
        """For this take only, swap the trigger: a held take latches, a latched take stops on release."""
        if not self.active or self.pressed is None or tick < self.pressed[0]:
            return self.status()
        if self.latched:
            self.latched = False
            self.ignore_release = False
            self._show("recording", text="Release to stop")
            return self.status()
        self._latch()
        return self.status()

    def _latch(self):
        take = self.active[0]
        self.latched = True
        self._show("recording", text="Locked, press to stop")
        seconds = self.pressed[1].latched_silence_stop_seconds
        if seconds:
            threading.Thread(target=self._watch_silence, args=(take.id, seconds), daemon=True,
                             name="dictation-silence").start()

    def _watch_silence(self, identifier, seconds):
        while True:
            time.sleep(self.silence_poll)
            with self.lock:
                if not (self.active and self.active[0].id == identifier and self.latched):
                    return
                if time.monotonic() - self.last_voice >= seconds:
                    self._halt("latched-silence")
                    return

    def _halt(self, reason):
        """Stop the active take, keep its audio, and skip transcription and paste."""
        take = self.active[0]
        if session := self.live.get(take.id):
            session.cancel()
        self.halted[take.id] = reason
        return self.stop()

    def _lost_capture(self, identifier):
        with self.lock:
            if self.active and self.active[0].id == identifier:
                self.stop()

    def start(self, *, fast=False, audio_note=False):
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
                self._show("failed", text=CAPTURE_FAILURES["capture-source-unavailable"])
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
                issue = code if code in CAPTURE_FAILURES else "microphone-start-failed"
                take.update(state="failed", issue=issue)
                self._show("failed", text=CAPTURE_FAILURES.get(issue, "Microphone unavailable"))
                raise IntakeError("Microphone unavailable; inspect the saved take") from exc
            self.clocks[take.id] = {"start": received, "audio": time.monotonic_ns()}
            self._show("recording")
            if self.routes:
                try:
                    route, keep = self.routes.fast() if fast else self.routes.current()
                    if live_model(route) and audio is None:
                        raise IntakeError("Live dictation needs streaming capture")
                    take = take.stage_capture(retention=keep, routing=route)
                except (IntakeError, OSError):
                    take = replace(take, retention=True, issue="settings")
                    try:
                        take = take.stage_capture()
                    except OSError:
                        pass
            stopped = threading.Event()
            if audio_note:
                # An audio note never opens a paid live connection.
                self.audio_takes.add(take.id)
            if live_model(take.routing) and not audio_note:
                session = LiveSession(take, audio, self.routes, lambda text: self._revision(take.id, text),
                                      http_pool=self.live_http)
                self.live[take.id] = session
                self.uploading.add(take.id)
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
            self.recent = (take.id, self.pressed[0] if self.pressed else -1, self.last_key[0])
            self.pressed = None
            self.latched = False
            halted = self.halted.pop(take.id, None)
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
            self.processing.submit(self._work, take, target, sealing, checkpoint, prepare=prepare, live=live,
                                   halted=halted)
            return {"id": take.id, "state": "finishing"}

    def cancel(self):
        with self.lock:
            if not self.active:
                return {"state": "idle"}
            return self._halt("cancelled")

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

    def paste_audio(self, identifier=None, *, target=None):
        """Paste a saved take's recording as a file without transcribing it again."""
        with self.lock:
            if self.active or self.jobs:
                raise IntakeError("Wait for the current dictation to finish")
            target = target if target is not None else self.focus()
            take = None
            if identifier is not None:
                take = self.history.read(identifier)
            else:
                for candidate in self.history.ids():
                    try:
                        if self.history.read(candidate).audio.is_file():
                            take = self.history.read(candidate)
                            break
                    except (OSError, ValueError, KeyError, TypeError):
                        continue
            if take is None or not take.audio.is_file():
                self._show("failed", text="No saved audio")
                raise IntakeError("This take has no saved audio")
            self._begin_delivery(take.id)
            self.processing.submit(self._paste_audio_saved, take, target)
            return {"id": take.id, "state": "queued"}

    def _paste_audio_saved(self, take, target):
        clock = self.clocks[take.id]
        issue = "audio-export-failed"
        try:
            path = self.export_audio(take) if self.export_audio else self._export(take)
            issue = "audio-ready-to-paste"
            if self.paste_file is None:
                raise IntakeError("Audio paste is unavailable")
            self.paste_file(path, target)
            clock["paste"] = time.monotonic_ns()
            issue = "paste-dispatched"
            with self.lock:
                if not self.active and self.visible_take == take.id and not self.jobs - {take.id}:
                    self._show("delivered", text="Audio attached")
        except Exception as exc:
            code = getattr(exc, "code", None)
            if issue == "audio-ready-to-paste" and code in PASTE_FAILURES:
                issue = code
            with self.lock:
                if not self.active and self.visible_take == take.id:
                    self._show("failed", text=failure_message(issue))
        finally:
            self._finish(take.id, clock, issue)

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
                issue = code if code in PASTE_FAILURES else "paste-unconfirmed"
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
                    message = PASTE_FAILURES.get(issue, {
                        "transcript-storage-failed": "Transcript storage unavailable",
                        "paste-archive-failed": "Pasted, archive update failed",
                    }.get(issue, "Transcript unavailable"))
                    if retired is not None:
                        message = message.partition(DETAIL)[0]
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
              live=None, review=False, halted=None):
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
            if halted:
                if prepared:
                    custody()
                issue = halted
                raise IntakeError(halted)
            with self.lock:
                audio_output = sealing is not None and take.id in self.audio_takes
                if not audio_output:
                    self.uploading.add(take.id)
            if audio_output:
                if prepared:
                    custody()
                issue = "audio-export-failed"
                take = take.update(state="pasting", issue="", output="audio", paste_on_text=False)
                path = self.export_audio(take) if self.export_audio else self._export(take)
                issue = "audio-ready-to-paste"
                if self.paste_file is None:
                    raise IntakeError("Audio paste is unavailable")
                self.paste_file(path, target)
                clock["paste"] = time.monotonic_ns()
                issue = "paste-dispatched"
                self._after_audio(take, target)
                return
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
                    issue = "empty-transcript"
                    raise IntakeError(issue)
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
                            self._show("delivered", text="Transcript ready, review before pasting")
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
            if issue == "transcription-failed" and code in TRANSCRIPTION_FAILURES:
                issue = code
            if issue == "recording-incomplete" and code in CAPTURE_FAILURES:
                issue = code
            if issue in ("text-ready-to-paste", "audio-ready-to-paste") and code in PASTE_FAILURES:
                issue = code
            try:
                state = "pasting" if issue in ("paste-dispatched", "paste-unconfirmed") else "ready" if take.text() else "failed"
                take.update(state=state, issue=issue)
            finally:
                with self.lock:
                    if issue in CREDENTIAL_ISSUES and target is not None and not live:
                        self.failed_targets[take.id] = target
                        while len(self.failed_targets) > 16:
                            oldest = next(iter(self.failed_targets))
                            del self.failed_targets[oldest]
                    if not self.active and self.visible_take == take.id:
                        message = (_credential_pill_text(issue, detail) if issue in CREDENTIAL_ISSUES
                                   else failure_message(issue))
                        self._show("failed", text=message)
                if issue in CREDENTIAL_ISSUES:
                    if review:
                        detail = {**(detail or {}), "review": True}
                    self._notify_credential(take.id, issue, detail)
                elif from_unlock and issue == "paste-focus-changed":
                    self._notify_unlocked_saved()
        finally:
            self._finish(take.id, clock, issue)

    def _after_audio(self, take, target):
        """Record delivery of an audio take and paste its local transcript when configured."""
        with self.lock:
            self.failed_targets.pop(take.id, None)
        self._clear_credential_notice()
        caption = "Audio attached"
        if self._setting(self.audio_transcript, "off") == "local":
            caption = self._paste_local_transcript(take, target) or caption
        take.delivered()
        with self.lock:
            if not self.active and self.visible_take == take.id and not self.jobs - {take.id}:
                self._show("delivered", text=caption)

    def _export(self, take):
        from .intake_voice_notes import export

        return export(take.audio, take.id, root=self.history.voice_notes)

    @staticmethod
    def _setting(reader, default):
        if reader is None:
            return default
        try:
            return reader()
        except Exception:
            return default

    def _paste_local_transcript(self, take, target):
        """Transcribe on this machine only and paste the text after the audio; never a network route."""
        try:
            if self.transcript_allowed is not None and not self.transcript_allowed(target):
                return None
        except Exception:
            return None
        if not self.routes:
            return "Audio attached, no local model"
        try:
            route, _ = self.routes.fast()
        except (IntakeError, OSError):
            return "Audio attached, no local model"
        if route.network_eligible:
            return "Audio attached, no local model"
        try:
            text = self.engine.transcribe(take.audio, lambda: None, routing=route)
            if not text or not text.strip():
                return "Audio attached, no words heard"
            take.save_text(text)
            self.paste(text, target)
        except Exception:
            return "Audio attached, transcript unavailable"
        if self.sources:
            try:
                self.sources.delivered(take.id, target, text, time.monotonic_ns(), retained=take.keep)
            except Exception:
                pass
        return "Audio and transcript pasted"

    def _finish(self, identifier, clock, issue):
        with self.lock:
            self.audio_takes.discard(identifier)
            self.uploading.discard(identifier)
            if self.sources and issue != "paste-dispatched":
                self.sources.invalidate()
            self.live.pop(identifier, None)
            self.jobs.discard(identifier)
            self.clocks.pop(identifier, None)
            if not self.jobs and not self.active and (release := getattr(self.engine, "release", None)):
                release()
        if self.timing:
            pairs = (("start", "audio"), ("audio", "release"), ("release", "worker"), ("release", "encoded"),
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

    def delete(self, identifier):
        """Forget one saved take that is neither recording nor waiting for transcription."""
        with self.lock:
            if (self.active and self.active[0].id == identifier) or identifier in self.jobs:
                raise IntakeError("Wait for this dictation to finish before deleting it")
            try:
                take = self.history.delete(identifier)
            except FileNotFoundError:
                raise IntakeError("No saved take has this ID") from None
            except ValueError as exc:
                raise IntakeError(str(exc)) from None
            if self.retired_transcript is not None and self.retired_transcript.id == take.id:
                self.retired_transcript = None
            return {"id": take.id, "state": "deleted"}

    def retention_status(self):
        """The active retention policy and the space the takes and voice notes use."""
        from .settings import Retention

        try:
            status = Retention.of(self.keep()).show()
        except Exception:
            status = {"issue": "settings"}
        try:
            status.update(self.history.usage())
        except OSError:
            status["usage_issue"] = "storage-unavailable"
        return status

    def status(self):
        retention = self.retention_status()
        with self.lock:
            status = {"state": "recording" if self.active else "processing" if self.jobs else "idle",
                      "recording": self.active[0].id if self.active else None, "pending": sorted(self.jobs),
                      "last_paste": self.last_paste, "latched": self.latched,
                      "audio": bool(self.active and self.active[0].id in self.audio_takes)}
            if self.trigger is not None:
                try:
                    status["trigger"] = self.trigger().mode
                except Exception:
                    status["trigger"] = None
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
            status["retention"] = retention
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
