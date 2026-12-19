"""Private recording review. Only a confirmed file retry may send audio."""
from __future__ import annotations

import contextlib
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import Future
from datetime import UTC, datetime

from . import _durability, settings
from .domain import ProviderFailure
from .intake_client import IntakeError
from .intake_issues import history_label
from .intake_store import Take
from .private_state import check_private, private_directory
from .teaching_editor import button, label

_PAGE = 8
_DELETE_WINDOW = 3
_TOOLS = {"mic": ("mic", "pick"), "indicator": ("indicator", "customize")}


def _when(identifier):
    stamp = datetime.strptime(identifier[:21], "%Y%m%dT%H%M%S%f").replace(tzinfo=UTC).astimezone()
    date = "Today" if stamp.date() == datetime.now().date() else stamp.strftime("%d %b")
    return f"{date}   {stamp:%H:%M:%S}"


def _status(row):
    if not isinstance(row, Take):
        return "In memory", "success"
    if row.state == "dispatched" and not row.issue:
        return "Delivered", "quiet"
    if row.issue:
        return history_label(row.issue), "error"
    return ("Ready to paste", "success") if row.state == "ready" else (row.state.capitalize(), "accent")


def _route_name(route):
    if not route:
        return "Original setup unknown"
    model = route.pinned_route or ("Cloud · automatic" if route.network_eligible else "Local · automatic")
    return f"{route.setup}   /   {model}"


@contextlib.contextmanager
def _audio(take):
    with private_directory(take.path) as fd:
        with os.fdopen(_durability.open_regular(fd, "audio.opus"), "rb") as audio:
            # An exported voice note is a second link to the same private recording.
            check_private(audio.fileno(), linked=True)
            yield audio


def _duration(take):
    try:
        with _audio(take) as audio:
            result = subprocess.run(["ffprobe", "-v", "error", "-f", "ogg", "-protocol_whitelist", "file",
                                     "-show_entries", "format=duration", "-of", "csv=p=0",
                                     f"/proc/self/fd/{audio.fileno()}"], pass_fds=(audio.fileno(),),
                                    stdin=subprocess.DEVNULL, capture_output=True, timeout=2, check=True)
        seconds = round(float(result.stdout))
        return f"{seconds // 60}:{seconds % 60:02}"
    except (ValueError, OverflowError, OSError, subprocess.SubprocessError):
        return ""


class RecoveryEditor:
    def __init__(self, controller, epoch):
        self.controller = controller
        self.epoch = epoch
        self.target = controller.focus()
        self.page = 0
        self.attention = False
        self.closed = self.pasting = self.waiting = self.pasting_audio = False
        self.selected = self.player = self.route = None
        self.options = []
        self.loading = self.choice = None
        self.text = self.message = self.duration = ""
        self.panel = "recent"
        self.deleting = None
        self.refresh()

    def refresh(self):
        history = self.controller.history
        with self.controller.lock:
            retired = self.controller.retired_transcript
        self.rows = [retired] if retired and not self.attention else []
        for identifier in history.ids():
            try:
                row = history.read(identifier)
                _when(row.id)
            except (OSError, KeyError, TypeError, ValueError):
                continue
            if row.state in ("recording", "processing", "queued") or row.state == "dispatched" and not row.keep:
                continue
            if not self.attention or row.state != "dispatched" or row.issue:
                self.rows.append(row)
        self.rows.sort(key=lambda item: item.id, reverse=True)
        self.page = min(self.page, max(0, len(self.rows) - 1) // _PAGE)

    def _select(self, row):
        self.selected = row
        self.route = None
        if isinstance(row, Take):
            self.text = row.text() or ""
            self.duration = _duration(row)
        else:
            self.text, self.duration = row.text, ""
        self.panel = "detail"

    def _choices(self):
        routes = self.controller.routes
        original = self.selected.routing
        names = [original.selector] if original else []
        with contextlib.suppress(IntakeError):
            names.append(routes.current()[0].selector)
        names.extend(("dictation", "fast", *settings.read(routes.config).setups))
        options = []
        for setup in dict.fromkeys(names):
            try:
                route = routes.retry(self.selected, setup, accept_network=True)
            except IntakeError:
                continue
            options.append(route)
        return options

    def _recent(self):
        self.body.append([button("all", "Recent", "normal" if self.attention else "active"),
                          button("attention", "Needs attention", "active" if self.attention else "normal"),
                          button("models", "Models", width=96), button("tools", "Tools", width=76)])
        self.body.append([dict(label("recorded", "RECORDED", "quiet", 20), width=160),
                          label("state", "STATUS", "quiet", 20)])
        start = self.page * _PAGE
        for i, row in enumerate(self.rows[start:start + _PAGE]):
            status, style = _status(row)
            self.body.append([dict(label("time", _when(row.id)), width=160),
                              label("status", status, style),
                              button(f"row:{i}", "Review" if style == "error" else "Open", width=104, height=40)])
        if not self.rows:
            self.body.append([label("empty", "All caught up" if self.attention else "No recordings yet", "title", 60)])
        pages = max(1, (len(self.rows) + _PAGE - 1) // _PAGE)
        self.footer = [button("refresh", "Refresh", "quiet"), button("prev", "Newer", disabled=self.page == 0),
                       dict(label("page", f"  {self.page + 1} / {pages}", "quiet"), width=68),
                       button("next", "Older", disabled=self.page + 1 >= pages), button("cancel", "Close")]
        return "Dictation history"

    def _detail(self):
        row = self.selected
        status, style = _status(row)
        self.body.append([label("time", _when(row.id) + "     " + self.duration, "title", 34)])
        self.body.append([label("status", status, style)])
        if isinstance(row, Take):
            self.body.append([label("setup", "Recorded with   " + _route_name(row.routing), "quiet")])
        if self.waiting:
            self.body.append([label("progress", "Transcribing… You can close this window.", "accent", 60)])
            return "Saved recording"
        if self.text:
            self.body.append([dict(kind="source", id="preview", text=self.text, height=264)])
            if isinstance(row, Take) and row.state in ("pasting", "dispatched"):
                hint = "Check the destination first. This text may already be there."
            else:
                hint = "Pasting uses the saved text. No new transcription."
            self.body.append([label("help", hint, "quiet")])
            target = getattr(self.target, "current_app", "") or getattr(self.target, "app", "")
            self.body.append([label("target", f"Paste into {target or 'the previous window'}" if self.target
                                    else "Open history from a text field to paste.", "accent")])
            self.footer.append(button("paste", "Paste text", "primary", disabled=self.target is None))
        else:
            self.body.extend([[label("no-text", "No saved transcript", "title", 40)],
                              [label("hint", "Choose a file model for this recording only.", "quiet")]])
            if self.route:
                self.body.append([label("chosen", _route_name(self.route), "accent")])
            self.body.append([button("models", "Choose retry model…")])
            if not self.route:
                self.body.append([label("missing", "Choose a compatible file model to retry.", "quiet")])
            elif self.route.network_eligible:
                self.body.append([label("cloud", "This uploads the recording and may incur another charge." if row.exposed
                                        else "This uploads the recording and may incur a charge.", "error")])
                self.footer.append(button("retry", "Upload & transcribe", "primary", 196))
            else:
                self.body.append([label("offline", "Runs locally without uploading audio.", "success")])
                self.footer.append(button("retry", "Transcribe locally", "primary", 196))
            if self.route:
                self.body.append([label("review", "Review the result here before pasting.", "quiet")])
        if isinstance(row, Take):
            if row.audio.exists():
                self.footer.insert(1, button("listen", "Stop audio" if self.player else "Play audio"))
                self.footer.append(button("paste-audio", "Paste as audio", "normal" if self.text else "primary",
                                          disabled=self.target is None))
            self.footer.insert(1, button("delete", "Press again to delete" if self._delete_armed()
                                         else "Delete recording", "quiet"))
        return "Saved recording"

    def _delete_armed(self):
        armed = self.deleting
        return (armed is not None and self.selected is not None and armed[0] == self.selected.id
                and time.monotonic() < armed[1])

    def _delete(self):
        """Delete on a second press within the window; the first press only arms it."""
        if not self._delete_armed():
            self.deleting = (self.selected.id, time.monotonic() + _DELETE_WINDOW)
            return
        self.deleting = None
        self.controller.delete(self.selected.id)
        self.panel = "recent"
        self.selected, self.text = None, ""
        self.refresh()

    def _open_models(self):
        self.return_to = self.panel
        self.choice = None
        self.models = []
        self.named = []
        routes = self.controller.routes
        take = self.selected if self.panel == "detail" else None
        if take:
            self.named = [(r, _route_name(r)) for r in self.options]
        else:
            for name in dict.fromkeys(("dictation", "fast", *settings.read(routes.config).setups)):
                try:
                    route, _ = routes._resolve(name)
                except IntakeError:
                    continue
                self.named.append((route, _route_name(route)))
        self.current = self.route if take else None
        if not take:
            with contextlib.suppress(IntakeError):
                self.current = routes.current()[0]
        self.group = "local" if self.current and not self.current.network_eligible else "cloud"
        if not take and self.current and self.current.setup != "dictation" and not self.current.model_override:
            self.group = "named"
        self.panel = "models"
        pending = self.loading = Future()

        def observe():
            try:
                pending.set_result(routes.model_choices(take))
            except Exception as exc:
                pending.set_exception(exc)

        threading.Thread(target=observe, name="dictation-models", daemon=True).start()

    def _models_view(self):
        retry = self.return_to == "detail"
        groups = [("cloud", "Cloud"), ("local", "On device"), ("named", "Setups" if retry else "Setups & live")]
        self.body.append([button(key, title, "active" if key == self.group else "normal")
                          for key, title in groups])
        self.body.append([label("current", "Current    " + (_route_name(self.current) if self.current else "None"), "quiet")])
        if self.choice:
            self.body.append([label("picked", "Selected    " + _route_name(self.choice), "accent")])
            impact = "Cloud · audio leaves this device and charges may apply." if self.choice.network_eligible else (
                "Local · audio stays on this device.")
            self.body.append([label("impact", impact, "quiet")])
            self.footer.append(button("apply", "Use for this retry" if retry else "Use for new recordings", "primary"))
        self.showing = self.named if self.group == "named" else [
            item for item in self.models if item[0].route_kind == self.group]
        if self.group != "named" and self.loading:
            self.body.append([label("load", "Checking available models…", "accent", 44)])
        elif not self.showing:
            self.body.append([label("none", "No compatible models available in this group.", "quiet", 44)])
            if self.group == "local" and not (retry and self.selected.routing and self.selected.routing.network_eligible):
                self.body.append([label("install", "Check local installations with depose model local.", "quiet")])
        for i, (route, name) in enumerate(self.showing):
            selected = self.choice or self.current
            style = "active" if route == selected else "normal"
            self.body.append([button(f"pick:{i}", name, style, height=38)])
        return "Retry model" if retry else "Dictation model"

    def view(self, op="update", ack=0, light=False):
        self.body = []
        self.footer = [button("cancel", "Back")]
        if self.panel == "recent":
            title = self._recent()
        elif self.panel == "models":
            title = self._models_view()
        elif self.panel == "tools":
            title = "Dictation tools"
            route = self.controller.routes.show()
            self.body.extend([[label("route", "Current setup", "title", 36)],
                              [label("name", route.get("setup") or "Unavailable", "accent")],
                              [label("model", route.get("pinned_route") or route.get("route_kind") or "Check settings", "quiet")],
                              [button("models", "Choose dictation model", height=46)],
                              [button("mic", "Choose microphone", height=46)],
                              [button("indicator", "Customize indicator & live captions", height=46)],
                              [button("dictionary", "Open dictation dictionary", height=46)]])
        else:
            title = self._detail()
        if self.message:
            self.body.insert(0, [label("message", self.message, "error")])
        self.buttons = [c["id"] for row in [*self.body, self.footer] for c in row
                        if c["kind"] == "button" and not c.get("disabled")]
        focus = "row:0" if "row:0" in self.buttons else "cancel"
        return dict(op=op, title=title, epoch=self.epoch, ack=ack, light=light, arrow_navigation=True,
                    body=self.body, footer=self.footer, focus=focus)

    def stop_audio(self):
        if self.player:
            self.player.terminate()
            try:
                self.player.wait(timeout=1)
            except subprocess.TimeoutExpired:
                self.player.kill()
                self.player.wait()
            self.player = None

    def _play(self):
        with _audio(self.selected) as audio:
            self.player = subprocess.Popen(["ffplay", "-nostats", "-nodisp", "-autoexit", "-f", "ogg",
                                            "-protocol_whitelist", "pipe", "-i", "pipe:0"],
                                           stdin=audio, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def poll(self):
        if self.loading:
            if not self.loading.done():
                return False
            try:
                self.models = self.loading.result()
            except Exception:
                self.message = "Could not check model availability. Named setups are still available."
            self.loading = None
        elif self.player and self.player.poll() is not None:
            if self.player.returncode:
                self.message = "Audio playback failed."
            self.player = None
        elif self.waiting:
            with self.controller.lock:
                if self.selected.id in self.controller.jobs:
                    return False
            self.waiting = False
            try:
                self._load(self.controller.history.read(self.selected.id))
            except (OSError, TypeError, ValueError, KeyError, ProviderFailure):
                self.panel = "recent"
                self.refresh()
                self.message = "The take changed. Select a recording to review."
        else:
            return False
        self.epoch += 1
        return True

    def _load(self, row):
        self.options = []
        self._select(row)
        if not self.text:
            self.options = self._choices()
        self.route = self.options[0] if self.options else None

    def event(self, event):
        key = event.get("id")
        if (self.closed or event.get("epoch") != self.epoch or event.get("action") != "click"
                or key not in self.buttons):
            return
        self.epoch += 1
        self.message = ""
        if key != "delete":
            self.deleting = None
        playing = self.player is not None
        self.stop_audio()
        try:
            if key == "cancel":
                if self.panel == "models":
                    self.panel = self.return_to
                    self.loading = None
                elif self.panel == "recent":
                    self.closed = True
                else:
                    self.waiting = False
                    self.panel = "recent"
                    self.selected, self.text = None, ""
                    self.refresh()
            elif key in ("all", "attention", "refresh"):
                if key != "refresh":
                    self.attention, self.page = key == "attention", 0
                self.refresh()
            elif key in ("next", "prev"):
                self.page += 1 if key == "next" else -1
            elif key.startswith("row:"):
                self._load(self.rows[self.page * _PAGE + int(key[4:])])
            elif key == "models":
                self._open_models()
            elif key in ("cloud", "local", "named"):
                self.group, self.choice = key, None
            elif key.startswith("pick:"):
                self.choice = self.showing[int(key[5:])][0]
            elif key == "apply":
                if self.return_to == "detail":
                    self.route = self.choice
                else:
                    self.controller.routes.set(self.choice.selector, expected=self.choice)
                    self.return_to = "tools"
                self.panel = self.return_to
                self.loading = None
            elif key == "listen" and not playing:
                self._play()
            elif key == "delete":
                self._delete()
            elif key == "retry":
                self.controller.retry_for_review(self.selected, self.route)
                self.waiting = True
            elif key == "paste":
                self.closed = self.pasting = True
            elif key == "paste-audio":
                self.closed = self.pasting = True
                self.pasting_audio = True
            elif key == "tools":
                self.panel = "tools"
            elif key == "dictionary":
                self.controller.teach("dictionary")
                self.closed = True
            elif key in _TOOLS:
                env = {name: value for name, value in os.environ.items() if not name.endswith("_API_KEY")}
                if self.controller.routes.config:
                    env["DEPOSE_CONFIG"] = str(self.controller.routes.config)
                proc = subprocess.Popen([sys.executable, "-m", "depose", "dictation", *_TOOLS[key]], env=env,
                                        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                self.closed = True
                threading.Thread(target=proc.wait, daemon=True).start()
        except IntakeError as exc:
            self.message = str(exc)
        except (OSError, ValueError, KeyError, TypeError, ProviderFailure):
            self.message = "Could not open this item. Refresh history and try again."

    def after_hide(self):
        if not self.pasting:
            return
        # The compositor restores focus asynchronously after unmapping the window.
        until = time.monotonic() + .8
        while self.controller.focus() != self.target and time.monotonic() < until:
            time.sleep(.02)
        if self.pasting_audio:
            with contextlib.suppress(IntakeError, ValueError, OSError, KeyError, TypeError):
                if self.controller.focus() == self.target:
                    self.controller.paste_audio(self.selected.id, target=self.target)
                    return
            with self.controller.lock:
                if not self.controller.active and not self.controller.jobs:
                    self.controller._show("failed", text="Destination changed · audio saved")
            return
        with contextlib.suppress(IntakeError, ValueError, OSError, KeyError, TypeError):
            self.controller.paste_review(self.selected, self.text, self.target)
            return
        with self.controller.lock:
            if not self.controller.active and not self.controller.jobs:
                self.controller._show("failed", text="Destination changed · text saved")
