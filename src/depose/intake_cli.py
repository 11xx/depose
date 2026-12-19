"""Push-to-talk controls over a per-user Unix socket."""
from __future__ import annotations

import argparse
import json
import os
import selectors
import signal
import socket
import struct
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

from .domain import ProviderFailure
from .intake_client import TEACHING_ACTIONS, IntakeError, edge, exchange, socket_path
from .intake_controller import Controller
from .intake_store import History

MAX_CONTROL = 4096


def _handle(conn, controller):
    conn.settimeout(2)
    _, uid, _ = struct.unpack("3i", conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
    if uid != os.getuid():
        return
    try:
        data, _, flags, _ = conn.recvmsg(MAX_CONTROL)
        if flags & socket.MSG_TRUNC:
            raise ValueError
        command = json.loads(data)
        if not isinstance(command, dict):
            raise ValueError
        action = command["action"]
        if action == "preview" and command.keys() <= {"action", "phase", "text", "theme"}:
            result = _preview(controller, command)
        elif action in ("route-show", "route-reset") and set(command) == {"action"} and controller.routes:
            result = controller.routes.show() if action == "route-show" else controller.routes.reset()
        elif (action == "route-set" and set(command) == {"action", "setup"}
              and isinstance(command["setup"], str) and controller.routes):
            result = controller.routes.set(command["setup"])
        elif action == "model-preload-fast" and set(command) == {"action"}:
            result = controller.preload_model(fast=True)
        elif action in ("model-status", "model-preload", "model-unload") and set(command) == {"action"}:
            handler = {"model-status": controller.model_status, "model-preload": controller.preload_model,
                       "model-unload": controller.unload_model}[action]
            result = handler()
        elif command.keys() - {"action", "id", "accept_charge", "edge_tick", "setup", "accept_network"}:
            raise ValueError
        elif action in ("start", "stop", "cancel", "status") and len(command) == 1:
            result = getattr(controller, action)()
        elif (action in ("start", "start-fast", "start-audio", "audio", "flip", "stop", "cancel")
              and set(command) == {"action", "edge_tick"}):
            tick = command["edge_tick"]
            if type(tick) is not int or tick < 0:
                raise ValueError
            result = controller.key(action, tick)
        elif action == "recover" and set(command) == {"action"}:
            result = controller.open_recovery()
        elif action in TEACHING_ACTIONS and set(command) == {"action"}:
            result = controller.teach(action)
        elif action == "paste" and set(command) == {"action"}:
            result = controller.paste_last()
        elif (action == "retry" and command.keys() <= {"action", "id", "accept_charge", "setup", "accept_network"}
              and type(command.get("accept_charge", False)) is bool
              and type(command.get("accept_network", False)) is bool
              and ("setup" not in command or isinstance(command["setup"], str))):
            result = controller.submit(command["id"], paste_only=False, accept_charge=command.get("accept_charge", False),
                                       setup=command.get("setup"), accept_network=command.get("accept_network", False))
        elif action == "paste" and set(command) == {"action", "id"}:
            result = controller.submit(command["id"], paste_only=True, accept_charge=False)
        elif action == "paste-audio" and set(command) <= {"action", "id"}:
            result = controller.paste_audio(command.get("id"))
        elif action == "delete" and set(command) == {"action", "id"}:
            result = controller.delete(command["id"])
        else:
            raise ValueError
    except IntakeError as exc:
        result = {"error": str(exc)}
    except (ValueError, KeyError, TypeError, RecursionError, UnicodeError):
        result = {"error": "Invalid dictation command, take, or configuration"}
    except (OSError, RuntimeError):
        result = {"error": "Dictation I/O failed; check the take directory and service journal"}
    try:
        conn.sendall(json.dumps(result).encode())
    except OSError:
        pass


def _preview(controller, command):
    from .indicator_theme import PHASES, validate_packet

    phase, text = command["phase"], command.get("text", "")
    if phase not in PHASES or not isinstance(text, str) or len(text) > 220:
        raise ValueError
    text.encode("utf-8")
    theme = validate_packet(command["theme"]) if "theme" in command else None
    with controller.lock:
        if controller.active or controller.jobs:
            raise IntakeError("Wait for the current dictation to finish before previewing")
        if not controller.indicator.preview(phase, text, theme):
            raise IntakeError("Dictation overlay helper is unavailable")
    return {"preview": phase}


class _ThemeEvents:
    def __init__(self, controller, path, portal):
        self.controller = controller
        self.path = path
        self.portal = portal
        self.config = {}
        self.reload()

    def reload(self):
        from .indicator_theme import load_config, resolve_theme, theme_packet

        try:
            self.config = load_config(self.path)
        except (OSError, ValueError) as exc:
            print(f"Dictation indicator settings: {exc}", file=sys.stderr, flush=True)
        packet = theme_packet(resolve_theme(self.config, self.portal.scheme))
        with self.controller.lock:
            self.controller.indicator.set_theme(packet)


def serve(listener, controller, shutdown):
    from .indicator_theme import config_path
    from .indicator_watch import ConfigWatcher, PortalWatcher

    themes = None
    indicator = controller.indicator
    notifier = getattr(controller, "notifier", None)
    notifier_fds = {}
    with ExitStack() as stack:
        events = stack.enter_context(selectors.DefaultSelector())
        events.register(listener, selectors.EVENT_READ)
        events.register(shutdown, selectors.EVENT_READ)
        if notifier is not None:
            stack.callback(notifier.close)
            if (fd := notifier.fileno()) >= 0:
                notifier_fds["bus"] = fd
                events.register(fd, selectors.EVENT_READ, ("notifier", notifier))
            if (fd := notifier.wake_fileno()) >= 0:
                notifier_fds["wake"] = fd
                events.register(fd, selectors.EVENT_READ, ("notifier", notifier))
        if hasattr(indicator, "set_theme"):
            path = config_path().absolute()
            portal = PortalWatcher()
            stack.callback(portal.close)
            if portal.fileno() >= 0:
                events.register(portal.fileno(), selectors.EVENT_READ, portal)
            try:
                config = ConfigWatcher(path)
                stack.callback(config.close)
                events.register(config.fileno(), selectors.EVENT_READ, config)
            except OSError as exc:
                print(f"Dictation indicator file watch: {exc}", file=sys.stderr, flush=True)
            themes = _ThemeEvents(controller, path, portal)
            indicator.warm()
        if audio_client := getattr(controller, "audio_client", None):
            audio_client.warm()
        if hasattr(controller.engine, "warm") and hasattr(controller.engine, "release"):
            try:
                controller.engine.warm()
                controller.engine.release()
            except OSError:
                pass
        while True:
            deadlines = []
            if themes:
                with controller.lock:
                    expiry = indicator.preview_until
                    idle = not controller.active and not controller.jobs
                if expiry is not None:
                    deadlines.append(expiry)
                portal_retry = getattr(themes.portal, "retry_at", None)
                if portal_retry is not None:
                    deadlines.append(portal_retry if idle else max(portal_retry, time.monotonic() + 0.5))
            deadline = min(deadlines) if deadlines else None
            timeout = max(0, deadline - time.monotonic()) if deadline is not None else None
            for key, _ in events.select(timeout):
                if key.fileobj is shutdown:
                    return
                if key.fileobj is listener:
                    conn, _ = listener.accept()
                    with conn:
                        _handle(conn, controller)
                elif isinstance(key.data, tuple) and key.data[0] == "notifier":
                    target = key.data[1]
                    try:
                        target.process()
                    except OSError as exc:
                        print(f"Dictation notification watch: {exc}", file=sys.stderr, flush=True)
                        target.close()
                    for role, current in (("bus", target.fileno()), ("wake", target.wake_fileno())):
                        registered = notifier_fds.get(role)
                        if registered is not None and current != registered:
                            events.unregister(registered)
                            del notifier_fds[role]
                            if current >= 0:
                                notifier_fds[role] = current
                                events.register(current, selectors.EVENT_READ, ("notifier", target))
                else:
                    watch = key.data
                    try:
                        if watch.process():
                            themes.reload()
                    except OSError as exc:
                        print(f"Dictation indicator watch: {exc}", file=sys.stderr, flush=True)
                        watch.close()
                    if watch.fileno() < 0:
                        events.unregister(key.fd)
            if themes:
                now = time.monotonic()
                with controller.lock:
                    expiry = indicator.preview_until
                    if expiry is not None and expiry <= now:
                        indicator.finish_preview()
                    idle = not controller.active and not controller.jobs
                portal_retry = getattr(themes.portal, "retry_at", None)
                if idle and portal_retry is not None and portal_retry <= now:
                    if themes.portal.retry():
                        themes.reload()


SWEEP_INTERVAL = 24 * 60 * 60


def sweep_retention(history, policy, stopped, interval=SWEEP_INTERVAL):
    """Apply the retention day windows at once and then every `interval` seconds until `stopped` is set."""
    from datetime import datetime, timezone

    while True:
        try:
            history.sweep(policy(), datetime.now(timezone.utc))
        except Exception as exc:
            # A failed sweep removes nothing more; the next one retries.
            print(f"Dictation retention sweep: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        if stopped.wait(interval):
            return


@contextmanager
def _retention_sweeps(history, policy):
    import threading

    stopped = threading.Event()
    worker = threading.Thread(target=sweep_retention, args=(history, policy, stopped),
                              name="dictation-retention", daemon=True)
    worker.start()
    try:
        yield
    finally:
        stopped.set()
        worker.join(5)


def _run_service():
    from functools import partial
    from . import settings
    from .intake_audio import AudioClient, Capture, salvage
    from .intake_desktop import Indicator, focused_target, paste_text
    from .intake_notify import CredentialNotifier
    from . import keys
    from .intake_worker import RecordingEngine
    from .intake_route import Routes
    from .intake_source import source_available

    settings.read()
    path, explicit = settings.config_path()
    override = path.absolute() if explicit else None

    def paste(text, target):
        with settings.use_config(override):
            paste_text(text, target)

    def transcript_allowed(target):
        """A local transcript follows pasted audio except in terminals and Emacs."""
        from .intake_rules import _TERMINALS, Emacs, for_target

        names = {app.rsplit(".", 1)[-1].casefold() for app in (target.current_app, target.app)}
        action = for_target(settings.read(override).dictation_paste, target)
        return not isinstance(action, Emacs) and not names & _TERMINALS

    if os.environ.get("LISTEN_PID") != str(os.getpid()) or os.environ.get("LISTEN_FDS") != "1":
        raise IntakeError("Start the depose-intake.socket user unit")
    with socket.socket(fileno=3) as listener, _shutdown_pair() as pair:
        if (listener.family != socket.AF_UNIX or listener.type != socket.SOCK_SEQPACKET
                or listener.getsockname() != str(socket_path())):
            raise IntakeError("Unexpected dictation socket")
        routes = Routes(config=override)
        history = History()
        history.recover()

        def retention():
            return settings.read(override).dictation_retention

        indicator = Indicator()
        audio_client = AudioClient()
        engine = RecordingEngine(keys.dictation_worker_credentials(), config=override)
        notifier = CredentialNotifier()
        def timing(identifier, outcome, milliseconds):
            print(json.dumps({"dictation_take": identifier, "outcome": outcome, **milliseconds}),
                  file=sys.stderr, flush=True)

        def check_source(name):
            result = audio_client.source_available(name)
            return source_available(name) if result is None else result

        controller = Controller(history, partial(Capture, audio_client=audio_client), salvage, engine, indicator,
                                focused_target, paste, retention,
                                timing, routes=routes)
        if hasattr(controller, "enable_teaching"):
            controller.enable_teaching()
        controller.audio_client = audio_client
        controller.source = lambda: settings.read(override).dictation_source
        controller.trigger = lambda: settings.read(override).dictation_trigger
        controller.audio_transcript = lambda: settings.read(override).dictation_audio_transcript
        controller.transcript_allowed = transcript_allowed

        def paste_audio(path, target):
            from .intake_desktop import paste_file

            with settings.use_config(override):
                paste_file(path, target)

        controller.paste_file = paste_audio
        controller.source_available = check_source
        controller.notifier = notifier
        if hasattr(controller, "retry_after_unlock"):
            notifier.on_unlock_retry = controller.retry_after_unlock
        read, write = pair
        previous = {sig: signal.signal(sig, lambda *_: write.send(b"x")) for sig in (signal.SIGTERM, signal.SIGINT)}
        try:
            with _retention_sweeps(history, retention):
                serve(listener, controller, read)
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
            notifier.close()
            controller.close()
            audio_client.close()
    return 0


@contextmanager
def _shutdown_pair():
    read, write = socket.socketpair()
    with read, write:
        yield read, write


def _indicator_commands(subs):
    from .indicator_theme import PHASES

    group = subs.add_parser("indicator", help="Customize and preview the dictation overlay")
    actions = group.add_subparsers(dest="indicator_action")
    actions.add_parser("customize", help="Open the native indicator customizer")
    actions.add_parser("show", help="Show the configured and resolved palette").add_argument(
        "--json", action="store_true")
    preview = actions.add_parser("preview", help="Show a brief overlay sample")
    preview.add_argument("phase", choices=PHASES, nargs="?", default="delivered")
    preview.add_argument("--text", help="Sample caption", default=None)
    build = actions.add_parser("build", help="Build the overlay and customizer")
    build.add_argument("directory", metavar="DIR", type=Path, nargs="?", default=Path.home() / ".local/bin")


def _mic_commands(subs):
    group = subs.add_parser("mic", help="Inspect or select the dictation microphone input")
    actions = group.add_subparsers(dest="mic_action")
    actions.add_parser("pick", help="Open the native microphone picker")
    actions.add_parser("show", help="Show the configured and active microphone source").add_argument(
        "--json", action="store_true")
    listing = actions.add_parser("list", help="List available PipeWire/Pulse input sources")
    listing.add_argument("--json", action="store_true")
    listing.add_argument("--all", action="store_true", help="Include output monitor sources")
    setter = actions.add_parser("set", help="Persist an explicit microphone source in config.toml")
    setter.add_argument("source")
    setter.add_argument("--force", action="store_true", help="Save even if the source is not currently connected")
    actions.add_parser("reset", help="Use the system default input source")
    build = actions.add_parser("build", help="Build the native microphone picker")
    build.add_argument("directory", metavar="DIR", type=Path, nargs="?", default=Path.home() / ".local/bin")


def _pick_mic(path, configured, sources, default_source, scheme):
    from .intake_pill import ensure_mic_picker
    from .intake_source import save_source, validate_source

    payload = json.dumps({
        "configured": configured,
        "default_source": default_source,
        "portal_scheme": scheme,
        "config_path": str(path),
        "sources": sources,
    })
    with subprocess.Popen([ensure_mic_picker(), "--options", payload],
                          stdout=subprocess.PIPE, text=True, encoding="utf-8") as window:
        saved = False
        chosen = None
        try:
            for line in window.stdout:
                action = json.loads(line)
                if not isinstance(action, dict) or action.get("action") != "save" or "source" not in action:
                    raise ValueError("Unknown microphone picker action")
                raw = action["source"]
                chosen = None if raw is None else validate_source(raw)
                saved = True
        except (KeyError, TypeError, ValueError) as exc:
            window.terminate()
            raise IntakeError("Invalid response from the microphone picker") from exc
        if window.wait():
            raise IntakeError("Microphone picker failed")
    if saved:
        save_source(chosen, path)


def _mic_main(args):
    from . import settings
    from .indicator_watch import PortalWatcher
    from .intake_source import list_sources, save_source, validate_source

    action = args.mic_action
    if action == "build":
        from .intake_pill import build_mic_picker

        directory = args.directory.expanduser()
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / "depose-mic-picker"
        build_mic_picker(target)
        print(target)
        return
    if action == "list":
        sources, default_source = list_sources(include_monitors=args.all)
        if args.json:
            print(json.dumps({"default_source": default_source, "sources": sources}, indent=2))
        else:
            for item in sources:
                marker = " (default)" if item["is_default"] else ""
                print(f"{item['name']}\t{item['description']}{marker}")
        return
    path, _ = settings.config_path()
    path = path.absolute()
    if action == "reset":
        save_source(None, path)
        print(json.dumps({"config": str(path), "source": None}))
        return
    if action == "set":
        source = validate_source(args.source)
        if not args.force:
            sources, _ = list_sources(include_monitors=True)
            if not any(item["name"] == source for item in sources):
                raise IntakeError(f"Unknown audio source {source!r}; pass --force to save an offline device")
        save_source(source, path)
        print(json.dumps({"config": str(path), "source": source}))
        return

    configured = settings.read(path).dictation_source
    sources, default_source = list_sources(include_monitors=False)
    available = True if configured is None else any(item["name"] == configured for item in sources)
    if configured is not None and not available:
        all_sources, _ = list_sources(include_monitors=True)
        available = any(item["name"] == configured for item in all_sources)
    if action == "show":
        effective = configured or default_source
        result = {
            "path": str(path),
            "configured": configured,
            "default_source": default_source,
            "effective": effective,
            "available": available,
        }
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            print(path)
            if configured is None:
                print(f"Configured: system default ({default_source or 'none'})")
            else:
                state = "available" if available else "unavailable"
                print(f"Configured: {configured} ({state})")
        return

    portal = PortalWatcher()
    try:
        scheme = portal.scheme
    finally:
        portal.close()
    _pick_mic(path, configured, sources, default_source, scheme)


def _customize(path, config, scheme):
    from .indicator_theme import save_config, validate_config
    from .intake_pill import ensure_customizer

    options = json.dumps({"config": config, "portal_scheme": scheme})
    with subprocess.Popen([ensure_customizer(), "--options", options],
                          stdout=subprocess.PIPE, text=True, encoding="utf-8") as window:
        saved = None
        try:
            for line in window.stdout:
                action = json.loads(line)
                if action["action"] == "save":
                    saved = validate_config(action["config"])
                elif action["action"] == "preview":
                    try:
                        exchange(action)
                    except (OSError, IntakeError) as exc:
                        print(f"Dictation indicator preview: {exc}", file=sys.stderr)
                else:
                    raise ValueError("Unknown indicator customizer action")
        except (KeyError, TypeError, ValueError) as exc:
            window.terminate()
            raise IntakeError("Invalid response from the indicator customizer") from exc
        if window.wait():
            raise IntakeError("Indicator customizer failed")
    if saved is not None:
        save_config(saved, path)


def _indicator_main(args):
    from .indicator_theme import config_path, load_config, resolve_theme
    from .indicator_watch import PortalWatcher

    action = args.indicator_action
    if action == "build":
        from .intake_pill import build, build_customizer

        directory = args.directory.expanduser()
        directory.mkdir(parents=True, exist_ok=True)
        for name, compile_helper in (("depose-intake-pill", build), ("depose-indicator-customize", build_customizer)):
            target = directory / name
            compile_helper(target)
            print(target)
        return
    if action == "preview":
        text = args.text if args.text is not None else {
            "processing": "Preparing transcript", "delivered": "Transcript delivered",
            "failed": "Delivery failed",
        }.get(args.phase, "")
        if len(text) > 220:
            raise ValueError("Preview text must be at most 220 characters")
        print(json.dumps(exchange({"action": "preview", "phase": args.phase, "text": text})))
        return

    path = config_path().absolute()
    config = load_config(path)
    portal = PortalWatcher()
    try:
        scheme = portal.scheme
    finally:
        portal.close()
    if action == "show":
        theme = resolve_theme(config, scheme)
        result = {"path": str(path), "appearance": config["appearance"], "preset": config["preset"],
                  "portal_scheme": scheme, "scheme": theme["scheme"], "theme": theme}
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            print(path)
            print(f"Portal {scheme or 'has no preference'}")
            print(f"{config['appearance'].capitalize()} appearance resolves to {theme['scheme']}")
            print(f"{config['preset']} preset")
            for key, value in theme.items():
                if key != "scheme":
                    print(f"  {key} = {value}")
        return
    _customize(path, config, scheme)


def _export_commands(subs):
    export = subs.add_parser(
        "export", help="Write a take's audio as a voice note and print its path",
        description="Link a take's recording into the voice-note directory as .ogg, or convert it with FFmpeg.")
    export.add_argument("id", metavar="TAKE_ID|last", help="A saved take ID, or last for the newest take with audio")
    export.add_argument("--format", choices=("ogg", "wav", "mp3", "flac"), default="ogg",
                        help="ogg links the recording itself (default); other formats are converted")
    export.add_argument("--to", type=Path, metavar="DIR", help="Output directory (default: the voice-note directory)")


def _export_main(args):
    from .intake_store import TAKE_ID
    from .intake_voice_notes import convert, export

    history = History()
    if args.id == "last":
        identifier = next((name for name in history.ids() if (history.path / name / "audio.opus").is_file()), None)
        if identifier is None:
            raise ValueError("No saved take has audio")
    elif TAKE_ID.fullmatch(args.id):
        identifier = args.id
    else:
        raise ValueError("Give a take ID from `depose dictation list` or last")
    audio = history.path / identifier / "audio.opus"
    if args.format == "ogg":
        note = export(audio, identifier, root=args.to if args.to is not None else history.voice_notes)
    else:
        note = convert(export(audio, identifier, root=history.voice_notes), args.format,
                       args.to if args.to is not None else history.voice_notes)
    print(note.absolute())


def main(argv):
    from . import keys
    from .cli import CONFIG_HELP

    keys.adopt_environment()
    parser = argparse.ArgumentParser(
        prog="depose dictation",
        description="Capture, transcribe and recover desktop dictation",
        epilog=(
            "For low-latency compositor key bindings, invoke `depose-dictation-edge start|start-fast|start-audio|audio|flip|stop|cancel|paste|paste-audio|recover|dictionary|collect` "
            "(installed beside `depose` by `make install-dictation`). "
            + CONFIG_HELP
        ),
    )
    subs = parser.add_subparsers(dest="action", required=True)
    for name, help_text in (("start", "Key press: begin a take, or stop a latched one"),
                            ("stop", "Key release: seal and transcribe the current take unless it latched"),
                            ("cancel", "Stop the current take and keep the audio without transcribing or pasting"),
                            ("audio", "Deliver the current take as an audio file instead of a transcript"),
                            ("flip", "For this take only, keep recording after release, or stop on release"),
                            ("status", "Show recorder and queue state"), ("list", "List private takes and their paths"),
                            ("daemon", "Serve the systemd-activated control socket"), ("units", "Print the user unit directory")):
        sub = subs.add_parser(name, help=help_text, epilog=CONFIG_HELP if name == "daemon" else None)
        if name == "start":
            sub.add_argument("--fast", action="store_true",
                             help="Use offline Parakeet for this take only. Run depose model install fast once.")
            sub.add_argument("--audio", action="store_true",
                             help="Deliver this take as an audio file instead of a transcript")
    latency = subs.add_parser("latency", help="Summarize recent key-to-paste timings from the user journal")
    latency.add_argument("--limit", type=int, default=50, help="Number of recent journal events (default 50)")
    latency.add_argument("--json", action="store_true")
    subs.add_parser("recover", help="Open saved dictations to review, retry or paste")
    subs.add_parser("dictionary", help="Open the dictation dictionary and review edits")
    subs.add_parser("collect", help="Queue edits from freshly selected dictation for review")
    retry = subs.add_parser("retry", help="Retry a saved take in the focused window")
    retry.add_argument("id")
    retry.add_argument("--accept-possible-charge", action="store_true")
    retry.add_argument("--setup", help="Select a named setup or exact file model ID for this retry")
    retry.add_argument("--accept-network-upload", action="store_true",
                       help="Permit a network retry for an older take with no recorded route")
    route = subs.add_parser("route", help="Show or select the named desktop dictation setup")
    route_actions = route.add_subparsers(dest="route_action", required=True)
    route_actions.add_parser("show", help="Show the effective route and its source")
    route_actions.add_parser("set", help="Persist a named setup or exact file model ID for new recordings").add_argument("setup")
    route_actions.add_parser("reset", help="Use the configured dictation setup")
    paste_parser = subs.add_parser("paste", help="Reinsert the latest transcript or a saved take by ID")
    paste_parser.add_argument("id", nargs="?")
    paste_parser.add_argument("--audio", action="store_true",
                              help="Paste the recording as a file instead of its transcript")
    subs.add_parser("delete", help="Remove one saved take and its files").add_argument("id")
    model = subs.add_parser("model", help="Inspect or control the desktop local model")
    model_actions = model.add_subparsers(dest="model_action", required=True)
    model_actions.add_parser("status", help="Show local model residency")
    preload = model_actions.add_parser("preload", help="Load a local model without recording")
    preload.add_argument("--fast", action="store_true", help="Warm Parakeet while keeping the selected route")
    model_actions.add_parser("unload", help="Release the model after previously queued work")
    _indicator_commands(subs)
    _mic_commands(subs)
    _export_commands(subs)
    if not argv:
        parser.print_help()
        return 0
    args = parser.parse_args(argv)
    try:
        if args.action == "indicator":
            _indicator_main(args)
            return 0
        if args.action == "mic":
            _mic_main(args)
            return 0
        if args.action == "export":
            _export_main(args)
            return 0
        if args.action == "latency":
            from .intake_latency import report
            report(args.limit, args.json)
            return 0
        if args.action == "units":
            print(Path(__file__).with_name("systemd"))
            return 0
        if args.action == "daemon":
            return _run_service()
        if args.action == "list":
            history = History()
            for identifier in history.ids():
                try:
                    row = history.read(identifier).describe()
                except (OSError, KeyError, ValueError):
                    row = {"id": identifier, "state": "inspect-files", "directory": str(history.path / identifier)}
                print(json.dumps(row))
            return 0
        command = {"action": args.action}
        if args.action == "route":
            command = {"action": f"route-{args.route_action}"}
            if args.route_action == "set":
                command["setup"] = args.setup
        if args.action == "model":
            command = {"action": f"model-{args.model_action}"}
            if args.model_action == "preload" and args.fast:
                command = {"action": "model-preload-fast"}
        if args.action in ("start", "stop", "cancel", "audio", "flip", "status", "recover", *TEACHING_ACTIONS):
            if args.action == "start" and args.fast and args.audio:
                raise IntakeError("Choose --fast or --audio")
            if args.action == "start" and (args.fast or args.audio):
                return edge("start-fast" if args.fast else "start-audio")
            return edge(args.action)
        if args.action == "retry":
            command["id"] = args.id
            command["accept_charge"] = args.accept_possible_charge
            command["accept_network"] = args.accept_network_upload
            if args.setup is not None:
                command["setup"] = args.setup
        elif args.action == "paste" and args.audio:
            command = {"action": "paste-audio", **({"id": args.id} if args.id is not None else {})}
        elif args.action == "paste" and args.id is not None:
            command["id"] = args.id
        elif args.action == "delete":
            command["id"] = args.id
        print(json.dumps(exchange(command)))
        return 0
    except ProviderFailure as exc:
        print(f"depose dictation: {exc.problem.message}", file=sys.stderr)
        return 2
    except subprocess.CalledProcessError:
        print("depose dictation: indicator helper build failed", file=sys.stderr)
        return 1
    except (OSError, ValueError, RuntimeError, IntakeError) as exc:
        print(f"depose dictation: {exc}", file=sys.stderr)
        return 1
