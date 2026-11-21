"""Push-to-talk controls over a per-user Unix socket."""
from __future__ import annotations

import argparse
import json
import os
import selectors
import signal
import socket
import struct
import sys
from contextlib import contextmanager
from pathlib import Path

from .domain import ProviderFailure
from .intake_client import IntakeError, edge, exchange, socket_path
from .intake_controller import Controller
from .intake_store import History

MAX_CONTROL = 1024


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
        if not isinstance(command, dict) or command.keys() - {"action", "id", "accept_charge", "edge_tick"}:
            raise ValueError
        action = command["action"]
        if action in ("start", "stop", "status") and len(command) == 1:
            result = getattr(controller, action)()
        elif action in ("start", "stop") and set(command) == {"action", "edge_tick"}:
            tick = command["edge_tick"]
            if type(tick) is not int or tick < 0:
                raise ValueError
            result = controller.key(action, tick)
        elif action == "paste" and set(command) == {"action"}:
            result = controller.paste_last()
        elif action in ("retry", "paste") and type(command.get("accept_charge", False)) is bool:
            result = controller.submit(command["id"], paste_only=action == "paste",
                                       accept_charge=command.get("accept_charge", False))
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


def serve(listener, controller, shutdown):
    with selectors.DefaultSelector() as events:
        events.register(listener, selectors.EVENT_READ)
        events.register(shutdown, selectors.EVENT_READ)
        while True:
            for key, _ in events.select():
                if key.fileobj is shutdown:
                    return
                conn, _ = listener.accept()
                with conn:
                    _handle(conn, controller)


def _run_service():
    from . import settings
    from .request import RETENTION
    from .intake_audio import Capture, salvage
    from .intake_desktop import Indicator, focused_target, paste_text
    from . import keys
    from .intake_worker import RecordingEngine

    settings.read()
    path, explicit = settings.config_path()
    override = path.absolute() if explicit else None

    def paste(text, target):
        with settings.use_config(override):
            paste_text(text, target)

    if os.environ.get("LISTEN_PID") != str(os.getpid()) or os.environ.get("LISTEN_FDS") != "1":
        raise IntakeError("Start the depose-intake.socket user unit")
    with socket.socket(fileno=3) as listener, _shutdown_pair() as pair:
        if (listener.family != socket.AF_UNIX or listener.type != socket.SOCK_SEQPACKET
                or listener.getsockname() != str(socket_path())):
            raise IntakeError("Unexpected dictation socket")
        def keep():
            config = settings.read()
            if config.setups.get("dictation", {}).get(RETENTION) == "none":
                raise IntakeError("Native capture requires a recoverable recording")
            return config.keep_dictation_history

        history = History()
        history.recover()
        indicator = Indicator()
        engine = RecordingEngine(keys.dictation_worker_credentials(), config=override)
        def timing(identifier, outcome, milliseconds):
            print(json.dumps({"dictation_take": identifier, "outcome": outcome, **milliseconds}),
                  file=sys.stderr, flush=True)

        controller = Controller(history, Capture, salvage, engine, indicator, focused_target, paste, keep, timing)
        if warm := getattr(indicator, "warm", None):
            try:
                warm()
            except (OSError, RuntimeError):
                pass
        read, write = pair
        previous = {sig: signal.signal(sig, lambda *_: write.send(b"x")) for sig in (signal.SIGTERM, signal.SIGINT)}
        try:
            serve(listener, controller, read)
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
            controller.close()
    return 0


@contextmanager
def _shutdown_pair():
    read, write = socket.socketpair()
    with read, write:
        yield read, write


def main(argv):
    from . import keys
    from .cli import CONFIG_HELP

    keys.adopt_environment()
    parser = argparse.ArgumentParser(prog="depose dictation", description="Capture, transcribe and recover desktop dictation",
                                     epilog=CONFIG_HELP)
    subs = parser.add_subparsers(dest="action", required=True)
    for name, help_text in (("start", "Begin a microphone take"), ("stop", "Seal and transcribe the current take"),
                            ("status", "Show recorder and queue state"), ("list", "List private takes and their paths"),
                            ("daemon", "Serve the systemd-activated control socket"), ("units", "Print the user unit directory")):
        subs.add_parser(name, help=help_text, epilog=CONFIG_HELP if name == "daemon" else None)
    retry = subs.add_parser("retry", help="Retry a saved take in the focused window")
    retry.add_argument("id")
    retry.add_argument("--accept-possible-charge", action="store_true")
    subs.add_parser("paste", help="Reinsert the latest transcript or a saved take by ID").add_argument("id", nargs="?")
    if not argv:
        parser.print_help()
        return 0
    args = parser.parse_args(argv)
    try:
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
        if args.action in ("start", "stop", "status"):
            return edge(args.action)
        if args.action == "retry":
            command["id"] = args.id
            command["accept_charge"] = args.accept_possible_charge
        elif args.action == "paste" and args.id is not None:
            command["id"] = args.id
        print(json.dumps(exchange(command)))
        return 0
    except ProviderFailure as exc:
        print(f"depose dictation: {exc.problem.message}", file=sys.stderr)
        return 2
    except (OSError, ValueError, IntakeError) as exc:
        print(f"depose dictation: {exc}", file=sys.stderr)
        return 1
