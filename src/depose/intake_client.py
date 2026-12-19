"""Send push-to-talk edges to the resident service without loading the engine."""
import json
import os
import socket
import sys


TEACHING_ACTIONS = ("dictionary", "collect")


class IntakeError(Exception):
    pass


def _socket_address():
    return os.path.join(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}"), "depose-intake.sock")


def socket_path():
    from pathlib import Path
    return Path(_socket_address())


_DEFAULT_SOCKET_PATH = socket_path


def exchange(command):
    address = _socket_address() if socket_path is _DEFAULT_SOCKET_PATH else str(socket_path())
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as channel:
        channel.settimeout(15)
        channel.connect(address)
        channel.sendall(json.dumps(command).encode())
        data = json.loads(channel.recv(16384))
        if "error" in data:
            raise IntakeError(data["error"])
        return data


def edge(action):
    from .local.key_variables import remove
    remove()
    command = {"action": action}
    try:
        if action in ("start", "start-fast", "start-audio", "audio", "flip", "stop", "cancel"):
            # Launcher processes can reach the socket out of order on a short tap.
            with open("/proc/self/stat", "r", encoding="ascii") as stat_file:
                command["edge_tick"] = int(stat_file.read().rsplit(")", 1)[1].split()[19])
        print(json.dumps(exchange(command)))
        return 0
    except (OSError, ValueError, IntakeError) as exc:
        print(f"depose dictation: {exc}", file=sys.stderr)
        return 1
