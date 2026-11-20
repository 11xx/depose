"""Send push-to-talk edges to the resident service without loading the engine."""
import json
import os
import socket
import sys
from pathlib import Path


class IntakeError(Exception):
    pass


def socket_path():
    return Path(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")) / "depose-intake.sock"


def exchange(command):
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as channel:
        channel.settimeout(15)
        channel.connect(str(socket_path()))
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
        if action in ("start", "stop"):
            # Launcher processes can reach the socket out of order on a short tap.
            command["edge_tick"] = int(Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19])
        print(json.dumps(exchange(command)))
        return 0
    except (OSError, ValueError, IntakeError) as exc:
        print(f"depose dictation: {exc}", file=sys.stderr)
        return 1
