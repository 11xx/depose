"""The native dictionary shortcuts carry only the requested verb."""
import json
import os
import socket
import subprocess

from depose.intake_pill import build_edge


def test_native_teaching_edges(tmp_path):
    edge = tmp_path / "edge"
    build_edge(edge, strict=True)
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as listener:
        listener.bind(os.path.join(os.environ["HOME"], "depose-intake.sock"))
        listener.settimeout(3)
        listener.listen()
        for action in ("dictionary", "collect"):
            with subprocess.Popen([edge, action], env={"XDG_RUNTIME_DIR": os.environ["HOME"]},
                                  stdout=subprocess.PIPE) as child:
                channel, _ = listener.accept()
                with channel:
                    assert json.loads(channel.recv(4096)) == {"action": action}
                    channel.sendall(b'{"state":"queued"}')
                assert child.wait(timeout=3) == 0
                assert json.loads(child.stdout.read()) == {"state": "queued"}
