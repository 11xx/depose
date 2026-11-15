from support.provider_surface import fake_worker
from pathlib import Path
import json

import pytest

from ai_transcribe.evidence import read_bytes
from ai_transcribe import cli, everyday
from ai_transcribe.cloud import HTTPResponse
from support.media_stages import FakeTools


@pytest.fixture
def command(context, tmp_path, monkeypatch):
    request, policy, store = context
    calls = {"worker": [], "http": []}
    tools = FakeTools(duration=1)
    def worker(*args, **options):
        calls["worker"].append(options)
        return fake_worker(*args, **options)
    def transport(payload):
        calls["http"].append(payload)
        return HTTPResponse(200, b'{"text":"A different example","usage":{"cost":0.001}}')
    def execute(args):
        return everyday.run(args, store=store, policy=policy, runner=tools, worker=worker, http_transport=transport)
    monkeypatch.setattr(cli, "run_everyday", execute)
    argv = [request.source, "--output-dir", str(tmp_path / "output")]
    return argv, request, policy, store, tools, calls


def current(path):
    entry = json.loads(read_bytes(path / "current.json"))
    return entry, path / entry["bundle"]


def transcript(capsys):
    captured = capsys.readouterr()
    return Path(captured.out.strip().splitlines()[-1]), captured.err


def tree(path):
    return {str(p.relative_to(path)): p.read_bytes() for p in path.rglob("*") if p.is_file()}
