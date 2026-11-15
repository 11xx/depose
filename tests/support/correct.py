from ai_transcribe.convert import read_projection
from ai_transcribe.domain import EvidenceRecord, Utterance
from ai_transcribe.evidence import read_bytes
from ai_transcribe.provider import provide
import json
from dataclasses import replace
from pathlib import Path


from ai_transcribe.corrections import SCHEMA, TOKENIZER, UNICODE_POLICY
from ai_transcribe.domain import EvidenceManifest
from support.media_stages import FakeTools
from support.provider_list import install_assets
from support.provider_surface import fake_worker


RULE = {"id": "whisper-spelling", "languages": [], "match": "whispr", "case_policy": "ascii-insensitive",
        "replacement": "Whisper", "reason": "literal spelling", "action": "apply"}


def rules(*items):
    return json.dumps({"schema": SCHEMA, "tokenizer": TOKENIZER, "unicode_policy": UNICODE_POLICY,
                       "rules": list(items)}).encode()


def worker_with(text=" whispr then", **options):
    return lambda *args, **kwargs: fake_worker(*args, text=text, **options, **kwargs)


def transcribe(context, tmp_path, *, worker=None, duration=121, adapter=None, install=True, **changes):
    request, policy, store = context
    if install:
        install_assets(policy, tmp_path, profile="cpu")
    request = replace(request, **changes)
    provide(request, store=store, policy=policy, runner=FakeTools(duration=duration),
            worker=worker or worker_with(), region_adapter=adapter)
    return Path(request.bundle_dir)


def contribution(directory):
    """The bundle's own contribution: the latest in manifest order, as consumers select it."""
    manifest = EvidenceManifest.from_bytes(read_bytes(directory / "manifest.json"))
    return [r for r in (EvidenceRecord.from_bytes(read_bytes(directory / a.path)) for a in manifest.records)
            if r.kind == "contribution"][-1]


def tree(directory):
    return {str(p.relative_to(directory)): p.read_bytes() for p in sorted(directory.rglob("*")) if p.is_file()}


def offline(monkeypatch):
    """Fail on any socket, HTTP client, credential lookup or child process."""
    calls = []

    def refuse(*args, **kwargs):
        calls.append(args)
        raise AssertionError("corrections must not reach networks, credentials or processes")
    for target in ("socket.socket.connect", "socket.create_connection", "socket.getaddrinfo", "httpx.Client.send",
                   "subprocess.Popen", "ai_transcribe.auth.resolve_api_key", "ai_transcribe.auth.try_resolve_api_key",
                   "ai_transcribe.auth._read_authinfo", "ai_transcribe.auth._run_key_command",
                   "ai_transcribe.auth._lookup_secret_tool", "ai_transcribe.cloud.resolve_api_key",
                   "ai_transcribe.everyday.try_resolve_api_key", "ai_transcribe.provider._read_authinfo"):
        monkeypatch.setattr(target, refuse)
    return calls


def transformation(directory):
    """The transformation record named by the bundle's own contribution, never an inherited one."""
    return EvidenceRecord.from_bytes(read_bytes(directory / contribution(directory).data["correction"]["transformation"]["path"]))


def utterances(directory, projection):
    return [row for row in read_projection(directory, projection)[1] if isinstance(row, Utterance)]
