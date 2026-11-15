import json
from dataclasses import replace
from pathlib import Path


from ai_transcribe.corrections import SCHEMA, TOKENIZER, UNICODE_POLICY
from ai_transcribe.domain import EvidenceManifest, EvidenceRecord
from ai_transcribe.evidence import read_bytes
from ai_transcribe.provider import provide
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
