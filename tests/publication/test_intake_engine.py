"""Exercise native files through the real private pipeline and cloud request builder."""
import base64
import json
import os
import subprocess
from datetime import date
from decimal import Decimal
from threading import Event, Thread

import httpx
import pytest

from depose import acquire, dictation, dictionary, keys, settings
from depose.catalog.presets import DICTATION_ROUTES
from depose.cli import main
from depose.cloud import HTTPTransport
from depose.intake_audio import _encoder_command
from depose.intake_engine import NativeEngine, NativeTranscriptionError
from depose.pipeline import usage

pytestmark = pytest.mark.production_catalog
ROUTE = DICTATION_ROUTES[0]
MODEL = ROUTE.partition(":")[2]
KEY = "synthetic-dictation-account"
CONTENT = "synthetic recording contents"


@pytest.fixture
def recording(tmp_path):
    def make(seconds=1, *, silent=False):
        path = tmp_path / "private-recording.ogg"
        signal = "anullsrc=cl=mono:r=48000" if silent else "aevalsrc=0.15*sin(2*PI*(320*t+1.3*t*t)):s=48000"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", signal, "-t", str(seconds),
                        "-c:a", "libopus", str(path)], check=True, capture_output=True, timeout=20)
        return path
    return make


@pytest.fixture
def native_take(tmp_path):
    pcm = subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=f=320:r=48000",
         "-t", "1.013", "-f", "s16le", "-"],
        check=True, capture_output=True, timeout=20).stdout
    path = tmp_path / "take"
    path.write_bytes(subprocess.run(_encoder_command(), input=pcm, check=True,
                                    capture_output=True, timeout=20).stdout)
    return path


def configure(request=0.02, daily=0.20, model=ROUTE):
    path = settings.settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    routing = f'[setups.dictation.routing]\nmodel = "{model}"\n' if model else ""
    path.write_text(f"[service]\nrequest_usd = {request}\ndaily_usd = {daily}\n" + routing)


@pytest.fixture
def transport(monkeypatch):
    monkeypatch.setenv(keys.BACKENDS["openrouter"].variable, KEY)

    def install(handler):
        def factory(*, trust_env):
            assert not trust_env
            return HTTPTransport(transport=httpx.MockTransport(handler), trust_env=trust_env)
        monkeypatch.setattr(dictation, "HTTPTransport", factory)
    return install


def receipt():
    with usage.read_ledger() as rows:
        return list(map(json.loads, rows))


def daily_exposure():
    path = usage._directory() / "dictation-exposure" / date.today().isoformat()
    return Decimal(path.read_text())


def uploaded(request):
    assert request.headers["Authorization"] == f"Bearer {KEY}"
    form = json.loads(request.content)
    assert form["model"] == MODEL
    assert form["provider"]["zdr"] is True
    assert form["input_audio"]["format"] == "ogg"
    return base64.b64decode(form["input_audio"]["data"], validate=True)


def response(status, body, *, headers=None):
    return httpx.Response(status, stream=httpx.ByteStream(json.dumps(body).encode()), headers=headers)


def test_native_probes_overlap_and_preserve_request_and_quote(native_take, transport, monkeypatch):
    configure()
    sent, marks, probe_paths = [], [], []

    def handle(request):
        assert request.method == "POST" and len(marks) == len(sent) + 1
        assert uploaded(request) == native_take.read_bytes()
        sent.append(request.content)
        return response(200, {"text": CONTENT})

    def transcribe():
        engine = NativeEngine()
        try:
            assert engine.transcribe(native_take, lambda: marks.append(daily_exposure())) == CONTENT
        finally:
            engine.close()

    transport(handle)
    run = subprocess.run
    measuring, probing = Event(), Event()

    def overlapping(argv, *args, **kwargs):
        if argv[0] == "ffprobe":
            assert "-show_program_version" in argv
            probe_paths.append(argv[-1])
            probing.set()
            assert measuring.wait(5)
        elif "volumedetect" in argv:
            probe_paths.append(argv[argv.index("-i") + 1])
            measuring.set()
            assert probing.wait(5)
        else:
            pytest.fail(f"unexpected media preparation command: {argv[0]}")
        return run(argv, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(subprocess, "run", overlapping)
        transcribe()
    assert len(probe_paths) == 2 and len(set(probe_paths)) == 1
    assert probe_paths[0] != str(native_take)

    # An ffprobe without combined version reporting still supplies the original duration and quote.
    def legacy(argv, *args, **kwargs):
        if "-show_program_version" in argv:
            raise subprocess.CalledProcessError(1, argv, stderr=b"unsupported option")
        return run(argv, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(subprocess, "run", legacy)
        transcribe()

    def no_sealed_copy(*args):
        raise OSError("memfd unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(acquire, "_memfd", no_sealed_copy)
        transcribe()
    assert sent == [sent[0]] * 3
    original = native_take.read_bytes()
    index = original.index(b"OpusHead") + 10
    pre_skip = int.from_bytes(original[index:index + 2], "little")
    assert pre_skip > 0
    rows = receipt()
    assert [r["audio_seconds"] for r in rows] == pytest.approx([1.013 + pre_skip / 48000] * 3)
    assert [r["estimated_usd"] for r in rows] == [rows[0]["estimated_usd"]] * 3
    assert rows[0]["estimated_usd"] > 0


@pytest.mark.parametrize("damage", ["checksum", "truncated", "trailing", "replaced"])
def test_native_bad_or_changed_take_never_marks_exposure(native_take, transport, monkeypatch, damage):
    configure()
    original = native_take.read_bytes()
    if damage == "checksum":
        page = original.index(b"OggS", original.index(b"OggS", 1) + 4)
        native_take.write_bytes(original[:page + 22] + bytes([original[page + 22] ^ 1]) + original[page + 23:])
    elif damage == "truncated":
        native_take.write_bytes(original[:-1])
    elif damage == "trailing":
        native_take.write_bytes(original + b"junk")
    else:
        run = subprocess.run

        def replace_during_probe(argv, *args, **kwargs):
            result = run(argv, *args, **kwargs)
            if "-show_format" in argv:
                native_take.write_bytes(original + b"junk")
            return result

        monkeypatch.setattr(subprocess, "run", replace_during_probe)

    transport(lambda request: pytest.fail("a damaged or changed take reached POST"))
    engine = NativeEngine()
    try:
        with pytest.raises(NativeTranscriptionError) as failure:
            engine.transcribe(native_take, lambda: pytest.fail("exposure marked for unvalidated bytes"))
        assert failure.value.code == "invalid-request"
    finally:
        engine.close()
    assert receipt()[0]["cloud_posts"] == 0


def test_short_upload_uses_original_and_metadata_is_independent(recording, transport, isolated_process, capsys):
    path = recording()
    configure(model=None)
    dictionary.update("Acme", entry=dictionary.Entry("Acme", unambiguous=("a say me",)))
    exposed = path.with_suffix(".exposed")
    looked_up, release, returned = Event(), Event(), Event()
    results, sent = [], []

    def mark():
        assert daily_exposure() > 0
        with exposed.open("wb") as stream:
            stream.write(b"1")
            stream.flush()
            os.fsync(stream.fileno())

    def handle(request):
        if request.method == "POST":
            assert exposed.read_bytes() == b"1"
            sent.append(uploaded(request))
            return response(200, {"text": "a say me"}, headers={"x-generation-id": "gen-native"})
        assert request.headers["Authorization"] == f"Bearer {KEY}"
        assert request.url.params["id"] == "gen-native"
        looked_up.set()
        assert release.wait(5)
        return response(200, {"data": {"id": "gen-native", "api_type": "stt", "model": MODEL,
                                       "total_cost": 0.001, "generation_time": 42}})

    def transcribe():
        try:
            results.append(engine.transcribe(path, mark))
        finally:
            returned.set()

    transport(handle)
    engine = NativeEngine()
    thread = Thread(target=transcribe)
    thread.start()
    try:
        assert looked_up.wait(5) and returned.wait(1)
        assert results == ["Acme"]
        assert sent == [path.read_bytes()]
        (pending,) = receipt()
        assert pending["surface"] == "dictation" and pending["outcome"] == "succeeded"
        assert pending["cloud_posts"] == 1
        assert "reported_usd" not in pending and "reconcile" not in pending["timings"]
    finally:
        release.set()
        thread.join(5)
        engine.close()
    (completed,) = receipt()
    assert completed["reported_usd"] == 0.001 and completed["provider_inference_seconds"] == 0.042
    assert daily_exposure() == Decimal("0.001")
    assert main(["usage", "--by", "setup", "--setup", "dictation", "--json"]) == 0
    (group,) = json.loads(capsys.readouterr().out)["groups"]
    assert group["key"] == "dictation" and group["calls"] == 1
    assert group["outcomes"] == {"succeeded": 1}
    ledger = (usage._directory() / "usage.jsonl").read_text()
    assert all(secret not in ledger for secret in ("Acme", "a say me", path.name, KEY, "gen-native"))
    assert sorted(item.name for item in usage._directory().iterdir()) == [
        "dictation-exposure", "dictation-metadata", "usage.jsonl"]
    assert list((isolated_process.root / "tmp").iterdir()) == []


def test_daily_counter_does_not_also_charge_its_usage_row(recording, transport):
    path = recording()
    configure(daily=0.0014)
    events, looked_up = [], []

    def handle(request):
        if request.method == "GET":
            looked_up.append(request.url.params["id"])
            return response(200, {"data": {"id": "gen-shared", "api_type": "stt", "model": MODEL,
                                           "total_cost": 0.0007}})
        assert request.method == "POST"
        assert events[-1] == "mark"
        events.append("post")
        return response(200, {"text": CONTENT, "usage": {"cost": 0.0007}},
                        headers={"x-generation-id": "gen-shared"})

    transport(handle)
    for _ in range(2):
        engine = NativeEngine()
        try:
            assert engine.transcribe(path, lambda: events.append("mark")) == CONTENT
        finally:
            engine.close()
    assert daily_exposure() == Decimal("0.0014")
    engine = NativeEngine()
    try:
        with pytest.raises(NativeTranscriptionError) as failure:
            engine.transcribe(path, lambda: events.append("mark"))
        assert failure.value.code == "cost-ceiling-exceeded"
    finally:
        engine.close()
    assert events == ["mark", "post", "mark", "post"]
    assert looked_up == ["gen-shared"]
    assert [r["cloud_posts"] for r in receipt()] == [1, 1, 0]


@pytest.mark.parametrize(("case", "expected", "events", "outcome"), [
    ("silence", "silence", [], "refused"),
    ("request-limit", "cost-ceiling-exceeded", [], "unavailable"),
    ("mark-error", "exposure", ["mark"], "unavailable"),
    ("empty", "empty", ["mark", "post"], "failed"),
])
def test_refused_or_empty_is_never_delivered(recording, transport, case, expected, events, outcome):
    path = recording(silent=case == "silence")
    configure(request=0 if case == "request-limit" else 0.02)
    observed = []

    def handle(request):
        uploaded(request)
        observed.append("post")
        return response(200, {"text": "  "})

    def mark():
        observed.append("mark")
        if case == "mark-error":
            raise RuntimeError(CONTENT)

    transport(handle)
    engine = NativeEngine()
    try:
        with pytest.raises(NativeTranscriptionError) as failure:
            engine.transcribe(path, mark)
        assert failure.value.code == expected
        assert CONTENT not in str(failure.value) and path.name not in str(failure.value)
    finally:
        engine.close()
    assert observed == events
    if case == "mark-error":
        assert daily_exposure() == 0
    (row,) = receipt()
    assert row["outcome"] == outcome and row["cloud_posts"] == events.count("post")


@pytest.mark.parametrize("incomplete", [False, True])
def test_long_recording_uses_real_chunks_and_requires_complete_pass(recording, transport, incomplete):
    whole = recording(261)
    original = whole.read_bytes()
    configure(request=0.20, daily=0.30)
    payloads, marks = [], []

    def mark():
        marks.append(daily_exposure())

    def handle(request):
        assert request.method == "POST" and len(marks) == len(payloads) + 1
        audio = uploaded(request)
        assert audio.startswith(b"OggS") and len(audio) < len(original)
        payloads.append(audio)
        if incomplete and len(payloads) == 2:
            return response(400, {"detail": CONTENT})
        return response(200, {"text": f"Chunk {len(payloads)}."})

    transport(handle)
    engine = NativeEngine()
    try:
        if incomplete:
            with pytest.raises(NativeTranscriptionError) as failure:
                engine.transcribe(whole, mark)
            assert failure.value.code == "partial-http-400" and CONTENT not in str(failure.value)
        else:
            text = engine.transcribe(whole, mark)
            assert len(payloads) >= 5
            assert all(f"Chunk {number}." in text for number in range(1, len(payloads) + 1))
    finally:
        engine.close()
    assert whole.read_bytes() == original
    assert len(set(payloads)) == len(marks) == len(payloads)
    assert marks == sorted(set(marks))
    (row,) = receipt()
    assert row["audio_seconds"] > 259 and row["cloud_posts"] == len(payloads)
    assert row["outcome"] == ("partial" if incomplete else "succeeded")


def test_native_dictation_limits_are_opt_in_and_ignore_evidence_usage(recording, transport):
    from datetime import datetime, timezone

    path = recording()
    config = settings.settings_path()
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(f'[cloud]\nmax_cost_usd = 0.0\n[setups.dictation.routing]\nmodel = "{ROUTE}"\n')
    usage._append({"time": datetime.now(timezone.utc).isoformat(), "surface": "run", "outcome": "succeeded",
                   "estimated_usd": 15.0, "reported_usd": 15.0, "cloud_posts": 15, "reused": False})
    posts = []

    def handle(request):
        posts.append(uploaded(request))
        return response(200, {"text": CONTENT, "usage": {"cost": 0.0007}})

    transport(handle)
    engine = NativeEngine()
    try:
        assert engine.transcribe(path, lambda: None) == CONTENT
    finally:
        engine.close()
    assert len(posts) == 1

    # Opt-in daily_usd tracks dictation only, not the $15 evidence receipt.
    configure(request=0.02, daily=0.0014)
    engine = NativeEngine()
    try:
        assert engine.transcribe(path, lambda: None) == CONTENT
        with pytest.raises(NativeTranscriptionError) as failure:
            engine.transcribe(path, lambda: None)
        assert failure.value.code == "cost-ceiling-exceeded"
    finally:
        engine.close()
    assert len(posts) == 2


def test_locked_store_never_marks_exposure_and_401_reports_rejected(recording, transport, monkeypatch, tmp_path):
    path = recording()
    configure()
    keys.forget_environment()
    monkeypatch.delenv(keys.BACKENDS["openrouter"].variable, raising=False)
    bin_dir = tmp_path / "fake-bin"
    bin_dir.mkdir()
    fake_pass = bin_dir / "pass"
    fake_pass.write_text('#!/bin/sh\necho "gpg: public key decryption failed: Operation cancelled" >&2\nexit 2\n')
    fake_pass.chmod(0o755)
    monkeypatch.setattr(keys, "_tool", lambda name: str(fake_pass) if name == "pass" else None)
    assert keys.main(["use", "openrouter", "pass:ai-transcribe"]) == 0

    transport(lambda request: pytest.fail("locked key store must never reach HTTP POST"))
    engine = NativeEngine()
    try:
        with pytest.raises(NativeTranscriptionError) as failure:
            engine.transcribe(path, lambda: pytest.fail("locked key store must never mark exposure"))
        assert failure.value.code == "credential-store-locked"
        assert failure.value.detail == {
            "backend": "openrouter",
            "reason": "store-locked",
            "store_kind": "pass",
            "store_label": "pass:ai-transcribe",
        }
    finally:
        engine.close()
    assert not (usage._directory() / "dictation-exposure").exists()
    assert receipt()[-1]["cloud_posts"] == 0

    # A provider HTTP 401/403 is distinguished from a local locked key store.
    assert keys.main(["forget", "openrouter"]) == 0
    monkeypatch.setenv(keys.BACKENDS["openrouter"].variable, KEY)
    keys.adopt_environment()
    marks = []
    transport(lambda request: response(401, {"error": "unauthorized"}))
    engine = NativeEngine()
    try:
        with pytest.raises(NativeTranscriptionError) as rejected:
            engine.transcribe(path, lambda: marks.append("mark"))
        assert rejected.value.code == "credential-rejected"
        assert rejected.value.detail == {"backend": "openrouter", "reason": "http-401", "http_status": 401}
    finally:
        engine.close()
    assert marks == ["mark"]


def test_picked_file_model_survives_route_switch_and_uses_protected_upload(native_take, transport, tmp_path):
    from depose.intake_route import Routes, RouteSnapshot

    configure(model=None)
    routes = Routes(tmp_path / "selection")
    routes.set(ROUTE)
    snapshot, _ = routes.current()
    assert snapshot.model_override and snapshot.pinned_route == ROUTE
    routes.set("fast")
    sent, marks = [], []

    def handle(request):
        sent.append(uploaded(request))
        return response(200, {"text": CONTENT})

    transport(handle)
    engine = NativeEngine()
    try:
        result = engine.transcribe(native_take, lambda: marks.append(daily_exposure()),
                                   routing=RouteSnapshot.parse(snapshot.wire()))
    finally:
        engine.close()
    assert result == CONTENT and sent == [native_take.read_bytes()] and len(marks) == 1


@pytest.mark.parametrize("status", [413, 429, 502, 503, 504])
def test_native_file_refusal_preserves_status_without_body_or_replay(native_take, transport, status):
    configure()
    marks = []
    sent = []

    def handle(request):
        sent.append(request.method)
        return response(status, {"error": CONTENT})

    transport(handle)
    engine = NativeEngine()
    try:
        with pytest.raises(NativeTranscriptionError) as failure:
            engine.transcribe(native_take, lambda: marks.append(True))
        assert failure.value.code == f"file-http-{status}"
        assert CONTENT not in str(failure.value)
        assert sent == ["POST"] and marks == [True]
    finally:
        engine.close()
