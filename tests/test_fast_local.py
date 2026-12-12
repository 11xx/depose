"""Offline acceptance for model acquisition, batch scheduling and verified readings."""
import hashlib
import io
import json
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

from depose import cli, engine, setups
from depose.catalog.install import RELEASES
from depose.domain import ProviderFailure
from depose.local import fast_worker, install
from depose.local.assets import LocalError, LocalPaths, write_json
from depose.local.download import PublicFetcher
from depose.local.families import FAST_DECODING, FAST_ENGINE, FAST_MODEL, FAST_ROUTE
from depose.local.models import RemoteFile, fetch_model, verify_model
from depose.local.runtime import install_runtime
from depose.provider import ProviderPolicy
from depose.request import RETENTION
from depose.resolution import resolve_plan
from depose.result import Result
from support.local_assets import FakeFetcher, fake_installer

FAST_FILES = {"model.safetensors": b"test weights", "parakeet_vocab.json": b'{"0":"test"}',
              "LICENSE": b"Test license"}


def assets(paths):
    runtime = install_runtime("cuda", engine=FAST_ENGINE, paths=paths, installer=fake_installer)
    _, repo, pin = RELEASES[FAST_MODEL]
    return runtime, fetch_model(repo, pin, engine=FAST_ENGINE, name=FAST_MODEL, paths=paths,
                                fetcher=FakeFetcher(FAST_FILES))


def test_install_checks_reuse_repair_and_failure(monkeypatch, capsys):
    paths = LocalPaths()
    calls = []

    def install_fake(profile, **kwargs):
        calls.append(profile)
        return install_runtime(profile, **kwargs, installer=fake_installer)

    fetcher = FakeFetcher(FAST_FILES)
    monkeypatch.setattr(install, "install_runtime", install_fake)
    monkeypatch.setattr(install, "PublicFetcher", lambda *_: fetcher)

    def command(*args):
        assert cli.main(["model", *args, "--json"]) == 0
        return json.loads(capsys.readouterr().out)["models"][0]

    assert command("install", "fast", "--dry-run")["model_state"] == "missing"
    assert not calls and not fetcher.attempts
    first = command("install", "fast")
    assert first["ready"] and first["revision"] == RELEASES[FAST_MODEL][2]
    assert first["runtime_digest"] and first["manifest_digest"]
    assert calls == ["cuda"]
    fetcher.attempts.clear()
    assert command("update", FAST_MODEL) == first
    assert not fetcher.attempts and calls == ["cuda"]
    (paths.models / first["manifest_digest"] / "model.safetensors").write_bytes(b"damaged")
    assert command("local")["model_state"] == "repair"
    assert command("install", "fast") == first and fetcher.attempts
    assert cli.main(["model", "install", "fast", "--profile", "cpu", "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "invalid-profile"


def test_update_does_not_repoint_name_on_failure(paths, monkeypatch):
    install_runtime("cpu", paths=paths, installer=fake_installer)
    prior = fetch_model("example/custom", "a" * 40, name="turbo", paths=paths, fetcher=FakeFetcher())
    row = install.inspect("turbo", "cpu", paths, {})
    assert row["model_state"] == "different"
    with pytest.raises(LocalError, match="already points"):
        install.ensure(row, paths, False, None)
    monkeypatch.setattr(install, "PublicFetcher", lambda *_: FakeFetcher({"model.bin": b"incomplete"}))
    with pytest.raises(LocalError, match="missing model assets"):
        install.ensure(row, paths, True, None)
    assert verify_model("turbo", paths=paths)["manifest_digest"] == prior["manifest_digest"]
    monkeypatch.setattr(install, "PublicFetcher", lambda *_: FakeFetcher())
    assert install.ensure(row, paths, True, None)["ready"]
    assert verify_model(prior["manifest_digest"], paths=paths)


@pytest.mark.parametrize("honor_range", [True, False])
def test_interrupted_download_resumes_verified_bytes(paths, tmp_path, monkeypatch, honor_range):
    data = b"abcdef"
    file = RemoteFile("model.bin", len(data), hashlib.sha256(data).hexdigest())
    target = tmp_path / file.path
    progress = []
    fetcher = PublicFetcher(paths, lambda _, **event: progress.append(event["bytes_done"]))
    fetcher.total, fetcher.count, fetcher.index = len(data), 1, 0
    ranges = []

    def response(request, timeout):
        ranges.append(request.get_header("Range"))
        resume = len(ranges) > 1 and honor_range
        stream = io.BytesIO(data[:3] if len(ranges) == 1 else data[3:] if resume else data)
        stream.status = 206 if resume else 200
        stream.headers = {"Content-Range": "bytes 3-5/6"}
        return stream

    monkeypatch.setattr("urllib.request.urlopen", response)
    with pytest.raises(ValueError, match="resume"):
        fetcher.download("example/test", "a" * 40, file, target)
    assert not target.exists()
    fetcher.download("example/test", "a" * 40, file, target)
    assert ranges == [None, "bytes=3-"] and target.read_bytes() == data
    assert progress == [3, 6]


@pytest.mark.production_catalog
def test_fast_is_explicit_and_offline(paths):
    request = setups.resolve(setup="fast")
    assert request[RETENTION] == "receipt"
    assert request["routing.offline"] and not request["routing.cloud"] and not request["routing.fallback"]
    for change in ({"routing.offline": False}, {"routing.cloud": True}, {"source.location": "https://example.org/file"}):
        with pytest.raises(ProviderFailure):
            setups.resolve(setup="fast", call=change)
    policy = ProviderPolicy(request, paths=paths)
    missing = resolve_plan(policy, 90, route=FAST_ROUTE)
    assert not missing.data["routes"] and "depose model install" in missing.problems[0].message
    assets(paths)
    for languages in ((), ("auto",), ("pt-BR",), ("en",)):
        result = resolve_plan(policy.with_values({"hints.languages": languages}), 90, route=FAST_ROUTE)
        [selected] = result.data["routes"]
        assert selected["route"]["id"] == FAST_ROUTE and selected["route"]["cost"]["estimated_usd"] == 0
        assert selected["region_policy"]["mode"] == "off"
    assert not resolve_plan(policy.with_values({"hints.languages": ("zh",)}), 90, route=FAST_ROUTE).data["routes"]
    assert not resolve_plan(ProviderPolicy(setups.resolve(setup="cli", call={"routing.offline": True}),
                                           paths=paths), 90).data["routes"]


def reading():
    tokens = [SimpleNamespace(token_id=n, text=text, start=n / 10, end=(n + 1) / 10, confidence=.92)
              for n, text in enumerate((" Ho", "me", " now."))]
    return SimpleNamespace(text="Home now.", tokens=tokens, chunks=[])


@pytest.mark.parametrize("short", [False, True])
def test_worker_batches_once_per_group_and_detects_missing_results(tmp_path, paths, monkeypatch, short):
    _, model = assets(paths)
    path = tmp_path / "source.wav"
    with wave.open(str(path), "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", ""))
        audio.writeframes(bytes(32000 * 10))
    chunks = [dict(id=str(i), input_start=i, input_end=i+1, core_start=i, core_end=i+1) for i in range(10)]
    request = tmp_path / "request.json"
    write_json(request, dict(audio_path=str(path), language="pt-BR", decoding=FAST_DECODING, chunks=chunks))
    calls = []

    def many(inputs, *, language, max_batch):
        assert language == "pt" and all(len(a) == 16000 for a in inputs)
        calls.append((len(inputs), max_batch))
        return [reading()] * (len(inputs) - int(short and len(calls) == 2))

    monkeypatch.setattr(fast_worker, "check_chunk_margin", lambda *_: None)
    output = tmp_path / "stream"
    code = fast_worker.run_worker(request, output, model_path=Path(model["path"]), device="cuda",
        compute_type="float16", model_manifest_digest=model["manifest_digest"], hub_cache=tmp_path,
        configure_cache=False, model_loader=lambda *_: SimpleNamespace(transcribe_many=many))
    assert calls == [(8, 8), (2, 8)]
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert rows[-1]["completed_chunks"] == (8 if short else 10)
    assert code == (3 if short else 0)
    native = next(r["native"] for r in rows if r["record"] == "segment")
    assert [word["word"] for word in native["words"]] == [" Home", " now."]
    assert native["tokens"][0]["confidence"] == .92 and "probability" not in native["words"][0]


def test_batch_streams_failures_and_closes_worker(tmp_path, capsys, monkeypatch):
    from depose import batch
    calls, closed = [], []

    def execute(request, worker, **kwargs):
        assert request["routing.model"] == FAST_ROUTE and request[RETENTION] == "evidence"
        calls.append((request["source.location"], worker, request["output.force"]))
        if len(calls) == 1:
            return Result("run", "failed")
        if len(calls) == 2:
            return Result("run", "partial", reused=True)
        return Result("run", "succeeded", text="Done")

    monkeypatch.setattr(engine, "execute", execute)
    monkeypatch.setattr(engine, "result", lambda operation, result: result)
    monkeypatch.setattr(batch.WarmWorker, "close", lambda self: closed.append(self))
    playlist = tmp_path / "files.txt"
    playlist.write_text("first.wav\n\nsecond file.wav\n")
    assert cli.main(["batch", "--files-from", str(playlist), "--json"]) == 1
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [r["result"]["status"] for r in rows] == ["failed", "succeeded"]
    assert [r["source"] for r in rows] == ["first.wav", "second file.wav"]
    assert [c[2] for c in calls] == [False, False, True]
    assert closed == [calls[0][1]] and len({c[1] for c in calls}) == 1


@pytest.mark.production_catalog
@pytest.mark.parametrize("keep", [False, True])
def test_fast_evidence_reconstructs_the_reference_and_obeys_retention(tmp_path, keep, monkeypatch):
    from depose.custody import reference_audio
    from depose.everyday import _records
    from support.media_stages import FakeTools

    source = tmp_path / "example.flac"
    source.write_bytes(b"Example media")
    _, model = assets(LocalPaths())
    monkeypatch.setattr(fast_worker, "check_chunk_margin", lambda *_: None)
    tools = FakeTools(codec="flac", duration=61)
    request = setups.resolve(setup="fast", call={RETENTION: "evidence", "source.location": str(source),
        "output.dir": str(tmp_path / "out"), "audio.chunk_seconds": 60, "evidence.retained_audio": keep})

    def worker(path, out, **options):
        assert options["engine"] == FAST_ENGINE and options["compute_type"] == "float16"
        payload = json.loads(path.read_bytes())
        assert payload["decoding"] == FAST_DECODING
        assert max(c["input_end"] - c["input_start"] for c in payload["chunks"]) <= 30
        backend = SimpleNamespace(transcribe_many=lambda inputs, **kw: [reading() for _ in inputs])
        return fast_worker.run_worker(path, out, model_path=Path(model["path"]), device=options["profile"],
            compute_type=options["compute_type"], model_manifest_digest=options["model_digest"],
            hub_cache=tmp_path, configure_cache=False, model_loader=lambda *_: backend)

    result = engine.result("run", engine.execute(request, runner=tools, worker=worker))
    assert result.status == "succeeded" and result.reported_model == FAST_MODEL
    assert not result.execution["has_cloud_requests"]
    bundle = Path(result.bundle.path)
    manifest, records = _records(bundle)
    assert any(a.role == "retained-audio" for a in manifest.files) is keep
    policy = next(r.options["policy"] for r in records if r.kind == "retained-audio")
    assert policy == ("opus-transcode" if keep else "native-source")
    summary = next(r.data for r in records if r.kind == "transcription-summary")
    assert summary["retained_audio"]["codec"] == ("opus" if keep else "flac")
    preparation = next(r for r in records if r.kind == "preparation")
    assert reference_audio(bundle, manifest, records, preparation, tmp_path,
                           source_path=source, runner=tools).is_file()


def test_install_rechecks_name_before_publication(paths, monkeypatch):
    install_runtime("cpu", paths=paths, installer=fake_installer)
    plan = install.inspect("turbo", "cpu", paths, {})
    custom = fetch_model("example/other", "c" * 40, name="turbo", paths=paths, fetcher=FakeFetcher())
    monkeypatch.setattr(install, "PublicFetcher", lambda *_: FakeFetcher())
    with pytest.raises(ValueError, match="name changed"):
        install.ensure(plan, paths, False, None)
    assert verify_model("turbo", paths=paths)["manifest_digest"] == custom["manifest_digest"]
