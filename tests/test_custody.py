import json
import subprocess
from pathlib import Path

import pytest

from depose.acquire import acquire_local, acquire_url
from depose.custody import resolve_source, validate_settings
from depose.domain import ProviderFailure, Sha256
from depose.evidence import verify_bundle
from depose.prepare import prepare_audio
from support.evidence import writer
from support.media_stages import FakeTools
from support.custody import records

CONFIG = {"custodian": "mediahold", "root": "/srv/media/archive",
          "archive_id": "00000000-0000-0000-0000-000000000001"}


def acquisition(output, source, *, retain=False):
    acquire_local(source, output, retain_source=retain, runner=FakeTools(duration=1))
    return next(r for r in records(output) if r.kind == "acquisition")


def test_resolver_prefers_bundle_then_caller_and_never_invokes_unconfigured_custodian(tmp_path):
    source = tmp_path / "source.webm"
    source.write_bytes(b"original")
    work = tmp_path / "work"
    work.mkdir()
    with writer(tmp_path / "bundle") as output:
        acquired = acquisition(output, source, retain=True)
        source.unlink()
        output.finish()
        resolved = resolve_source(output.directory, output.manifest, acquired, work,
            source_path="/srv/media/missing.webm", custody=CONFIG,
            custodian_runner=lambda *a, **k: pytest.fail("retained source consulted custodian"))
        assert resolved.read_bytes() == b"original"
    source.write_bytes(b"original")
    with writer(tmp_path / "cited") as output:
        acquired = acquisition(output, source)
        caller = tmp_path / "caller.webm"
        source.rename(caller)
        output.finish()
        assert resolve_source(output.directory, output.manifest, acquired, work, source_path=caller,
            custody=CONFIG, custodian_runner=lambda *a, **k: pytest.fail("caller consulted custodian")) == caller
        assert verify_bundle(output.directory) == ()


def test_mediahold_contract_and_digest_filter_precede_local_path(tmp_path):
    source, held = tmp_path / "source.webm", tmp_path / "held.webm"
    source.write_bytes(b"original")
    held.write_bytes(b"original")
    with writer(tmp_path / "bundle") as output:
        acquired = acquisition(output, source)
        digest = str(Sha256.of(b"original"))
        assert acquired.data["custody_subject"] == {"platform": "depose", "kind": "sources", "native_id": digest}
        expected_subjects = [
            {"platform": "depose", "kind": "sources", "native_id": digest},
            {"platform": "ai-transcribe", "kind": "sources", "native_id": digest},
        ]
        def invoke(argv, **options):
            assert argv == ["mediahold", "resolve", "--root", CONFIG["root"], "--request", "-", "--json"]
            request = json.loads(options["input"])
            assert request == {"schema": "mediahold.request/1", "expected_archive_id": CONFIG["archive_id"],
                "caller_id": "depose", "operation_key": "resolve:" + digest,
                "subjects": expected_subjects, "profile": None,
                "requirements": ["media"], "bounds": {}}
            artifacts = [{"sha256": digest, "size": 8,
                "holding": {"kind": "external", "locator": str(held)}}]
            return subprocess.CompletedProcess(argv, 0, json.dumps({"schema": "mediahold.result/1", "ok": True,
                "result": {"schema": "mediahold.resolve/1", "items": [
                    {"subject": request["subjects"][0], "found": False, "captures": []},
                    {"subject": request["subjects"][1], "found": True, "captures": [{"artifacts": artifacts}]},
                ]}}).encode(), b"")
        assert resolve_source(output.directory, output.manifest, acquired, tmp_path,
                              custody=CONFIG, custodian_runner=invoke) == held
        held.write_bytes(b"revision")
        assert resolve_source(output.directory, output.manifest, acquired, tmp_path,
                              custody=CONFIG, custodian_runner=invoke) == source


def test_missing_custodian_and_wrong_candidates_refuse_with_identity_and_attempts(tmp_path):
    source, caller = tmp_path / "source.webm", tmp_path / "caller.webm"
    source.write_bytes(b"original")
    caller.write_bytes(b"other revision")
    with writer(tmp_path / "bundle") as output:
        acquired = acquisition(output, source)
        source.write_bytes(b"revision")
        def missing(*args, **kwargs):
            raise FileNotFoundError("mediahold is not installed")
        with pytest.raises(ProviderFailure) as caught:
            resolve_source(output.directory, output.manifest, acquired, tmp_path, source_path=caller,
                           custody=CONFIG, custodian_runner=missing)
        diagnostic = json.loads(caught.value.problem.message.split(": ", 1)[1])
        assert diagnostic["identity"] == acquired.data["observation"]["content"]
        assert [a["origin"] for a in diagnostic["tried"]] == ["caller", "mediahold", "recorded-local"]
        assert all("actual" in a for a in (diagnostic["tried"][0], diagnostic["tried"][2]))


@pytest.mark.parametrize("changed", [False, True])
def test_reacquisition_pins_recorded_format_and_refuses_url_revision(tmp_path, changed):
    tools = FakeTools(duration=1)
    with writer(tmp_path / "bundle") as output:
        acquire_url("https://www.example.com/watch/example", output, work_directory=tmp_path, runner=tools)
        acquired = next(r for r in records(output) if r.kind == "acquisition")
        tools.argv.clear()
        if changed:
            tools.download_bytes = b"different revision"
        if changed:
            with pytest.raises(ProviderFailure, match="recorded-url"):
                resolve_source(output.directory, output.manifest, acquired, tmp_path, runner=tools)
        else:
            assert resolve_source(output.directory, output.manifest, acquired, tmp_path,
                                  runner=tools).read_bytes() == tools.download_bytes
        assert len(tools.argv) == 1
        assert tools.argv[0][tools.argv[0].index("-f") + 1] == acquired.data["format_id"]
        assert "--dump-single-json" not in tools.argv[0]


@pytest.mark.parametrize("value", [{"retain_source": 1}, {"custodian": "other"},
    {**CONFIG, "root": "relative"}, {**CONFIG, "archive_id": "invalid"}, {"unknown": True}])
def test_invalid_custody_settings(value):
    with pytest.raises(ValueError, match="custody"):
        validate_settings(value)


def test_nonidentical_reencode_refusal_names_recorded_encoder(tmp_path):
    from depose.custody import prepared_input

    source = tmp_path / "source.wav"
    source.write_bytes(b"original")
    tools = FakeTools(duration=1, codec="aac")
    with writer(tmp_path / "bundle") as output:
        acquired = acquire_local(source, output, runner=tools)
        with prepare_audio(acquired, output, work_directory=tmp_path, runner=tools):
            pass
        evidence = records(output)
        preparation = next(r for r in evidence if r.kind == "preparation")
        rendition = next(r for r in evidence if r.kind == "retained-audio")
        work = tmp_path / "reencode"
        work.mkdir()
        def different(argv, **options):
            result = tools(argv, **options)
            if argv[0] == "ffmpeg" and "libopus" in argv:
                Path(argv[-1]).write_bytes(b"different encoder output")
            return result
        with pytest.raises(ProviderFailure, match="Prepared media differs") as caught:
            prepared_input(output.directory, output.manifest, evidence, preparation, work, runner=different)
        diagnostic = json.loads(caught.value.problem.message.split(": ", 1)[1])
        assert diagnostic["encoder"] == rendition.producer.to_dict()
