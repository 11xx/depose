import json
from dataclasses import replace
from pathlib import Path

import pytest

from ai_transcribe.cloud import HTTPResponse
from ai_transcribe.convert import convert, verify_conversion
from ai_transcribe.domain import Processing, Sha256, TimingOrigin
from ai_transcribe.evidence import read_bytes, verify_bundle
from ai_transcribe.provider import provide
from support.media_stages import FakeTools
from support.project import end, fixture, projection, start
from support.provider_list import install_assets
from support.provider_surface import fake_worker, records, summary
import support

FIXTURES = support.FIXTURES / "cloud"


class Scribe:
    """Serves a retained Scribe qualification response and the generation lookup naming its supplier."""

    def __init__(self, fixture, provider=None):
        self.live = json.loads(read_bytes(FIXTURES / fixture))
        self.provider = provider or self.live["generation"]["provider_name"]

    def __call__(self, payload):
        return HTTPResponse(200, json.dumps(self.live["response"]).encode(), headers={"x-generation-id": "gen-example"})

    def generation(self, identifier, *, timeout):
        return HTTPResponse(200, json.dumps({"data": {"id": identifier, "api_type": "stt",
            "model": self.live["generation"]["model"], "provider_name": self.provider}}).encode())


def scribe_job(context, model, mode="require", provider=None):
    request, policy, store = context
    request = replace(request, engine="openrouter", model=model, features={"word_confidence": mode})
    transport = Scribe(f"{model.split('/')[1]}-qualification-2026-10-10.json", provider)
    result = provide(request, store=store, policy=replace(policy, as_of="2026-10-12"),
                     runner=FakeTools(duration=8), http_transport=transport)
    return Path(request.bundle_dir), result, transport.live


def bound(directory):
    """The projection's header, utterances, word-observation sidecar and word-confidence layer."""
    rows = [json.loads(line) for line in read_bytes(directory / summary(directory)["projection"]["file"]).splitlines()]
    binding = rows[0]["options"].get("word_observations")
    sidecar = json.loads(read_bytes(directory / binding["path"])) if binding else None
    layer = next(r for r in records(directory) if r.kind == "evidence-layers").data["layers"]["word_confidence"]
    return rows[0], [r for r in rows if r["kind"] == "utterance"], sidecar, layer


@pytest.mark.parametrize("model", ["elevenlabs/scribe-v2", "elevenlabs/scribe-v2-medical"])
def test_scribe_words_carry_attributed_uncalibrated_native_confidence(context, model):
    # Rejects a refused request, a dropped confidence, or a value detached from its producer or scale.
    directory, result, live = scribe_job(context, model)
    assert result.status.processing is Processing.SUCCEEDED and result.status.result_kind.value == "nonempty"
    header, utterances, sidecar, layer = bound(directory)
    reported = live["generation"]["model"]
    comparable = f"openrouter:{model}@{reported}"
    assert sidecar["kind"] == "word-observations" and sidecar["data"]["schema"] == "ai-transcribe-word-observations/1"
    assert sidecar["data"]["projection_id"] == header["id"]
    assert sidecar["data"]["producers"][comparable]["route"] == f"openrouter:{model}"
    assert sidecar["data"]["producers"][comparable]["model"] == reported
    words = sidecar["data"]["words"]
    assert [w["confidence"]["value"] for w in words] == [w["confidence"] for w in live["response"]["words"]]
    assert {(w["confidence"]["native_field"], w["confidence"]["scale"], w["confidence"]["calibration"],
             w["confidence"]["comparable_within"]) for w in words} == {
        ("confidence", "provider-0-1", "uncalibrated", comparable)}
    projected = [(u["id"], i) for u in utterances for i, w in enumerate(u["words"])]
    assert [(w["utterance_id"], w["index"]) for w in words] == projected
    assert all(w["timing_origin"] == TimingOrigin.CLOUD_WORD.value for u in utterances for w in u["words"])
    assert "confidence" not in json.dumps(utterances)
    assert layer["state"] == "available" and layer["requested"] == "require" and layer["scope"] == "word"
    assert layer["suppliers"] == [{"path": header["options"]["word_observations"]["path"]}]
    assert verify_bundle(directory) == ()


def probability_worker(text=" Example"):
    """Synthetic faster-whisper rows whose native words carry the engine's probability."""
    def worker(request_path, output_path, **options):
        status = fake_worker(request_path, output_path, text=text, **options)
        rows = [json.loads(line) for line in read_bytes(output_path).splitlines()]
        for row in rows:
            if row["record"] == "segment":
                row["native"]["words"][0]["probability"] = .875
        output_path.write_bytes(b"".join(json.dumps(row).encode() + b"\n" for row in rows))
        return status
    return worker


def test_faster_whisper_rows_carry_engine_probability(context, tmp_path):
    # Rejects local word probability that is dropped, relabelled as provider confidence or left unattributed.
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    request = replace(request, features={"word_confidence": "require"})
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=1), worker=probability_worker())
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    directory = Path(request.bundle_dir)
    header, utterances, sidecar, layer = bound(directory)
    route = header["options"]["route"]
    assert route.startswith("local:faster-whisper:cpu:")
    [word] = sidecar["data"]["words"]
    [(comparable, producer)] = sidecar["data"]["producers"].items()
    assert producer["route"] == route and comparable == f"{route}@{producer['model']}"
    assert word == {"utterance_id": utterances[0]["id"], "index": 0, "confidence": {
        "native_field": "probability", "value": .875, "scale": "engine-probability",
        "calibration": "uncalibrated", "comparable_within": comparable}}
    assert layer["state"] == "available"
    assert verify_bundle(directory) == ()


@pytest.mark.parametrize("mode,result_kind", [("require", "partial"), ("optional", "nonempty")])
def test_degraded_timing_yields_no_word_observations(context, mode, result_kind):
    # Rejects confidence taken from words whose timing was refused for a substituted supplier.
    directory, result, _ = scribe_job(context, "elevenlabs/scribe-v2", mode, provider="Another provider")
    header, utterances, sidecar, layer = bound(directory)
    assert utterances and sidecar is None and "word_observations" not in header["options"]
    assert all(not u["words"] for u in utterances)
    assert layer["state"] == "unavailable" and layer["reason"] == "native-word-timing-unavailable"
    assert result.status.result_kind.value == result_kind and verify_bundle(directory) == ()


def test_aligned_words_never_inherit_asr_confidence():
    # Rejects a native field carried onto words whose timing another producer supplied.
    plan, speech_map = fixture()
    interval = plan.chunks[0]
    words = [{"word": "Hello", "start": .1, "end": .4, "probability": .5},
             {"word": "lake", "start": .5, "end": .9, "probability": .25}]
    native = projection(plan, speech_map, [start(interval), {"record": "segment", "chunk": {"id": interval.id},
        "native": {"text": "Hello lake", "start": .1, "end": .9, "words": words}}, end(interval)])
    aligned = projection(plan, speech_map, [start(interval), {"record": "segment", "chunk": {"id": interval.id},
        "native": {"text": "Hello lake", "start": None, "end": None, "words": words, "timing_origin": "aligned"}},
        end(interval)])
    assert [item[1:] for item in native.word_confidence] == [
        (0, interval.id, "probability", .5), (1, interval.id, "probability", .25)]
    assert aligned.utterances[0].words[0].timing_origin is TimingOrigin.ALIGNED and aligned.word_confidence == ()


def inventory(directory, path, body):
    """Write a retained artifact and keep the manifest inventory consistent with it."""
    from ai_transcribe.domain import EvidenceManifest
    (directory / path).write_bytes(body)
    manifest = EvidenceManifest.from_bytes(read_bytes(directory / "manifest.json"))
    folder = path.split("/")[0]
    (directory / "manifest.json").write_bytes(replace(manifest, **{folder: tuple(
        replace(a, sha256=Sha256.of(body), bytes=len(body)) if a.path == path else a
        for a in getattr(manifest, folder))}).to_bytes())


@pytest.mark.parametrize("change,rebound,reason", [
    (lambda data: data["words"][0]["confidence"].update(value=.5), False, "differ from their binding"),
    (lambda data: data["words"][0]["confidence"].update(value=1.5), True, "native value"),
    (lambda data: data["words"][0]["confidence"].update(scale="engine-probability"), True, "native value"),
    (lambda data: data["words"][0].update(index=99), True, "no distinct projected word"),
    (lambda data: data["words"].append(data["words"][0]), True, "no distinct projected word"),
    (lambda data: data.update(projection_id="prj_" + "0" * 26), True, "identity or digest"),
])
def test_binding_refuses_tampering(context, change, rebound, reason):
    # Rejects a sidecar edited after publication, or rebound to words or a projection it does not describe.
    from ai_transcribe.domain import json_bytes
    directory, _, _ = scribe_job(context, "elevenlabs/scribe-v2")
    header, _, sidecar, _ = bound(directory)
    change(sidecar["data"])
    path = header["options"]["word_observations"]["path"]
    body = (json.dumps(sidecar) + "\n").encode()
    inventory(directory, path, body)
    if rebound:
        header["options"]["word_observations"].update(bytes=len(body), sha256=str(Sha256.of(body)),
                                                      data_sha256=str(Sha256.of(json_bytes(sidecar["data"]))))
        projection_path = summary(directory)["projection"]["file"]
        lines = read_bytes(directory / projection_path).splitlines()
        inventory(directory, projection_path, b"\n".join([json.dumps(header).encode(), *lines[1:]]) + b"\n")
    problems = [p for p in verify_bundle(directory) if p.field.endswith("header.word_observations")]
    assert problems and reason in problems[0].message


def test_converters_are_unchanged(context, tmp_path):
    # Rejects a converter that renders, reorders or versions output differently because confidence is bound.
    directory, _, _ = scribe_job(context, "elevenlabs/scribe-v2")
    header, _, _, _ = bound(directory)
    for format, name, version in (("md", "transcript.md", "9"), ("srt", "transcript.srt", "9"),
                                  ("segments-jsonl", "segments.jsonl", "7")):
        output = tmp_path / name
        descriptor = convert(directory, projection=header["id"], format=format, output=output)
        assert descriptor.converter.version == version
        assert verify_conversion(directory, output) == ()
        assert b"confidence" not in read_bytes(output) and b"word_observations" not in read_bytes(output)


def test_corrected_projection_carries_no_word_observations(context, tmp_path):
    # Rejects confidence carried onto corrected words, which their producer never scored.
    from ai_transcribe.convert import read_projection
    from ai_transcribe.correct import correct
    from support.correct import RULE, contribution, rules, transcribe
    source = transcribe(context, tmp_path, worker=probability_worker(" whispr then"), duration=1,
                        features={"word_confidence": "require"})
    destination = Path(correct(source, rules(RULE), store=context[2]).data["bundle_dir"])
    assert verify_bundle(destination) == ()
    selected = contribution(destination)
    assert "word_observations" in read_projection(destination, selected.data["projection"]["id"])[0].options
    corrected = read_projection(destination, selected.data["correction"]["projection"]["id"])[0]
    assert "word_observations" not in corrected.options


def test_enriched_projection_carries_no_word_observations(context, tmp_path, monkeypatch):
    # Rejects a merged projection that carries the source projection's binding, which names another projection.
    from types import SimpleNamespace
    from ai_transcribe.convert import read_projection
    from ai_transcribe.local import worker as whisper_worker
    from ai_transcribe.local.models import verify_model
    from ai_transcribe.provider import enrich
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    original = provide(replace(request, features={"word_confidence": "require"}), store=store, policy=policy,
                       runner=FakeTools(duration=3), worker=probability_worker())

    class Model:
        def __init__(self, *args, **kwargs):
            self.model = SimpleNamespace(device="cpu", compute_type="int8")
            self.feature_extractor = SimpleNamespace(sampling_rate=16000)

        def detect_language(self, *, audio, **kwargs):
            return "pt", .8, [("pt", .8), ("en", .2)]

    monkeypatch.setattr(whisper_worker, "load_engine", lambda: SimpleNamespace(WhisperModel=Model))

    def worker(request_path, output_path, **options):
        assets = verify_model(options["model_digest"], paths=policy.paths)
        (tmp_path / "lid-cache").mkdir()
        return whisper_worker.run_worker(request_path, output_path, model_path=Path(assets["path"]),
            model_manifest_digest=options["model_digest"], hub_cache=tmp_path / "lid-cache", device="cpu",
            compute_type="int8")

    result = enrich(original.job_id, identify_language=True, profile="cpu", store=store, policy=policy,
                    runner=FakeTools(duration=3), worker=worker)
    destination = Path(result.data["bundle_dir"])
    assert result.status.processing is Processing.SUCCEEDED and verify_bundle(destination) == ()
    merged = read_projection(destination)[0]
    source = json.loads(read_bytes(destination / merged.options["source_projection"]["path"]).splitlines()[0])
    assert "word_observations" in source["options"] and str(merged.id) != source["id"]
    assert "word_observations" not in merged.options
