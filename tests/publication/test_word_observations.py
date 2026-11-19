import json
from pathlib import Path
import pytest
from ai_transcribe.convert import convert, verify_conversion
from ai_transcribe.domain import Processing, TimingOrigin
from ai_transcribe.evidence import read_bytes, verify_bundle
from ai_transcribe.provider import provide
from support.media_stages import FakeTools
from support.provider_list import install_assets
from support.provider_surface import fake_worker
from support.word_observations import scribe_job, bound


@pytest.mark.parametrize("model", ["elevenlabs/scribe-v2", "elevenlabs/scribe-v2-medical"])
def test_scribe_words_carry_attributed_uncalibrated_native_confidence(context, model, capsysbinary):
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
    from ai_transcribe.cli import main
    assert main(["evidence", "view", str(directory)]) == 0
    view = json.loads(capsysbinary.readouterr().out)
    observed = [word["confidence"] for utterance in view["utterances"] for word in utterance["words"]]
    assert [item["value"] for item in observed] == [word["confidence"]["value"] for word in words]
    assert {item["producer"]["model"] for item in observed} == {reported}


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
    request = request.with_values({"features.word_confidence": "require"})
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=1), worker=probability_worker())
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    directory = Path(request["output.bundle_dir"])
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
    source = transcribe(context, tmp_path, worker=probability_worker(" whispr then"), duration=1, values={"features.word_confidence": "require"})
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
    original = provide(request.with_values({"features.word_confidence": "require"}), store=store, policy=policy,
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
