import json
from dataclasses import replace
import pytest
from ai_transcribe.domain import Sha256, TimingOrigin
from ai_transcribe.evidence import read_bytes, verify_bundle
from support.project import end, fixture, projection, start
from support.provider_surface import summary
from support.word_observations import scribe_job, bound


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


@pytest.mark.parametrize("mode,result_kind", [("require", "partial"), ("optional", "nonempty")])
def test_degraded_timing_yields_no_word_observations(context, mode, result_kind):
    # Rejects confidence taken from words whose timing was refused for a substituted supplier.
    directory, result, _ = scribe_job(context, "elevenlabs/scribe-v2", mode, provider="Another provider")
    header, utterances, sidecar, layer = bound(directory)
    assert utterances and sidecar is None and "word_observations" not in header["options"]
    assert all(not u["words"] for u in utterances)
    assert layer["state"] == "unavailable" and layer["reason"] == "native-word-timing-unavailable"
    assert result.status.result_kind.value == result_kind and verify_bundle(directory) == ()
