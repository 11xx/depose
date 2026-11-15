import json
from dataclasses import replace
from pathlib import Path
import pytest
from ai_transcribe.evidence import read_bytes
from support.catalog import OPENROUTER_MAI_2
from ai_transcribe.cloud import HTTPResponse, OpenRouterEngine
from ai_transcribe.cloud_turns import DEFAULTS
from ai_transcribe.domain import Classification, Processing
from ai_transcribe.evidence import verify_bundle
from ai_transcribe.provider import run
from ai_transcribe.settings import settings_path
from support.media_stages import FakeTools
from support.project import end, fixture, projection, start
from support.provider_surface import records
from support.cloud_turns import FIXTURES, response


def speech_windows():
    plan, speech_map = fixture([Classification.SPEECH, Classification.SPEECH])
    regions = tuple(replace(r, start=i * 20, end=(i + 1) * 20) for i, r in enumerate(speech_map.regions))
    speech_map = replace(speech_map, duration=40, regions=regions)
    chunks = tuple(replace(c, core_start=i * 20, core_end=(i + 1) * 20,
                           input_start=max(0, i * 20 - 1), input_end=min(40, (i + 1) * 20 + 1))
                   for i, c in enumerate(plan.chunks))
    return replace(plan, samples=4000, chunks=chunks), speech_map


def cloud_rows(interval, raw):
    native = OpenRouterEngine(None).native(OPENROUTER_MAI_2, raw, interval, {})
    return [start(interval), *[{"record": "segment", "chunk": {"id": interval.id}, "native": n}
                              for n in native], end(interval)]


def test_alignment_merge_preserves_restored_regrouped_window_order():
    from ai_transcribe.project import merge_timing

    plan, speech_map = speech_windows()
    left, right = plan.chunks
    rows = [*cloud_rows(left, {"text": "Previous window."}), *cloud_rows(right, response())]
    source = projection(plan, speech_map, rows)
    raw = projection(plan, speech_map, rows, text_ownership=False)
    aligned = {"record": "segment", "chunk": {"id": left.id}, "native": {
        "text": "Previous window.", "words": [{"word": "Previous", "start": 19.5, "end": 19.6},
                                               {"word": "window.", "start": 19.6, "end": 19.7}],
        "timing_origin": "aligned", "word_joiner": " "}}
    candidate = projection(plan, speech_map, [start(left), aligned, end(left), *rows[3:]], text_ownership=False)
    merged = merge_timing(source, candidate, raw_source=raw, plan=plan, aligned_windows=(left.id,))
    assert [u.text for u in merged.utterances] == [u.text for u in source.utterances]
    assert merged.utterances[0].timing_origin.value == "aligned"
    assert all((u.start, u.end) == (25, 45) for u in merged.utterances[1:])


def test_unqualified_regrouping_spans_cannot_create_vocal_gaps_or_overlap_reviews():
    plan, speech_map = speech_windows()
    raw = response()
    raw["segments"] = raw["segments"][:9]
    rows = [row for interval in plan.chunks for row in cloud_rows(interval, raw)]
    result = projection(plan, speech_map, rows)
    assert len(result.utterances) == 4
    assert [(u.start, u.end) for u in result.utterances] == [(5, 25), (5, 25), (25, 45), (25, 45)]
    assert result.coverage == ()
    assert not any(f.reason.startswith(("empty-output-in-vocal-region", "unresolved-overlap")) for f in result.flags)
    units = result.header.options["source_units"]
    assert all("provider_span_input_seconds" in units[str(u.id)] for u in result.utterances)


def test_resumed_legacy_submission_omits_diarization_and_marks_frozen_compatibility(context):
    request, policy, store = context
    legacy = replace(request, engine="openrouter", model=OPENROUTER_MAI_2.model).to_dict()
    legacy.pop("cloud_text")
    legacy.pop("cloud_text_frozen")
    submitted = store.submit(legacy)
    path = settings_path()
    path.parent.mkdir(parents=True)
    path.write_text("[cloud]\nmai_diarization = true\nregroup_max_gap_seconds = 8.0\n")
    calls = []
    def transport(payload):
        calls.append(json.loads(payload.body))
        return HTTPResponse(200, read_bytes(FIXTURES / "alternating-lines.json"))
    result = run(submitted.job_id, store=store, policy=policy, runner=FakeTools(duration=20), http_transport=transport)
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    assert calls[0]["provider"]["options"] == {"azure": {}}
    snapshot = store.job_status(submitted.job_id)
    assert snapshot.submission.request == legacy
    effective = snapshot.attempts[0].request
    assert effective["cloud_text"] == {**DEFAULTS, "mai_diarization": False}
    assert effective["cloud_text_frozen"] and effective["cloud_text_legacy"]
    directory = Path(request.bundle_dir)
    retained = next(r for r in records(directory) if r.kind == "cloud-request")
    assert retained.data["cloud_text_legacy"] is True
    assert retained.data["timing"]["provider_options"] == {"azure": {}}
    assert run(submitted.job_id, store=store, policy=policy,
               http_transport=lambda r: pytest.fail("resumed completed job dispatched")) == result
    assert verify_bundle(directory) == ()
