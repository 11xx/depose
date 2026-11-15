from dataclasses import replace

import pytest

from ai_transcribe.convert import convert, verify_conversion
from ai_transcribe.domain import EvidenceRecord, RegionLabel, SampleClock, Status, TimingOrigin
from ai_transcribe.evidence import EvidenceWriter, read_bytes
from support.project import P, end, fixture, projection, segment, start


@pytest.mark.parametrize("format,marker", [("md", "*(lyrics)*"), ("srt", "[lyrics]"), ("vtt", "[lyrics]")])
@pytest.mark.parametrize("share,active,expected", [(.025, True, False), (.499, True, False),
    (.5, True, True), (1., True, True), (1., False, False)])
def test_lyrics_requires_singing_coverage_in_source_time(tmp_path, format, marker, share, active, expected):
    plan, speech_map = fixture(clock=SampleClock(7, .02))
    first = speech_map.regions[0]
    singing = replace(first, end=2 * share, labels=(RegionLabel("singing", P, .9),))
    spoken = replace(first, id=speech_map.regions[1].id, start=singing.end, end=4, labels=(RegionLabel("speech", P, .9),))
    speech_map = replace(speech_map, options={"label_regions": [singing.to_dict(), spoken.to_dict()],
        "active_labels": {str(singing.id): ["singing"] if active else []}})
    chunk = plan.chunks[0]
    projected = projection(plan, speech_map, [start(chunk), segment(chunk, "Example", start=None, end=None), end(chunk)])
    bundle = tmp_path / "bundle"
    with EvidenceWriter(bundle, job_id=projected.header.job_id, producer=P) as writer:
        writer.add_record(EvidenceRecord(speech_map.id, "segmentation", P, {}, Status(),
            data={"speech_map": speech_map.to_dict()}))
        writer.add_record(EvidenceRecord(plan.id, "chunk-plan", P, {}, Status(), data={"plan": plan.to_dict()}))
        writer.add_projection(projected.header, projected.records)
        writer.finish()
    output = tmp_path / f"transcript.{format}"
    descriptor = convert(bundle, format=format, output=output, projection=str(projected.header.id))
    assert (marker in read_bytes(output).decode()) is expected
    assert descriptor.converter.options["lyrics_min_coverage_share"] == .5
    assert verify_conversion(bundle, output) == ()


@pytest.mark.parametrize("bounds,origin", [((None, None), TimingOrigin.UNTIMED), ((3, 3), TimingOrigin.ENGINE)])
def test_untimed_and_zero_duration_passages_have_no_coverage(bounds, origin):
    from ai_transcribe.convert import _lyrics
    from ai_transcribe.project import _Intervals
    plan, speech_map = fixture()
    chunk = plan.chunks[0]
    row = projection(plan, speech_map, [start(chunk), segment(chunk), end(chunk)]).utterances[0]
    assert not _lyrics(replace(row, start=bounds[0], end=bounds[1], timing_origin=origin), _Intervals([(0, 20)]))


def test_overlapping_singing_intervals_are_counted_once():
    from ai_transcribe.convert import _lyrics
    from ai_transcribe.project import _Intervals
    plan, speech_map = fixture()
    chunk = plan.chunks[0]
    row = projection(plan, speech_map, [start(chunk), segment(chunk), end(chunk)]).utterances[0]
    row = replace(row, start=0, end=60)
    assert not _lyrics(row, _Intervals([(0, 20), (0, 20)]))
    assert _lyrics(row, _Intervals([(0, 20), (20, 30)]))
