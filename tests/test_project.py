from dataclasses import replace

import pytest

from depose.domain import (Classification, CoverageState, IdKind, OpaqueId, ProviderFailure, Reference, RegionLabel,
    ReviewFlag, SampleClock, Selection, TimingOrigin)
from depose.project import ReviewPolicy, read_worker_output
from support.project import P, fixture, start, segment, end, projection


def conflict(kind, label, first, last):
    return {"kind": kind, "label": label, "span": {"start": first, "end": last},
            "observations": [{"pass_id": "example-energy", "label": "silence", "state": "present", "score": None},
                             {"pass_id": "example-aed", "label": label, "state": "present", "score": None}]
            if kind == "silence-vs-learned" else [
                {"pass_id": "example-aed", "label": label, "state": "present", "score": None},
                {"pass_id": "example-check", "label": label, "state": "absent", "score": None}]}


@pytest.mark.parametrize("label,duration", [("speech", 22), ("singing", 22), ("music", 43)])
def test_short_energy_conflicts_retain_evidence_without_text_or_coverage_reviews(label, duration):
    plan, speech_map = fixture([Classification.SPEECH])
    evidence = [conflict("silence-vs-learned", label, 25, 25 + duration)]
    speech_map = replace(speech_map, options={"disagreements": evidence})
    chunk = plan.chunks[0]
    result = projection(plan, speech_map, [start(chunk), segment(chunk), end(chunk)])
    assert len(result.utterances) == 1 and result.utterances[0].text == " Example"
    assert result.coverage
    assert not any(f.reason.startswith("region-conflict:") for f in result.flags)
    assert speech_map.options["disagreements"] == evidence
    assert any(f.reason.startswith("empty-output-in-vocal-region:") for f in result.flags)


@pytest.mark.parametrize("duration,threshold,expected", [(99, 1., False), (100, 1., True),
                                                       (100, 1.01, False), (50, .5, True)])
def test_energy_conflict_duration_uses_reference_seconds_and_inclusive_cutoff(duration, threshold, expected):
    plan, speech_map = fixture([Classification.SPEECH], clock=SampleClock(-3, .02))
    speech_map = replace(speech_map, options={"disagreements": [
        conflict("silence-vs-learned", "speech", 0, duration)]})
    chunk = plan.chunks[0]
    try:
        result = projection(plan, speech_map, [start(chunk), segment(chunk, start=.125, end=.375), end(chunk)],
                            review=ReviewPolicy(region_conflict_min_seconds=threshold))
    except (IndexError, ValueError) as error:
        pytest.fail(f"Qualified conflict spans lost their original review subject: {error}")
    flags = [f for f in result.flags if f.reason.startswith("region-conflict:")]
    assert bool(flags) is expected
    if expected:
        assert {f.utterance_id for f in flags if f.utterance_id} == {result.utterances[0].id}
        assert result.coverage[0].id in {f.coverage_id for f in flags if f.coverage_id}
        assert result.coverage[0].end - result.coverage[0].start < threshold
    assert result.header.options["review"]["region_conflict_min_seconds"] == threshold


@pytest.mark.parametrize("label", ["speech", "singing", "music"])
def test_presence_conflict_reviews_even_a_short_span(label):
    plan, speech_map = fixture([Classification.UNCLASSIFIED])
    speech_map = replace(speech_map, options={"disagreements": [conflict("presence", label, 25, 26)]})
    chunk = plan.chunks[0]
    result = projection(plan, speech_map, [start(chunk), segment(chunk), end(chunk)])
    flags = [f for f in result.flags if f.reason.startswith("region-conflict:")]
    assert len(flags) == 1 and flags[0].utterance_id == result.utterances[0].id
    assert f"presence for {label}" in flags[0].reason


def test_short_music_conflict_keeps_non_vocal_text_review():
    plan, speech_map = fixture([Classification.NON_SPEECH])
    speech_map = replace(speech_map, options={"disagreements": [
        conflict("silence-vs-learned", "music", 25, 68)]})
    chunk = plan.chunks[0]
    result = projection(plan, speech_map, [start(chunk), segment(chunk), end(chunk)])
    assert [f.reason.partition(":")[0] for f in result.flags] == ["text-in-non-vocal-region"]
    assert result.flags[0].utterance_id == result.utterances[0].id


def test_conflict_index_retains_later_long_spans_and_half_open_boundaries():
    plan, speech_map = fixture([Classification.UNCLASSIFIED])
    speech_map = replace(speech_map, options={"disagreements": [
        conflict("silence-vs-learned", "speech", 0, 10),
        conflict("silence-vs-learned", "speech", 100, 200)]})
    chunk = plan.chunks[0]
    rows = [start(chunk), segment(chunk, "before", start=.5, end=1.),
            segment(chunk, "inside", start=1., end=1.5), segment(chunk, "point", start=1., end=1.),
            segment(chunk, "after", start=2., end=2.), end(chunk)]
    try:
        result = projection(plan, speech_map, rows)
    except (IndexError, ValueError) as error:
        pytest.fail(f"Qualified conflict spans lost their original review subject: {error}")
    reviewed = {f.utterance_id for f in result.flags if f.reason.startswith("region-conflict:")}
    assert [u.text for u in result.utterances if u.id in reviewed] == ["inside", "point"]


@pytest.mark.parametrize("threshold", [0, -1, float("inf"), float("nan")])
def test_region_conflict_duration_threshold_must_be_positive_and_finite(threshold):
    with pytest.raises(ValueError, match="invalid review thresholds"):
        ReviewPolicy(region_conflict_min_seconds=threshold)


def test_legacy_review_policy_defaults_the_region_conflict_threshold():
    value = ReviewPolicy().to_dict()
    del value["region_conflict_min_seconds"]
    assert ReviewPolicy.from_dict(value).region_conflict_min_seconds == 1.


def test_lift_once_and_boundary_midpoint_ownership():
    plan, speech_map = fixture(clock=SampleClock(-2, .02))
    a, b = plan.chunks
    words_a = [{"word": " left", "start": 1.5, "end": 2.0},
               {"word": " boundary", "start": 1.9, "end": 2.1}]
    words_b = [{"word": " boundary", "start": .9, "end": 1.1},
               {"word": " right", "start": 1.5, "end": 1.5}]
    result = projection(plan, speech_map, [start(a), segment(a, words=words_a), end(a),
                                         start(b), segment(b, words=words_b), end(b)])
    assert [u.text for u in result.utterances] == [" left", " Example"]
    assert [w.text for u in result.utterances for w in u.words] == [" left", " boundary", " right"]
    assert result.utterances[1].words[0].start == pytest.approx(1.8)
    assert result.utterances[1].words[1].start == result.utterances[1].words[1].end == 3
    assert result.utterances[0].labels == speech_map.regions[0].labels
    assert not any(f.reason.startswith(("unresolved-overlap:", "alignment-unmatched-unit:")) for f in result.flags)


def test_aligned_intervals_use_sample_clock_and_preserve_null_units():
    plan, speech_map = fixture(clock=SampleClock(-2, .02))
    chunk = plan.chunks[1]
    row = segment(chunk, " example missing", words=[
        {"word": "example", "start": 1.1, "end": 1.4},
        {"word": "missing", "start": None, "end": None}], timing_origin="aligned")
    result = projection(plan, speech_map, [start(chunk), row, end(chunk)])
    utterance = result.utterances[0]
    assert utterance.text == " example missing"
    assert utterance.timing_origin is TimingOrigin.ALIGNED
    assert utterance.words[0].start == pytest.approx(2.2)
    assert utterance.words[0].end == pytest.approx(2.8)
    assert utterance.words[1].timing_origin is TimingOrigin.UNTIMED
    assert utterance.words[1].start is None
    assert any(flag.reason.startswith("alignment-unmatched-unit") for flag in result.flags)


def test_segment_only_overlap_is_retained_and_flagged():
    plan, speech_map = fixture()
    a, b = plan.chunks
    row = segment(b, " repeated")
    row["native"].update(start=0, end=2)
    result = projection(plan, speech_map, [start(a), segment(a, " repeated"), end(a),
                                         start(b), row, end(b)])
    assert [u.text for u in result.utterances] == [" repeated", " repeated"]
    assert any(f.reason.startswith("unresolved-overlap") for f in result.flags)


def test_all_five_coverage_states_and_full_duration():
    plan, speech_map = fixture([Classification.NON_SPEECH, Classification.UNKNOWN,
        Classification.SPEECH, Classification.SPEECH, Classification.SPEECH],
        [Selection.NOT_SELECTED, Selection.UNKNOWN, Selection.SELECTED,
         Selection.SELECTED, Selection.SELECTED])
    a, b, _ = plan.chunks
    result = projection(plan, speech_map, [start(a), end(a), start(b), segment(b, start=1.25, end=1.75), end(b, "partial")])
    assert [r.state for r in result.coverage] == [
        CoverageState.NOT_SELECTED, CoverageState.CLASSIFICATION_UNKNOWN,
        CoverageState.TRANSCRIBED_EMPTY, CoverageState.FAILED, CoverageState.NOT_ATTEMPTED]
    assert [(r.start, r.end) for r in result.coverage] == [(5 + i * 2, 7 + i * 2) for i in range(5)]
    assert len(result.utterances) == 1


def test_completed_speech_gaps_and_negative_source_time():
    plan, speech_map = fixture([Classification.SPEECH], clock=SampleClock(-2, .01))
    a = plan.chunks[0]
    result = projection(plan, speech_map, [start(a), segment(a), end(a)])
    assert (result.utterances[0].start, result.utterances[0].end) == (-1.75, -1.25)
    assert [(c.start, c.end) for c in result.coverage] == [(-2, -1.75), (-1.25, 0)]


@pytest.mark.parametrize("owner", [0, 1])
@pytest.mark.parametrize("empty_neighbour", [False, True])
def test_empty_coverage_excludes_neighbouring_owned_word(owner, empty_neighbour):
    from copy import deepcopy

    plan, speech_map = fixture([Classification.SPEECH] * 2, clock=SampleClock(-3, .02))
    rows = []
    for index, chunk in enumerate(plan.chunks):
        rows.append(start(chunk))
        if index == owner:
            bounds = (1.8, 2.08) if owner == 0 else (.92, 1.2)
            rows.append(segment(chunk, " boundary", words=[
                {"word": " boundary", "start": bounds[0], "end": bounds[1]}],
                no_speech_prob=.9, avg_logprob=-2))
        elif not empty_neighbour:
            bounds = (1.5, 1.75) if owner == 0 else (.25, .5)
            rows.append(segment(chunk, " neighbour", start=bounds[0], end=bounds[1]))
        rows.append(end(chunk))
    before = deepcopy(rows), plan.to_dict(), speech_map.to_dict()
    result = projection(plan, speech_map, rows)
    word, = [w for u in result.utterances for w in u.words]
    assert word.text == " boundary" and word.timing_origin is TimingOrigin.ENGINE
    assert (word.start, word.end) == pytest.approx((.6, 1.16) if owner == 0 else (.84, 1.4))
    assert result.header.options["source_units"][str(next(u.id for u in result.utterances if u.words))]["window"] == plan.chunks[owner].id
    assert result.coverage
    assert all(c.end <= word.start or c.start >= word.end for c in result.coverage
               if c.state is CoverageState.TRANSCRIBED_EMPTY)
    neighbour = min((c for c in result.coverage if c.start >= 1), key=lambda c: c.start) if owner == 0 else max(
        (c for c in result.coverage if c.end <= 1), key=lambda c: c.end)
    assert (neighbour.start if owner == 0 else neighbour.end) == pytest.approx(word.end if owner == 0 else word.start)
    assert any(f.reason.startswith("no-speech-low-logprob:") for f in result.flags)
    assert all(u.labels == speech_map.regions[0].labels for u in result.utterances)
    assert (rows, plan.to_dict(), speech_map.to_dict()) == before


@pytest.mark.parametrize("duration,expected", [(.49, False), (.5, True), (.51, True)])
@pytest.mark.parametrize("empty_segment", [False, True])
def test_omission_review_minimum_keeps_short_coverage_and_reference_clock(duration, expected, empty_segment):
    plan, speech_map = fixture([Classification.SPEECH], clock=SampleClock(-3, .02))
    chunk = plan.chunks[0]
    rows = [start(chunk)]
    if empty_segment:
        rows.append(segment(chunk, "", start=0, end=duration))
    rows.extend([segment(chunk, " retained", start=duration, end=2), end(chunk)])
    result = projection(plan, speech_map, rows)
    reviews = [f for f in result.flags if f.reason.startswith("empty-output-in-vocal-region:")]
    assert bool(reviews) is expected
    assert result.header.options["review"]["omission_min_seconds"] == .5
    if not empty_segment:
        gap, = result.coverage
        assert (gap.start, gap.end) == pytest.approx((-3, -3 + duration * 2))
        if expected:
            assert reviews[0].coverage_id == gap.id
    assert [u.text for u in result.utterances] == (["", " retained"] if empty_segment else [" retained"])


@pytest.mark.parametrize("duration,expected", [(.49, False), (.5, True), (.51, True)])
def test_omission_threshold_uses_vocal_intersection_instead_of_whole_gap(duration, expected):
    plan, speech_map = fixture([Classification.SPEECH])
    region, = speech_map.regions
    labelled = (replace(region, end=duration), replace(region, id=OpaqueId.mint(IdKind.RECORD),
                start=duration, classification=Classification.NON_SPEECH))
    speech_map = replace(speech_map, options={"label_regions": [r.to_dict() for r in labelled]})
    chunk = plan.chunks[0]
    result = projection(plan, speech_map, [start(chunk), end(chunk)])
    assert [(c.start, c.end) for c in result.coverage] == [(5, 7)]
    assert bool([f for f in result.flags if f.reason.startswith("empty-output-in-vocal-region:")]) is expected


def test_separate_short_vocal_intersections_do_not_add_up_to_a_material_omission():
    plan, speech_map = fixture([Classification.SPEECH])
    region, = speech_map.regions
    labelled = tuple(replace(region, id=OpaqueId.mint(IdKind.RECORD), start=start, end=end,
                            classification=classification) for start, end, classification in (
        (0, .3, Classification.SPEECH), (.3, .7, Classification.NON_SPEECH),
        (.7, 1, Classification.SPEECH), (1, 2, Classification.NON_SPEECH)))
    speech_map = replace(speech_map, options={"label_regions": [r.to_dict() for r in labelled]})
    chunk = plan.chunks[0]
    result = projection(plan, speech_map, [start(chunk), end(chunk)])
    assert len(result.coverage) == 1
    assert not any(f.reason.startswith("empty-output-in-vocal-region:") for f in result.flags)


@pytest.mark.parametrize("threshold", [0, -1, float("inf"), float("nan")])
def test_omission_duration_threshold_must_be_positive_and_finite(threshold):
    with pytest.raises(ValueError, match="invalid review thresholds"):
        ReviewPolicy(omission_min_seconds=threshold)


def test_legacy_review_policy_defaults_the_omission_threshold():
    value = ReviewPolicy().to_dict()
    value.pop("omission_min_seconds", None)
    assert ReviewPolicy.from_dict(value).omission_min_seconds == .5


@pytest.mark.parametrize("duration,threshold,expected", [(.49, .4, True), (.51, .6, False)])
def test_omission_threshold_is_configurable_without_removing_coverage(duration, threshold, expected):
    plan, speech_map = fixture([Classification.SPEECH])
    chunk = plan.chunks[0]
    result = projection(plan, speech_map, [start(chunk), segment(chunk, start=duration, end=2), end(chunk)],
                        review=ReviewPolicy(omission_min_seconds=threshold))
    assert len(result.coverage) == 1
    assert bool([f for f in result.flags if f.reason.startswith("empty-output-in-vocal-region:")]) is expected
    assert result.header.options["review"]["omission_min_seconds"] == threshold


@pytest.mark.parametrize("duration,expected", [(.49, False), (.5, True), (.51, True)])
def test_material_omission_across_chunk_boundary_reviews_both_fragments(duration, expected):
    plan, speech_map = fixture([Classification.SPEECH] * 2)
    a, b = plan.chunks
    half = duration / 2
    result = projection(plan, speech_map, [start(a), segment(a, " before", start=0, end=2 - half), end(a),
        start(b), segment(b, " after", start=1 + half, end=3), end(b)])
    assert len(result.coverage) == 2
    assert sum(c.end - c.start for c in result.coverage) == pytest.approx(duration)
    reviewed = {f.coverage_id for f in result.flags if f.reason.startswith("empty-output-in-vocal-region:")}
    assert reviewed == ({c.id for c in result.coverage} if expected else set())


def test_timing_merge_clips_empty_coverage_and_rebinds_its_review():
    from depose.project import merge_timing

    plan, speech_map = fixture([Classification.SPEECH] * 2)
    a, b = plan.chunks
    rows = [start(a), end(a), start(b), segment(b, " boundary", start=None, end=None), end(b)]
    source = projection(plan, speech_map, rows)
    before = tuple(r.to_dict() for r in source.records)
    candidate = projection(plan, speech_map, [start(a), end(a), start(b), segment(b, " boundary",
        words=[{"word": " boundary", "start": .92, "end": 1.2}], timing_origin="aligned"), end(b)])
    merged = merge_timing(source, candidate, raw_source=source, plan=plan)
    word, = merged.utterances[0].words
    gap, = merged.coverage
    assert gap.start == 5 and gap.end == word.start == pytest.approx(6.92)
    flag, = [f for f in merged.flags if f.reason.startswith("empty-output-in-vocal-region:")]
    original_flag, = [f for f in source.flags if f.coverage_id is not None]
    assert flag.coverage_id == gap.id
    assert (flag.producer, flag.references) == (original_flag.producer, original_flag.references)
    assert tuple(r.to_dict() for r in source.records) == before


def test_timing_merge_retains_a_subthreshold_gap_without_an_omission_alarm():
    from depose.project import merge_timing

    plan, speech_map = fixture([Classification.SPEECH] * 2)
    a, b = plan.chunks
    left = [start(a), segment(a, " before", start=0, end=1.4), end(a)]
    source = projection(plan, speech_map, [*left, start(b), segment(b, " boundary", start=None, end=None), end(b)])
    candidate = projection(plan, speech_map, [*left, start(b), segment(b, " boundary",
        words=[{"word": " boundary", "start": .51, "end": 1.5}], timing_origin="aligned"), end(b)])
    assert any(f.reason.startswith("empty-output-in-vocal-region:") for f in source.flags)
    for supplied, selected, flagged in (
        (candidate, None, False),
        (replace(candidate, omission_min_source_seconds=None), None, True),
        (replace(candidate, omission_min_source_seconds=0), plan, False),
    ):
        try:
            merged = merge_timing(source, supplied, raw_source=source, plan=selected)
        except (AttributeError, TypeError, ValueError) as error:
            pytest.fail(f"A retained gap lost its qualified omission rule: {error}")
        gap, = merged.coverage
        assert (gap.start, gap.end) == pytest.approx((6.4, 6.51))
        assert any(f.reason.startswith("empty-output-in-vocal-region:") for f in merged.flags) is flagged


def test_timing_merge_drops_omission_review_when_retained_words_cover_the_vocals():
    from depose.project import merge_timing

    plan, speech_map = fixture([Classification.SPEECH] * 2)
    template = speech_map.regions[0]
    labelled = tuple(replace(template, id=OpaqueId.mint(IdKind.RECORD), start=start, end=end,
                            classification=classification) for start, end, classification in (
        (0, 1.4, Classification.NON_SPEECH), (1.4, 2, Classification.SPEECH),
        (2, 4, Classification.NON_SPEECH)))
    speech_map = replace(speech_map, options={"label_regions": [r.to_dict() for r in labelled]})
    a, b = plan.chunks
    source = projection(plan, speech_map, [start(a), end(a), start(b),
        segment(b, " boundary", start=None, end=None), end(b)])
    candidate = projection(plan, speech_map, [start(a), end(a), start(b), segment(b, " boundary",
        words=[{"word": " boundary", "start": 0, "end": 2}], timing_origin="aligned"), end(b)])
    assert any(f.reason.startswith("empty-output-in-vocal-region:") for f in source.flags)
    merged = merge_timing(source, candidate, raw_source=source, plan=plan)
    assert [(c.start, c.end) for c in merged.coverage] == [(5, 6)]
    assert not any(f.reason.startswith("empty-output-in-vocal-region:") for f in merged.flags)


def test_timing_merge_drops_conflict_review_when_retained_words_remove_the_conflict():
    """A clipped empty span keeps no detector-conflict review once the conflict lies outside it."""
    from depose.project import merge_timing

    plan, speech_map = fixture([Classification.SPEECH] * 2)
    speech_map = replace(speech_map, options={"disagreements": [conflict("presence", "speech", 150, 200)]})
    a, b = plan.chunks
    source = projection(plan, speech_map, [start(a), end(a), start(b),
        segment(b, " boundary", start=None, end=None), end(b)])
    candidate = projection(plan, speech_map, [start(a), end(a), start(b), segment(b, " boundary",
        words=[{"word": " boundary", "start": 0, "end": 2}], timing_origin="aligned"), end(b)])
    assert any(f.coverage_id and f.reason.startswith("region-conflict:") for f in source.flags)
    merged = merge_timing(source, candidate, raw_source=source, plan=plan)
    assert [(c.start, c.end) for c in merged.coverage] == [(5, 6)]
    assert not any(f.coverage_id and f.reason.startswith("region-conflict:") for f in merged.flags)


def test_timing_merge_rebinds_each_conflict_review_only_to_fragments_within_its_span():
    """Each conflict review follows only the fragments its own disagreement span intersects."""
    from depose.project import merge_timing

    plan, speech_map = fixture([Classification.SPEECH] * 2)
    speech_map = replace(speech_map, options={"disagreements": [
        conflict("presence", "singing", 80, 90), conflict("presence", "speech", 150, 200)]})
    a, b = plan.chunks
    source = projection(plan, speech_map, [start(a), segment(a, " boundary"), end(a), start(b), end(b)])
    before = tuple(r.to_dict() for r in source.records)
    candidate = projection(plan, speech_map, [start(a), segment(a, " boundary",
        words=[{"word": " boundary", "start": 1, "end": 1.2}], timing_origin="aligned"), end(a), start(b), end(b)])
    original = {f.reason: f for f in source.flags if f.coverage_id and f.reason.startswith("region-conflict:")}
    assert len(original) == 2 and len({f.coverage_id for f in original.values()}) == 1
    merged = merge_timing(source, candidate, raw_source=source, plan=plan)
    spans = {c.id: (c.start, c.end) for c in merged.coverage}
    reviews = [f for f in merged.flags if f.coverage_id and f.reason.startswith("region-conflict:")]
    assert sorted((spans[f.coverage_id], f.reason.split(";")[0]) for f in reviews) == [
        (pytest.approx((5.75, 6)), "region-conflict: presence for singing"),
        (pytest.approx((6.2, 7)), "region-conflict: presence for speech")]
    for review in reviews:
        assert (review.producer, review.references) == (original[review.reason].producer,
                                                        original[review.reason].references)
    assert tuple(r.to_dict() for r in source.records) == before


def test_flags_are_attributed_and_do_not_delete_text():
    plan, speech_map = fixture()
    a = plan.chunks[0]
    texts = [" THANK you for watching! ", "Please subscribe to this example.", "again again again"]
    result = projection(plan, speech_map, [start(a), *[segment(a, text, no_speech_prob=.9,
        avg_logprob=-2) for text in texts], end(a)])
    assert [u.text for u in result.utterances] == texts
    reasons = [f.reason.split(":")[0] for f in result.flags]
    assert reasons.count("marker-phrase") == 1
    assert reasons.count("no-speech-low-logprob") == 3
    assert reasons.count("repetition-loop") == 1
    assert {f.utterance_id for f in result.flags} <= {u.id for u in result.utterances}
    assert result.header.options["review"] == ReviewPolicy().to_dict()


def test_empty_vocal_review_targets_coverage_without_inventing_text():
    plan, speech_map = fixture([Classification.SPEECH, Classification.NON_SPEECH])
    a, b = plan.chunks
    row = segment(b)
    row["native"].update(start=1.25, end=1.75)
    result = projection(plan, speech_map, [start(a), end(a), start(b), row, end(b)])
    assert len(result.utterances) == 1
    assert any(f.reason.startswith("text-in-non-vocal-region") and f.utterance_id == result.utterances[0].id
               for f in result.flags)
    reviews = [f for f in result.flags if f.reason.startswith("empty-output-in-vocal-region")]
    assert len(reviews) == 1 and reviews[0].utterance_id is None
    coverage = next(c for c in result.coverage if c.id == reviews[0].coverage_id)
    assert coverage.state is CoverageState.TRANSCRIBED_EMPTY
    assert reviews[0] == type(reviews[0]).from_bytes(reviews[0].to_bytes())


def test_no_speech_needs_both_scores_and_marker_policy_is_configurable():
    plan, speech_map = fixture()
    a = plan.chunks[0]
    result = projection(plan, speech_map, [start(a), segment(a, "custom", no_speech_prob=.9,
        avg_logprob=-.5), end(a)], review=ReviewPolicy(marker_phrases=("custom",)))
    assert len(result.flags) == 1 and result.flags[0].reason.startswith("marker-phrase")


def test_untimed_engine_segment_has_explicit_chunk_origin():
    plan, speech_map = fixture()
    a = plan.chunks[0]
    row = segment(a)
    row["native"].update(start=None, end=None)
    assert projection(plan, speech_map, [start(a), row, end(a)]).utterances[0].timing_origin is TimingOrigin.CHUNK_ONLY


def test_chunk_text_ownership_spans_segments_and_preserves_native_evidence():
    from copy import deepcopy

    plan, speech_map = fixture()
    a, b = plan.chunks
    def untimed(chunk, text):
        return segment(chunk, text, start=None, end=None)
    rows = [start(a), untimed(a, "An example telling you what it thinks"), end(a),
            start(b), untimed(b, "Telling you,"), untimed(b, "what it thinks! Next example."), end(b)]
    raw = deepcopy(rows)
    result = projection(plan, speech_map, rows)
    assert rows == raw
    assert [u.text for u in result.utterances] == ["An example telling you what it thinks", "Next example."]
    boundary, = result.header.options["chunk_text_overlap"]["boundaries"]
    assert boundary["merged"] and boundary["left"] == a.id and boundary["right"] == b.id
    assert result.utterances[-1].start == 7 and result.utterances[-1].end == 9
    assert set(result.header.options["source_units"]) == {str(u.id) for u in result.utterances}


def test_text_reviews_describe_owned_text_and_drop_removed_segments():
    plan, speech_map = fixture()
    a, b = plan.chunks
    rows = [start(a), segment(a, "An example telling you what it thinks", start=None, end=None), end(a),
            start(b), segment(b, "telling you what it thinks", start=None, end=None),
            segment(b, "thank you for watching", start=None, end=None), end(b)]
    result = projection(plan, speech_map, rows)
    assert [u.text for u in result.utterances] == ["An example telling you what it thinks", "thank you for watching"]
    assert len(result.flags) == 1
    assert result.flags[0].reason.startswith("marker-phrase:")
    assert result.flags[0].utterance_id == result.utterances[1].id


def test_marker_review_uses_text_after_prefix_cut():
    plan, speech_map = fixture()
    a, b = plan.chunks
    rows = [start(a), segment(a, "An example telling you what it thinks", start=None, end=None), end(a),
            start(b), segment(b, "telling you what it thinks thank you for watching", start=None, end=None), end(b)]
    result = projection(plan, speech_map, rows)
    assert result.utterances[1].text == "thank you for watching"
    assert result.flags[0].reason.startswith("marker-phrase:")


def test_repetition_review_uses_text_after_prefix_cut():
    plan, speech_map = fixture()
    a, b = plan.chunks
    rows = [start(a), segment(a, "An example alpha beta gamma delta", start=None, end=None), end(a),
            start(b), segment(b, "alpha beta alpha beta gamma delta next example", start=None, end=None), end(b)]
    policy = ReviewPolicy(repetition_min_repeats=2)
    assert any(f.reason.startswith("repetition-loop:") for f in
               projection(plan, speech_map, rows, review=policy, text_ownership=False).flags)
    result = projection(plan, speech_map, rows, review=policy)
    assert result.utterances[1].text == "next example"
    assert not any(f.reason.startswith("repetition-loop:") for f in result.flags)


def test_rejected_speaker_alignment_keeps_flags_on_restored_units():
    from depose.project import merge_timing

    plan, speech_map = fixture()
    a, b = plan.chunks
    left, right = "An example telling you what it thinks", "telling you what it thinks next example"
    rows = [start(a), segment(a, "An example", start=None, end=None, speaker="A"),
            segment(a, "telling you what it thinks", start=None, end=None, speaker="B"), end(a),
            start(b), segment(b, right, start=None, end=None), end(b)]
    source = projection(plan, speech_map, rows)
    raw = projection(plan, speech_map, rows, text_ownership=False)
    left_words = [{"word": word, "start": time, "end": time + .1}
                  for word, time in zip(left.split(), [0, .2, .4, .6, .8, 2.1, 2.4])]
    right_words = [{"word": word, "start": time, "end": time + .1}
                   for word, time in zip(right.split(), [0, .2, .4, 1.1, 1.4, 1.6, 1.8])]
    candidate = projection(plan, speech_map, [start(a), segment(a, left, words=left_words, timing_origin="aligned", word_joiner=" "), end(a),
        start(b), segment(b, right, words=right_words, timing_origin="aligned", word_joiner=" "), end(b)], text_ownership=False)
    try:
        merged = merge_timing(source, candidate, raw_source=raw, plan=plan)
    except (TypeError, AttributeError) as error:
        pytest.fail(f"Unusable speaker alignment did not preserve its prior reading: {error}")
    assert [u.text for u in merged.utterances] == ["An example", "telling you what", "it thinks next example"]
    assert any(f.reason.startswith("alignment-text-mapping-unavailable:") for f in merged.flags)
    assert {f.utterance_id for f in merged.flags} <= {u.id for u in merged.utterances}
    boundary = merged.header.options["chunk_text_overlap"]["boundaries"][0]
    assert boundary["merged"] and boundary["reason"] == "partial-timed-overlap"
    assert boundary["owner"] == b.id and boundary["retained_left_units"] == 3


@pytest.mark.parametrize("speaker_fallback", [False, True])
def test_restored_segment_flags_keep_exact_targets_and_counts(speaker_fallback):
    from depose.project import merge_timing

    plan, speech_map = fixture([Classification.SPEECH, Classification.SPEECH])
    a, b = plan.chunks
    left, right = "An example telling you what it thinks", "telling you what it thinks next example"
    rows = [start(a), segment(a, left, start=None, end=None, speaker="A", no_speech_prob=.9, avg_logprob=-2),
            segment(a, "", start=None, end=None, speaker="B" if speaker_fallback else "A"), end(a),
            start(b), segment(b, right, start=None, end=None), end(b)]
    source = projection(plan, speech_map, rows)
    raw = projection(plan, speech_map, rows, text_ownership=False)
    right_words = [{"word": word, "start": time, "end": time + .1}
                   for word, time in zip(right.split(), [0, .2, .4, 1.1, 1.4, 1.6, 1.8])]
    left_rows = rows[:4]
    if speaker_fallback:
        left_words = [{"word": word, "start": time, "end": time + .1}
                      for word, time in zip(left.split(), [0, .2, .4, .6, .8, 2.1, 2.4])]
        left_rows = [start(a), segment(a, left, words=left_words, timing_origin="aligned", word_joiner=" "), end(a)]
    candidate = projection(plan, speech_map, [*left_rows, start(b),
        segment(b, right, words=right_words, timing_origin="aligned", word_joiner=" "), end(b)], text_ownership=False)
    merged = merge_timing(source, candidate, raw_source=raw, plan=plan)
    targets = {u.text: u.id for u in merged.utterances}
    expected_left = "An example telling you what"
    expected = {"no-speech-low-logprob:": [targets[expected_left]], "empty-output-in-vocal-region:": [targets[""]]}
    for reason, identifiers in expected.items():
        assert [f.utterance_id for f in merged.flags if f.reason.startswith(reason)] == identifiers
    mapping_flags = [f for f in merged.flags if f.reason.startswith("alignment-text-mapping-unavailable:")]
    assert len(mapping_flags) == (2 if speaker_fallback else 0)
    if speaker_fallback:
        assert {f.utterance_id for f in mapping_flags} == {targets[expected_left], targets[""]}
    assert len(merged.flags) == (4 if speaker_fallback else 2)


def test_timing_merge_combines_repeated_reviews_without_losing_references():
    from depose.project import merge_timing

    plan, speech_map = fixture()
    interval = plan.chunks[0]
    candidate = projection(plan, speech_map, [start(interval), segment(interval), end(interval)])
    unit, = candidate.utterances
    first = Reference("records/first.json")
    later = Reference("records/later.json")
    flag = ReviewFlag(OpaqueId.mint(IdKind.RECORD), unit.id, P, "ambiguous ownership", (first,))
    repeated = replace(flag, id=OpaqueId.mint(IdKind.RECORD), references=(first, later))
    source = replace(candidate, flags=(flag, repeated))
    merged = merge_timing(source, candidate)
    assert merged.flags == (replace(flag, references=(first, later)),)


def test_aligned_window_without_owned_utterances_has_missing_output_boundary():
    from depose.project import merge_timing

    plan, speech_map = fixture()
    a, b = plan.chunks
    raw_rows = [start(a), segment(a, "padding", start=None, end=None), end(a),
                start(b), segment(b, "padding next example", start=None, end=None), end(b)]
    aligned_rows = [start(a), segment(a, "padding", words=[{"word": "padding", "start": 2.1, "end": 2.4}],
                                     timing_origin="aligned"), end(a), *raw_rows[3:]]
    projected = projection(plan, speech_map, aligned_rows)
    assert [u.text for u in projected.utterances] == ["padding next example"]
    assert projected.header.options["chunk_text_overlap"]["boundaries"][0]["reason"] == "missing-incomplete-or-timed-output"
    source = projection(plan, speech_map, raw_rows)
    raw = projection(plan, speech_map, raw_rows, text_ownership=False)
    candidate = projection(plan, speech_map, aligned_rows, text_ownership=False)
    merged = merge_timing(source, candidate, raw_source=raw, plan=plan, aligned_windows=(a.id,))
    assert [u.text for u in merged.utterances] == ["padding next example"]
    assert merged.header.options["chunk_text_overlap"]["boundaries"][0]["reason"] == "missing-incomplete-or-timed-output"


@pytest.mark.parametrize("empty_side", [0, 1])
@pytest.mark.parametrize("status", ["complete", "partial", None])
@pytest.mark.parametrize("empty_segment", [False, True])
def test_empty_output_boundary_distinguishes_completion(empty_side, status, empty_segment):
    plan, speech_map = fixture()
    rows = []
    for index, chunk in enumerate(plan.chunks):
        if index == empty_side:
            if status is not None:
                rows.extend([start(chunk), *([segment(chunk, "", start=None, end=None)] if empty_segment else []), end(chunk, status)])
        else:
            rows.extend([start(chunk), segment(chunk, "Example text", start=None, end=None), end(chunk)])
    result = projection(plan, speech_map, rows)
    boundary, = result.header.options["chunk_text_overlap"]["boundaries"]
    assert not boundary["merged"]
    assert boundary["reason"] == ("empty-output" if status == "complete" else "missing-incomplete-or-timed-output")
    if not empty_segment:
        assert [u.text for u in result.utterances] == ["Example text"]
    if status == "complete" and not empty_segment:
        assert result.empty_windows == (plan.chunks[empty_side].id,)
        assert any(c.state is CoverageState.TRANSCRIBED_EMPTY for c in result.coverage)


@pytest.mark.parametrize("aligned_empty", [False, True])
def test_timing_merge_preserves_empty_completed_window_reason(aligned_empty):
    from depose.project import merge_timing

    plan, speech_map = fixture([Classification.UNCLASSIFIED] * 3)
    a, b, c = plan.chunks
    rows = [start(a), end(a), start(b), segment(b, "Example text", start=None, end=None), end(b),
            start(c), segment(c, "Timed example", start=None, end=None), end(c)]
    source = projection(plan, speech_map, rows)
    raw = projection(plan, speech_map, rows, text_ownership=False)
    candidate = projection(plan, speech_map, [*rows[:5], start(c), segment(c, "Timed example",
        words=[{"word": "Timed", "start": 1.1, "end": 1.2}, {"word": "example", "start": 1.3, "end": 1.4}],
        timing_origin="aligned"), end(c)], text_ownership=False)
    merged = merge_timing(source, candidate, raw_source=raw, plan=plan,
                          aligned_windows=(a.id, c.id) if aligned_empty else (c.id,))
    reasons = [b["reason"] for b in merged.header.options["chunk_text_overlap"]["boundaries"]]
    assert reasons == ["missing-incomplete-or-timed-output" if aligned_empty else "empty-output", "missing-incomplete-or-timed-output"]
    assert [u.text for u in merged.utterances] == ["Example text", "Timed example"]


def test_legacy_projection_can_replay_without_text_ownership():
    plan, speech_map = fixture()
    a, b = plan.chunks
    rows = [start(a), segment(a, "An example telling you what it thinks", start=None, end=None), end(a),
            start(b), segment(b, "telling you what it thinks next example", start=None, end=None), end(b)]
    result = projection(plan, speech_map, rows, text_ownership=False)
    assert result.utterances[1].text == "telling you what it thinks next example"
    assert "chunk_text_overlap" not in result.header.options


def test_incomplete_chunk_text_is_retained_at_boundary():
    plan, speech_map = fixture()
    a, b = plan.chunks
    rows = [start(a), segment(a, "An example telling you what it thinks", start=None, end=None), end(a),
            start(b), segment(b, "telling you what it thinks next example", start=None, end=None), end(b, "partial")]
    result = projection(plan, speech_map, rows)
    assert result.utterances[1].text == "telling you what it thinks next example"
    boundary, = result.header.options["chunk_text_overlap"]["boundaries"]
    assert not boundary["merged"] and boundary["reason"] == "missing-incomplete-or-timed-output"


def test_projection_language_hint_governs_number_equivalence():
    plan, speech_map = fixture()
    a, b = plan.chunks
    rows = [start(a), segment(a, "An example one red square", start=None, end=None), end(a),
            start(b), segment(b, "1 red square next example", start=None, end=None), end(b)]
    assert projection(plan, speech_map, rows).utterances[1].text == "1 red square next example"
    result = projection(plan, speech_map, rows, language="en")
    assert result.utterances[1].text == "next example"
    assert "chunk_text_overlap" in result.header.options
    boundary, = result.header.options["chunk_text_overlap"]["boundaries"]
    assert boundary["normalized_units"] == ["1", "red", "square"]


def test_worker_offset_must_match_plan():
    plan, speech_map = fixture()
    row = start(plan.chunks[0])
    row["sample_start"] = 1
    with pytest.raises(ProviderFailure):
        projection(plan, speech_map, [row])


def test_torn_final_record_does_not_claim_completion(tmp_path):
    path = tmp_path / "worker.jsonl"
    path.write_bytes(b'{"schema":"ai-transcribe-worker-output/1","record":"start"}\n{"record":')
    assert len(read_worker_output(path)) == 1


def test_worker_output_refuses_corruption_before_claiming_completion(tmp_path):
    path = tmp_path / "worker.jsonl"
    complete = b'{"schema":"ai-transcribe-worker-output/1","record":"chunk-end","status":"complete"}'
    for content in (
        b'{"record":\n',
        b'{"record":\r' + complete,
        b'{"schema":"different-worker-output/1","record":"chunk-end"}',
    ):
        path.write_bytes(content)
        with pytest.raises(ProviderFailure) as refused:
            read_worker_output(path)
        assert refused.value.problem.field == "worker_output"
    path.write_bytes(complete)
    row, = read_worker_output(path)
    assert row["status"] == "complete"


def test_region_labels_do_not_include_a_region_at_the_exclusive_end():
    from dataclasses import replace

    plan, speech_map = fixture()
    a = plan.chunks[0]
    other = replace(speech_map.regions[1], labels=(RegionLabel("singing", P, .9),))
    speech_map = replace(speech_map, regions=(speech_map.regions[0], other))
    row = segment(a)
    row["native"].update(start=1, end=2)
    utterance = projection(plan, speech_map, [start(a), row, end(a)]).utterances[0]
    assert utterance.region_ids == (speech_map.regions[0].id,)
    assert [label.label for label in utterance.labels] == ["music"]


@pytest.mark.parametrize("classification,expected", [
    (Classification.UNCLASSIFIED, []),
    (Classification.UNKNOWN, [CoverageState.CLASSIFICATION_UNKNOWN]),
])
def test_completed_text_distinguishes_unused_and_failed_detectors(classification, expected):
    plan, speech_map = fixture([classification])
    a = plan.chunks[0]
    result = projection(plan, speech_map, [start(a), segment(a), end(a)])
    assert len(result.utterances) == 1
    assert [c.state for c in result.coverage] == expected
    assert result.header.segmentation_id == speech_map.id


@pytest.mark.parametrize("classification", [Classification.UNCLASSIFIED, Classification.UNKNOWN])
def test_completed_empty_core_is_transcribed_empty(classification):
    plan, speech_map = fixture([classification])
    a = plan.chunks[0]
    result = projection(plan, speech_map, [start(a), end(a)])
    assert result.utterances == ()
    assert [(c.start, c.end, c.state) for c in result.coverage] == [(5, 7, CoverageState.TRANSCRIBED_EMPTY)]


@pytest.mark.parametrize("outcome,expected", [("not-started", CoverageState.NOT_ATTEMPTED),
    ("no-outcome", CoverageState.FAILED), ("partial", CoverageState.FAILED), ("interrupted", CoverageState.FAILED)])
def test_unclassified_incomplete_cores_keep_inference_gaps(outcome, expected):
    plan, speech_map = fixture([Classification.UNCLASSIFIED])
    a = plan.chunks[0]
    rows = [] if outcome == "not-started" else [start(a), segment(a)]
    if outcome in ("partial", "interrupted"):
        rows.append(end(a, outcome))
    try:
        result = projection(plan, speech_map, rows)
    except (AttributeError, KeyError, TypeError) as error:
        pytest.fail(f"An unfinished worker core lost its partial coverage: {error}")
    assert [c.state for c in result.coverage] == [expected]
    assert len(result.utterances) == (0 if outcome == "not-started" else 1)


@pytest.mark.parametrize("classification", list(Classification))
@pytest.mark.parametrize("selection", [Selection.NOT_SELECTED, Selection.UNKNOWN])
def test_unselected_classification_unknown_requires_detector_failure(classification, selection):
    plan, speech_map = fixture([classification], [selection])
    result = projection(plan, speech_map, [])
    expected = (CoverageState.CLASSIFICATION_UNKNOWN if classification is Classification.UNKNOWN else
                CoverageState.NOT_SELECTED if classification is Classification.NON_SPEECH
                and selection is Selection.NOT_SELECTED else CoverageState.NOT_ATTEMPTED)
    assert [c.state for c in result.coverage] == [expected]


def test_review_numeric_observations_keep_native_float_semantics():
    from depose.project import _number

    try:
        native = _number({"native_type": "float", "value": "-0.125"})
        scalar = _number(0.25)
    except (AttributeError, TypeError, ValueError) as error:
        pytest.fail(f"Qualified native diagnostic lost its numeric value: {error}")
    assert native == -0.125 and scalar == 0.25
    with pytest.raises(TypeError):
        _number({"native_type": "unrecognized", "value": "0.25"})


def test_review_omissions_and_repeated_windows_use_observed_evidence():
    from depose.domain import Coverage, CoverageState, IdKind, OpaqueId, TimingOrigin, Utterance
    from depose.project import ReviewPolicy, _Intervals, _omission_intervals, _text_reviews

    coverage = (Coverage(OpaqueId.mint(IdKind.RECORD), 0, 2, CoverageState.TRANSCRIBED_EMPTY, (), "fixture"),)
    vocals = _Intervals(((0, 0.75), (1, 2)))
    assert list(_omission_intervals(coverage, vocals, 1).spans) == [(1, 2)]
    utterance = Utterance(OpaqueId.mint(IdKind.RECORD), "A single spoken phrase", 0, 1, TimingOrigin.ENGINE, (), ())
    units = {str(utterance.id): {"window": "chunk-1"}}
    assert _text_reviews((utterance,), units, ReviewPolicy()) == []
    flags = _text_reviews((utterance,), units, ReviewPolicy(), repeated_windows=("chunk-1",))
    assert len(flags) == 1
    assert flags[0].utterance_id == utterance.id and flags[0].reason.startswith("repetition-loop:")


def test_source_interval_sets_merge_exactly_and_never_emit_empty_gaps():
    from depose.project import _Intervals

    try:
        observed = _Intervals(((3, 4), (None, None), (-1, 0), (-2, -1), (-1.8, -1.4),
                               (1, 2), (2.5, 2.5), (7, 6)))
        interior = list(observed.intersections(0, 3))
        exterior = list(observed.intersections(4, 7))
    except (IndexError, TypeError, ValueError) as error:
        pytest.fail(f"Qualified retained intervals were refused: {error}")
    assert observed.spans == [(-2, 0), (1, 2), (3, 4)]
    assert interior == [(1, 2)] and exterior == []
    assert list(observed.intersections(-1, 3.5)) == [(-1, 0), (1, 2), (3, 3.5)]
    assert list(observed.gaps(-2, 4)) == [(0, 1), (2, 3)]
    assert list(observed.gaps(-3, 5)) == [(-3, -2), (0, 1), (2, 3), (4, 5)]


def test_review_policy_limits_numeric_thresholds_and_preserves_default_markers():
    from depose.domain import IdKind, OpaqueId, TimingOrigin, Utterance
    from depose.project import ReviewPolicy, _text_reviews

    for probability in (0, 1):
        try:
            policy = ReviewPolicy(no_speech_threshold=probability, repetition_min_repeats=2, repetition_max_words=1)
        except ValueError as error:
            pytest.fail(f"Exact valid review thresholds were refused: {error}")
        assert policy.no_speech_threshold == probability
    for changes in (
        {"no_speech_threshold": -0.5}, {"no_speech_threshold": 1.5}, {"no_speech_threshold": float("nan")},
        {"low_logprob_threshold": float("inf")}, {"repetition_min_repeats": 2.5}, {"repetition_min_repeats": 1},
        {"repetition_max_words": 1.5}, {"repetition_max_words": 0}, {"marker_phrases": ("  ",)},
        {"region_conflict_min_seconds": float("inf")}, {"region_conflict_min_seconds": 0},
        {"omission_min_seconds": float("inf")}, {"omission_min_seconds": 0},
    ):
        with pytest.raises(ValueError, match="invalid review thresholds"):
            ReviewPolicy(**changes)
    for phrase in ("thank you for watching", "thanks for watching", "please subscribe"):
        utterance = Utterance(OpaqueId.mint(IdKind.RECORD), phrase, 0, 1, TimingOrigin.ENGINE, (), ())
        flags = _text_reviews((utterance,), {str(utterance.id): {"window": "example"}}, ReviewPolicy())
        assert len(flags) == 1
        assert flags[0].utterance_id == utterance.id and flags[0].reason.startswith("marker-phrase:")


def test_projection_refuses_unqualified_worker_clocks_and_chunk_lifecycles():
    from depose.domain import ErrorCode
    from depose.project import project

    plan, speech_map = fixture([Classification.SPEECH])
    [chunk] = plan.chunks
    audio = {"record": "audio", "sample_rate": 100}
    begin, item, finish = start(chunk), segment(chunk), end(chunk)
    job = OpaqueId.mint(IdKind.JOB)

    def read(rows, *, selected=plan, mapped=speech_map):
        return project(tuple(rows), selected, mapped, job_id=job, references=())

    valid = (audio, {"record": "loaded"}, begin, item, finish)
    assert read(valid).completed_windows == (chunk.id,)

    try:
        narrow = read(({**audio, "sample_rate": 1}, {**begin, "sample_end": 2}, item, finish))
    except ProviderFailure as error:
        pytest.fail(f"The qualified one-hertz worker clock was refused: {error}")
    assert narrow.completed_windows == (chunk.id,)

    def reject(rows, field, message, **options):
        with pytest.raises((ProviderFailure, ValueError, TypeError, KeyError, AttributeError)) as raised:
            read(rows, **options)
        error = raised.value
        assert type(error) is ProviderFailure
        assert error.problem.code is ErrorCode.INVALID_REQUEST
        assert error.problem.field == field and error.problem.message == message

    for value in (True, 100., 0, -1):
        reject(({**audio, "sample_rate": value}, begin, finish),
               "worker_output", "Worker sampling rate must be positive")
    for rows in ((begin, finish), (audio, begin, begin, finish),
                 (audio, {**begin, "bounds": {**begin["bounds"], "core_end": 1}}, finish),
                 (audio, {**begin, "sample_start": 1}, finish), (audio, {**begin, "sample_end": 199}, finish)):
        reject(rows, "worker_output", "Worker bounds must agree with recorded plan and sample clock")
    reject((audio, {**begin, "chunk": {"id": "unplanned"}}), "worker_output", "Worker chunk is absent from the plan")
    for rows in ((audio, item), (audio, finish), (audio, begin, finish, item), (audio, begin, finish, finish)):
        reject(rows, "worker_output", "Worker records require an active chunk")

    reject(valid, "projection", "Plan and map lineage or duration disagree",
           selected=replace(plan, segmentation_id=OpaqueId.mint(IdKind.SEGMENTATION)))
    reject((), "projection", "Plan and map lineage or duration disagree", selected=replace(plan, samples=201))
    reject((), "projection", "Executable cores must belong to selected map regions",
           selected=replace(plan, chunks=(replace(chunk, region_id=OpaqueId.mint(IdKind.RECORD)),)))
    region = speech_map.regions[0]
    reject((), "projection", "Executable cores must belong to selected map regions",
           mapped=replace(speech_map, regions=(replace(region, selection=Selection.NOT_SELECTED),)))
    reject((), "projection", "Selected chunk cores must partition their map region",
           selected=replace(plan, chunks=(replace(chunk, core_start=1),)))
    reject((), "projection", "Selected region is missing executable cores", selected=replace(plan, chunks=()))


def test_projected_words_preserve_owned_fragments_metadata_and_exact_supplier_bounds():
    from depose.project import project

    plan, speech_map = fixture([Classification.SPEECH, Classification.NON_SPEECH], clock=SampleClock(-2, .02))
    first, second = plan.chunks
    audio = {"record": "audio", "sample_rate": 100}
    timed = {"word": "owned", "start": 1, "end": 1.5, "text_fragment": " allocated", "probability": .8}
    borrowed = {"word": "overlap", "start": 1.8, "end": 2.2, "text_fragment": " discarded", "probability": .95}
    missing = {"word": "ending", "start": None, "end": None, "text_fragment": " retained"}
    provenance = {"fragment_indices": [2, 3], "provider_span_input_seconds": [1, 2.2],
                  "text_timing_basis": "example-native", "speaker_scope": "chunk-local",
                  "speaker_id": "speaker-a", "verbatim_fragments": True}
    row = segment(first, " allocated discarded retained", words=[timed, borrowed, missing],
                  speaker="c0:speaker-a", **provenance)
    row["segment_index"] = 4
    point = {"word": "point", "start": 1, "end": 1, "confidence": .75}
    later = segment(second, "point", words=[point], word_timing_origin="native-cloud-word")
    later["native"]["_source_index"] = 9
    unowned = segment(first, "discarded", words=[borrowed])
    reference = Reference("records/source.json")
    result = project((audio, start(first), row, unowned, end(first), start(second), later, end(second)),
                     plan, speech_map, job_id=OpaqueId.mint(IdKind.JOB), references=(reference,))
    assert len(result.utterances) == 2
    owned, boundary = result.utterances
    assert (owned.text, owned.start, owned.end, owned.timing_origin, owned.speaker) == (
        " allocated retained", 0, 1, TimingOrigin.ENGINE, "c0:speaker-a",
    )
    assert [(w.text, w.start, w.end, w.timing_origin) for w in owned.words] == [
        ("owned", 0, 1, TimingOrigin.ENGINE), ("ending", None, None, TimingOrigin.UNTIMED),
    ]
    assert (boundary.text, boundary.start, boundary.end, boundary.timing_origin) == ("point", 2, 2, TimingOrigin.CLOUD_WORD_DERIVED)
    assert owned.region_ids == (speech_map.regions[0].id,) and boundary.region_ids == (speech_map.regions[1].id,)
    assert owned.references == boundary.references == (reference,)
    assert result.word_confidence == ((str(owned.id), 0, first.id, "probability", .8),
                                      (str(boundary.id), 0, second.id, "confidence", .75))
    assert result.header.options["source_units"] == {
        str(owned.id): {"window": first.id, "segment_index": 4, **provenance},
        str(boundary.id): {"window": second.id, "segment_index": 9},
    }
    assert result.header.options["speaker_scope"] == "chunk-local"
    assert result.header.options["verbatim_fragments"] is True
    assert result.completed_windows == (first.id, second.id) and result.empty_windows == ()
    assert {(f.reason.partition(":")[0], f.utterance_id) for f in result.flags} >= {
        ("alignment-unmatched-unit", owned.id), ("text-in-non-vocal-region", boundary.id),
    }

def test_projection_rejects_cores_that_cross_their_selected_region():
    plan, speech_map = fixture()
    left, right = plan.chunks
    for chunks in ((replace(left, core_end=2.25),), (replace(right, core_start=1.75),)):
        with pytest.raises((ProviderFailure, TypeError, KeyError, AttributeError)) as caught:
            projection(replace(plan, chunks=chunks), speech_map, [])
        problem = getattr(caught.value, "problem", None)
        assert problem is not None
        assert problem.field == "projection"
        assert problem.message == "Executable cores must belong to selected map regions"


def test_projection_keeps_optional_native_bounds_and_requires_both_review_thresholds():
    plan, speech_map = fixture([Classification.NON_SPEECH])
    [chunk] = plan.chunks
    policy = ReviewPolicy(no_speech_threshold=.6, low_logprob_threshold=-1)
    rows = [
        segment(chunk, "no speech data", no_speech_prob=None, avg_logprob=-2),
        segment(chunk, "no log probability", no_speech_prob=.9, avg_logprob=None),
        segment(chunk, "threshold probability", no_speech_prob=.6, avg_logprob=-2),
        segment(chunk, "threshold logarithm", no_speech_prob=.9, avg_logprob=-1),
        segment(chunk, "qualified review", no_speech_prob=.9, avg_logprob=-2),
        segment(chunk, " ", start=0, end=.5),
        segment(chunk, "missing start", start=None, end=1),
        segment(chunk, "missing end", start=1, end=None),
        segment(chunk, "words", words=[
            {"word": "left missing", "start": None, "end": 1.25},
            {"word": "right missing", "start": .75, "end": None},
        ]),
    ]
    try:
        result = projection(plan, speech_map, [start(chunk), *rows, end(chunk)], review=policy, text_ownership=False)
    except (AttributeError, KeyError, TypeError, ValueError, ProviderFailure) as error:
        pytest.fail(f"Qualified optional native evidence did not project: {error}")
    assert [u.text for u in result.utterances] == [row["native"]["text"] for row in rows]
    assert [(u.start, u.end, u.timing_origin) for u in result.utterances[-3:]] == [
        (5, 7, TimingOrigin.CHUNK_ONLY), (5, 7, TimingOrigin.CHUNK_ONLY), (5.25, 5.75, TimingOrigin.ENGINE),
    ]
    assert [(w.text, w.start, w.end, w.timing_origin) for w in result.utterances[-1].words] == [
        ("left missing", None, None, TimingOrigin.UNTIMED), ("right missing", None, None, TimingOrigin.UNTIMED),
    ]
    by_id = {u.id: u.text for u in result.utterances}
    reviewed = [(flag.reason.partition(":")[0], by_id[flag.utterance_id]) for flag in result.flags
                if flag.utterance_id in by_id]
    assert [text for reason, text in reviewed if reason == "no-speech-low-logprob"] == ["qualified review"]
    assert [text for reason, text in reviewed if reason == "text-in-non-vocal-region"] == [
        row["native"]["text"] for row in rows if row["native"]["text"].strip()
    ]


def test_projection_keeps_active_labels_but_never_activates_absent_detector_labels():
    plan, speech_map = fixture(clock=SampleClock(-1, .01))
    left, right = plan.chunks
    first, last = speech_map.regions
    labels = tuple(RegionLabel(name, P, .8) for name in ("speech", "singing", "music", "silence", "other", "traffic"))
    first = replace(first, labels=labels)
    last = replace(last, labels=labels)
    rows = [start(left), segment(left, "first", start=1, end=2), end(left),
            start(right), segment(right, "second", start=1, end=1), end(right)]
    for allowed in ("speech", "singing", "music", "silence", "other"):
        mapped = replace(speech_map, options={"label_regions": [first.to_dict(), last.to_dict()],
                                            "active_labels": {str(first.id): [allowed]}})
        try:
            result = projection(plan, mapped, rows, text_ownership=False)
        except (AttributeError, KeyError, TypeError, ValueError, ProviderFailure) as error:
            pytest.fail(f"Qualified optional native evidence did not project: {error}")
        earlier, boundary = result.utterances
        assert earlier.region_ids == (first.id,) and boundary.region_ids == (last.id,)
        assert [label.label for label in earlier.labels] == [allowed, "traffic"]
        assert boundary.labels == labels
        assert result.vocal_intervals == (((-1, 1),) if allowed in ("speech", "singing") else ())


def test_projection_gap_reviews_use_positive_overlap_and_classified_evidence():
    plan, speech_map = fixture([Classification.UNKNOWN, Classification.NON_SPEECH],
                               [Selection.SELECTED, Selection.NOT_SELECTED])
    [chunk] = plan.chunks
    first, last = speech_map.regions
    middle = replace(first, id=OpaqueId.mint(IdKind.RECORD), start=.5, end=1.5, classification=Classification.SPEECH)
    before = replace(first, end=.5, labels=(RegionLabel("speech", P, .9),))
    after = replace(last, start=1.5, end=2)
    farther = replace(last, start=2, classification=Classification.UNKNOWN)
    mapped = replace(speech_map, options={
        "region_policy": {},
        "label_regions": [r.to_dict() for r in (before, middle, after, farther)],
        "active_labels": {str(before.id): ["speech"]},
        "disagreements": [conflict("presence", "speech", 50, 150)],
        "selection_decisions": {str(last.id): {"reason": "synthetic decision"}},
    })
    rows = [start(chunk), segment(chunk, "inside", start=.5, end=1.5), end(chunk)]
    try:
        result = projection(plan, mapped, rows, text_ownership=False)
    except (AttributeError, KeyError, TypeError, ValueError, ProviderFailure) as error:
        pytest.fail(f"Qualified optional native evidence did not project: {error}")
    assert [(c.start, c.end, c.state) for c in result.coverage] == [
        (5, 5.5, CoverageState.CLASSIFICATION_UNKNOWN),
        (5, 5.5, CoverageState.TRANSCRIBED_EMPTY),
        (6.5, 7, CoverageState.TRANSCRIBED_EMPTY),
        (7, 9, CoverageState.NOT_SELECTED),
    ]
    excluded = result.coverage[-1]
    assert excluded.decision == {"reason": "synthetic decision", "context_only": [{"window": chunk.id, "start": 7, "end": 8}]}
    [item] = result.utterances
    asserted_conflicts = [(flag.utterance_id, flag.coverage_id) for flag in result.flags
                          if flag.reason.startswith("region-conflict:")]
    assert asserted_conflicts == [(item.id, None)]
    omissions = [flag.coverage_id for flag in result.flags if flag.reason.startswith("empty-output-in-vocal-region:")]
    assert omissions == [result.coverage[1].id]


def test_timing_merge_preserves_prior_text_without_an_independently_qualified_alignment():
    from depose.project import merge_timing

    plan, speech_map = fixture([Classification.SPEECH])
    [chunk] = plan.chunks
    rows = [start(chunk), segment(chunk, "original text", start=None, end=None), end(chunk)]
    prior = projection(plan, speech_map, rows)
    raw = projection(plan, speech_map, rows, text_ownership=False)
    timed = segment(chunk, "changed by discarded alignment", words=[{"word": "different", "start": .5, "end": 1}],
                    timing_origin="aligned")
    attempted = projection(plan, speech_map, [start(chunk), timed, end(chunk)], text_ownership=False)
    unqualified = replace(attempted, header=replace(attempted.header,
                          options={**attempted.header.options, "source_units": {}}))

    for candidate in (projection(plan, speech_map, [start(chunk), end(chunk)]), unqualified):
        try:
            result = merge_timing(prior, candidate, raw_source=raw, plan=plan)
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            pytest.fail(f"An unqualified aligned window discarded retained text: {error}")
        assert result.header.id == candidate.header.id
        assert result.header.options == prior.header.options
        assert result.records == prior.records


def test_timing_merge_retains_speaker_identity_and_recomputes_reviews_for_joined_text():
    from depose.project import merge_timing

    plan, speech_map = fixture([Classification.SPEECH, Classification.SPEECH])
    left, right = plan.chunks

    def native(chunk, text, speaker, speaker_id, **extra):
        return segment(chunk, text, speaker=speaker, speaker_scope="chunk-local", speaker_id=speaker_id, **extra)

    rows = [start(left), native(left, "first", "A", 1, start=None, end=None),
            native(left, "second", "B", "2", start=None, end=None),
            end(left), start(right), native(right, "original right", "C", 3, start=None, end=None), end(right)]
    prior = projection(plan, speech_map, rows)
    raw = projection(plan, speech_map, rows, text_ownership=False)
    first, second, original_right = prior.utterances
    left_words = [{"word": "first", "start": .5, "end": .75}, {"word": "second", "start": 1, "end": 1.25}]
    right_words = [{"word": "different", "start": 1.25, "end": 1.5}]
    aligned = segment(left, "first second", words=left_words, timing_origin="aligned", speaker="unknown")
    unselected = segment(right, "unselected right", words=right_words, timing_origin="engine", speaker="unknown")
    candidate = projection(plan, speech_map, [start(left), aligned, end(left), start(right), unselected, end(right)],
                           text_ownership=False)
    stale = ReviewFlag(OpaqueId.mint(IdKind.RECORD), first.id, P, "marker-phrase: removed native marker", ())
    repeated = ReviewFlag(OpaqueId.mint(IdKind.RECORD), second.id, P, "repetition-loop: removed native repeat", ())
    original_review = ReviewFlag(OpaqueId.mint(IdKind.RECORD), first.id, P, "native review", ())
    retained_mapping = ReviewFlag(OpaqueId.mint(IdKind.RECORD), original_right.id, P,
                                  "alignment-text-mapping-unavailable: prior pass", ())
    source = replace(prior, flags=(*prior.flags, stale, repeated, original_review, retained_mapping))

    def merge(**kwargs):
        try:
            return merge_timing(source, candidate, aligned_windows=(left.id,), **kwargs)
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            pytest.fail(f"Qualified aligned units did not preserve source ownership: {error}")

    for options in ({}, {"plan": plan}, {"raw_source": raw}, {"plan": plan, "raw_source": raw}):
        result = merge(**options)
        assert [(u.text, u.speaker) for u in result.utterances] == [("first", "A"), ("second", "B"), ("original right", "C")]
        left_a, left_b, retained = result.utterances
        assert (left_a.start, left_a.end, left_a.timing_origin) == (5.5, 5.75, TimingOrigin.ALIGNED)
        assert (left_b.start, left_b.end, left_b.timing_origin) == (6, 6.25, TimingOrigin.ALIGNED)
        expected_right = raw.utterances[-1] if "raw_source" in options else original_right
        assert retained.id == expected_right.id
        units = result.header.options["source_units"]
        for actual, original, speaker_id in ((left_a, first, 1), (left_b, second, "2")):
            assert units[str(actual.id)].get("speaker_scope") == "chunk-local"
            assert units[str(actual.id)].get("speaker_id") == speaker_id
            assert units[str(actual.id)]["source_utterance_id"] == str(original.id)
        assert result.header.options.get("speaker_scope") == "chunk-local"
        assert not ({stale.reason, repeated.reason} & {flag.reason for flag in result.flags})
        assert {(flag.reason, flag.utterance_id) for flag in result.flags} >= {
            (original_review.reason, left_a.id), (retained_mapping.reason, retained.id),
        }
        assert "chunk_text_overlap" in result.header.options

    aligned_right = segment(right, "original right", speaker="announced supplier speaker",
                            words=[{"word": "original", "start": 1.25, "end": 1.5},
                                   {"word": "right", "start": 1.5, "end": 1.75}], timing_origin="aligned")
    candidate = projection(plan, speech_map, [start(right), aligned_right, end(right)], text_ownership=False)
    result = merge_timing(source, candidate, raw_source=raw, plan=plan)
    assert [u.speaker for u in result.utterances] == ["A", "B", "C"]
    units = result.header.options["source_units"]
    retained = units[str(result.utterances[-1].id)]
    assert retained.get("speaker_scope") == "chunk-local" and retained.get("speaker_id") == 3
    assert retained["source_utterance_ids"] == [str(original_right.id)]

    untimed = replace(first, start=None, end=None, timing_origin=TimingOrigin.UNTIMED)
    legacy = replace(source, utterances=(untimed, second, original_right))
    result = merge_timing(legacy, candidate, raw_source=raw)
    assert [u.speaker for u in result.utterances] == ["B", "C", "A"]
    assert result.utterances[-1].timing_origin is TimingOrigin.UNTIMED


def test_projection_keeps_native_fragment_text_and_uses_worker_language_as_fallback():
    plan, speech_map = fixture()
    a, b = plan.chunks
    rows = [start(a), segment(a, "An example one red square", start=None, end=None), end(a),
            start(b), segment(b, "1 red square next example", start=None, end=None), end(b)]
    for explicit, expected in ((None, "next example"), ("fr", "1 red square next example")):
        result = projection(plan, speech_map, [{"record": "language", "language": "en"}, *rows], language=explicit)
        assert result.utterances[1].text == expected

    words = [
        {"word": "native", "start": 1, "end": 1.25, "text_fragment": "field"},
        {"word": "unowned", "start": 2, "end": 2.25, "text_fragment": " discarded"},
    ]
    for supplied, native, expected in ((words[:1], True, "original field"), (words, False, "native")):
        row = segment(a, "original field", words=supplied, verbatim_fragments=native)
        try:
            projected = projection(plan, speech_map, [start(a), row, end(a)])
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            pytest.fail(f"Qualified fragments lost their native text ownership: {error}")
        [utterance] = projected.utterances
        assert utterance.text == expected and [word.text for word in utterance.words] == ["native"]
        assert (utterance.start, utterance.end) == (6, 6.25)
        assert not any(flag.reason.startswith("unresolved-overlap:") for flag in projected.flags)


def test_projection_does_not_invent_labels_at_touching_or_unobserved_boundaries():
    plan, speech_map = fixture([Classification.NON_SPEECH, Classification.SPEECH], clock=SampleClock(-1, .01))
    a, b = plan.chunks
    first, second = speech_map.regions
    second = replace(second, labels=(RegionLabel("speech", P, .9),))
    mapped = replace(speech_map, regions=(first, second))
    rows = [start(a), segment(a, "ends at boundary", start=1, end=2), end(a),
            start(b), segment(b, "starts at boundary", start=1, end=1.25),
            segment(b, "extends outside core", start=2.75, end=3.25),
            segment(b, "outside observation", start=3, end=3.25),
            segment(b, "point at recording end", start=3, end=3), end(b)]
    result = projection(plan, mapped, rows)
    assert "speaker_scope" not in result.header.options
    assert [u.region_ids for u in result.utterances] == [(first.id,), (second.id,), (second.id,), (), ()]
    assert [[label.label for label in u.labels] for u in result.utterances] == [["music"], ["speech"], ["speech"], [], []]
    nonvocal = [flag.utterance_id for flag in result.flags if flag.reason.startswith("text-in-non-vocal-region:")]
    assert nonvocal == [result.utterances[0].id]
    unresolved = [flag.utterance_id for flag in result.flags if flag.reason.startswith("unresolved-overlap:")]
    assert unresolved == [result.utterances[2].id, result.utterances[3].id]


def test_projection_only_reports_positive_input_context_for_unselected_regions():
    plan, speech_map = fixture([Classification.NON_SPEECH] * 5,
                               [Selection.NOT_SELECTED, Selection.SELECTED, Selection.NOT_SELECTED,
                                Selection.SELECTED, Selection.NOT_SELECTED])
    left, right = plan.chunks
    excluded = speech_map.regions[2]
    source = replace(speech_map, options={"selection_decisions": {str(excluded.id): {"reason": "qualified exclusion"}}})
    for input_end, expected in ((4, []), (4.5, [{"window": left.id, "start": 9, "end": 9.5}])):
        planned = replace(plan, chunks=(replace(left, input_end=input_end), replace(right, input_start=6)))
        try:
            result = projection(planned, source, [])
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            pytest.fail(f"Qualified selected cores lost their context ownership: {error}")
        [coverage] = [c for c in result.coverage if (c.start, c.end) == (9, 11)]
        assert coverage.decision == {"reason": "qualified exclusion", "context_only": expected}


def test_projection_does_not_use_touching_detector_regions_to_fill_interior_coverage():
    plan, speech_map = fixture([Classification.NON_SPEECH, Classification.UNCLASSIFIED, Classification.NON_SPEECH])
    _, chunk, _ = plan.chunks
    left, middle, right = speech_map.regions
    trace = [start(chunk), segment(chunk, "retained", start=1.5, end=2.5), end(chunk)]
    for classification in (Classification.UNCLASSIFIED, Classification.UNKNOWN, Classification.SPEECH):
        regions = (left, replace(middle, classification=classification), right)
        mapped = replace(speech_map, regions=regions, options={
            "region_policy": {}, "label_regions": [region.to_dict() for region in speech_map.regions],
        })
        result = projection(plan, mapped, trace, text_ownership=False)
        expected = [(7, 7.5), (8.5, 9)] if classification is Classification.SPEECH else []
        assert [(gap.start, gap.end) for gap in result.coverage if gap.state is CoverageState.TRANSCRIBED_EMPTY] == expected
        assert [unit.text for unit in result.utterances] == ["retained"]


def test_review_remaps_only_eligible_coverage_fragments_and_preserves_other_subjects():
    from depose.domain import Coverage, Utterance
    from depose.project import _trim_empty_coverage

    empty = Coverage(OpaqueId.mint(IdKind.RECORD), 0, 4, CoverageState.TRANSCRIBED_EMPTY, (), "empty")
    omitted = Coverage(OpaqueId.mint(IdKind.RECORD), 4, 5, CoverageState.NOT_SELECTED, (), "omitted")
    short = Coverage(OpaqueId.mint(IdKind.RECORD), 5, 5.75, CoverageState.TRANSCRIBED_EMPTY, (), "short")
    word = Utterance(OpaqueId.mint(IdKind.RECORD), "Source", 1, 2, TimingOrigin.ENGINE, (), ())
    omission = "empty-output-in-vocal-region: retained witness"
    conflict = "region-conflict: retained witness"
    generic = "existing unrelated review"

    def flag(reason, coverage=None):
        return ReviewFlag(OpaqueId.mint(IdKind.RECORD), word.id if coverage is None else None,
                          P, reason, (), coverage_id=coverage.id if coverage else None)

    attached = flag("attached to text")
    flags = (flag(omission, empty), flag(conflict, empty), flag(generic, empty),
             flag(omission, omitted), flag(omission, short), attached)

    def trim(vocal, conflicts):
        try:
            coverage, remapped = _trim_empty_coverage((empty, omitted, short), flags, (word,), 1, vocal, conflicts)
        except (AttributeError, IndexError, TypeError, ValueError) as error:
            pytest.fail(f"Valid coverage reviews lost their retained subject: {error}")
        assert [(row.start, row.end) for row in coverage] == [(0, 1), (2, 4), (4, 5), (5, 5.75)]
        assert coverage[0].id != empty.id and coverage[1].id != empty.id
        assert coverage[2:] == (omitted, short)
        assert attached in remapped
        return {reason: [row.coverage_id for row in remapped if row.reason == reason]
                for reason in (omission, conflict, generic)}, [row.id for row in coverage[:2]]

    mapped, ids = trim(None, None)
    assert mapped == {omission: ids, conflict: ids, generic: ids}
    mapped, ids = trim(((0, 1),), ((conflict, ((2, 4),)),))
    assert mapped == {omission: ids[:1], conflict: ids[1:], generic: ids}
    mapped, ids = trim((), ())
    assert mapped == {omission: [], conflict: [], generic: ids}


def test_review_timing_only_rebinds_exact_speaker_words_and_qualified_overlap():
    from depose.domain import TranscriptWord, Utterance
    from depose.project import _owned_text, _speaker_units

    authority = Reference("records/committed-observation.json")
    hint = Reference("records/other-observation.json")

    def text(value, start, finish, timing=TimingOrigin.CHUNK_ONLY, words=(), speaker=None):
        return Utterance(OpaqueId.mint(IdKind.RECORD), value, start, finish, timing, (authority,), (),
                         words=words, speaker=speaker)

    first = text("Alpha", 0, 1, speaker="first")
    second = text("Beta", 1, 2, speaker="second")
    timed = TranscriptWord("Alpha", 0, .5, TimingOrigin.ALIGNED)
    unknown = TranscriptWord("Beta", None, None, TimingOrigin.UNTIMED)
    aligned = replace(text("Alpha Beta", 0, 2, timing=TimingOrigin.ALIGNED, words=(timed, unknown)), references=(hint,))

    def rebind(originals, update):
        try:
            return _speaker_units(originals, update)
        except (AttributeError, IndexError, TypeError, ValueError) as error:
            pytest.fail(f"Qualified speaker evidence could not be retained independently: {error}")

    mapped = rebind((first, second), aligned)
    assert mapped is not None and len(mapped) == 2
    moved, retained = mapped
    assert moved.id != first.id and moved.speaker == "first" and moved.words == (timed,)
    assert (moved.start, moved.end) == (0, .5) and moved.references == (authority, hint)
    assert retained is second
    assert rebind((replace(first, text="Omega"), second), aligned) is None
    joined = replace(aligned, words=(TranscriptWord("AlphaBeta", 0, .5, TimingOrigin.ALIGNED),))
    assert rebind((first, second), joined) is None

    plan, _ = fixture()
    first = text("Opening alpha beta gamma", 0, 2)
    second = text("alpha beta gamma ending", 2, 4)
    variants = (
        (first, "bounded-local-alignment", "ending"),
        (replace(first, timing_origin=TimingOrigin.ENGINE), "missing-incomplete-or-timed-output", second.text),
        (replace(first, words=(TranscriptWord("Opening", 0, .5, TimingOrigin.ENGINE),)),
         "missing-incomplete-or-timed-output", second.text),
    )
    for left, reason, right in variants:
        rows, units, result = _owned_text((left, second),
            {str(left.id): {"window": "c0"}, str(second.id): {"window": "c1"}}, plan, ("c0", "c1"), "en")
        assert [row.text for row in rows] == [left.text, right]
        assert {str(row.id) for row in rows} == set(units)
        assert result["boundaries"][0]["reason"] == reason


def test_repetition_detects_only_complete_phrases_within_configured_width():
    from depose.project import _loop

    options = ReviewPolicy(repetition_max_words=1, repetition_min_repeats=2)
    assert _loop(["alpha", "alpha"], options)
    assert _loop(["alpha", "alpha", "different"], options)
    assert _loop(["different", "alpha", "alpha"], options)
    assert not _loop(["alpha"], options)
    assert not _loop(["alpha", "beta", "alpha", "beta"], options)
    assert _loop(["alpha", "beta", "alpha", "beta"], replace(options, repetition_max_words=2))


def test_merge_timing_preserves_unchanged_rows_and_exact_parentage_in_partly_changed_windows():
    from depose.project import merge_timing

    def align_words(text, starts):
        return [{"word": w, "start": s, "end": s + 0.1} for w, s in zip(text.split(), starts, strict=True)]

    def disk_reload(proj):
        """Drop transient in-memory segment_positions to match a bundle loaded from disk."""
        return replace(proj, segment_positions=())

    # 1. Mixed-rows partial cut: changed sibling cites only its own predecessor; untouched sibling keeps UID, unit, and flags.
    plan, speech_map = fixture([Classification.SPEECH, Classification.SPEECH])
    a, b = plan.chunks
    left = "An example telling you what it thinks"
    r0_text = "telling you what it thinks middle."
    r1_text = "Please subscribe."
    rows = [
        start(a), segment(a, left, start=None, end=None), end(a),
        start(b), segment(b, r0_text, start=None, end=None, no_speech_prob=0.9, avg_logprob=-2.0),
        segment(b, r1_text, start=None, end=None, no_speech_prob=0.9, avg_logprob=-2.0), end(b),
    ]
    src = disk_reload(projection(plan, speech_map, rows))
    raw = projection(plan, speech_map, rows, text_ownership=False)
    assert [u.text for u in src.utterances] == [left, "middle.", r1_text]
    orig_mid, orig_sub = src.utterances[1], src.utterances[2]
    cand = projection(plan, speech_map, [
        start(a), segment(a, left, words=align_words(left, [0.2, 0.4, 0.6, 0.8, 1.0, 2.2, 2.4]),
                          timing_origin="aligned", word_joiner=" "), end(a),
        *rows[3:],
    ], text_ownership=False)
    # A neighboring cut cannot replace a selected correction with raw words.
    selected = replace(src, utterances=(src.utterances[0], replace(orig_mid, text="center."), orig_sub))
    preserved = merge_timing(selected, cand, aligned_windows=(a.id,), raw_source=raw, plan=plan,
                             corrected_ids={str(orig_mid.id)})
    assert preserved.utterances == selected.utterances
    assert preserved.header.options["source_units"] == selected.header.options["source_units"]

    from depose.project import _slice_window_utterances
    blank = replace(orig_mid, text=" ")
    assert _slice_window_utterances([blank, orig_sub], prefix_cut=2, suffix_cut=None,
                                    verbatim=False) == (orig_sub,)
    assert _slice_window_utterances([blank, orig_sub], prefix_cut=None, suffix_cut=None,
                                    verbatim=False) == (blank, orig_sub)
    merged = merge_timing(src, cand, aligned_windows=(a.id,), raw_source=raw, plan=plan)
    assert [u.text for u in merged.utterances] == ["An example telling you what", "it thinks middle.", r1_text]
    enr_mid, enr_sub = merged.utterances[1], merged.utterances[2]
    assert enr_mid.id != orig_mid.id
    assert enr_sub.id == orig_sub.id
    units = merged.header.options["source_units"]
    assert units[str(enr_mid.id)]["source_utterance_ids"] == [str(orig_mid.id)]
    assert units[str(enr_sub.id)] == src.header.options["source_units"][str(orig_sub.id)]
    assert "source_utterance_ids" not in units[str(enr_sub.id)]
    utt_ids = {u.id for u in merged.utterances}
    assert all(f.utterance_id in utt_ids for f in merged.flags if f.utterance_id is not None)
    assert [f.utterance_id for f in merged.flags if f.reason.startswith("marker-phrase:")] == [orig_sub.id]
    assert {f.utterance_id for f in merged.flags if f.reason.startswith("no-speech-low-logprob:")} == {enr_mid.id, orig_sub.id}

    # Historical source_units without segment_index key preserves historical metadata verbatim.
    hist_units = {str(u.id): {"window": src.header.options["source_units"][str(u.id)]["window"]} for u in src.utterances}
    hist_src = replace(src, header=replace(src.header, options={**src.header.options, "source_units": hist_units}))
    hist_merged = merge_timing(hist_src, cand, aligned_windows=(a.id,), raw_source=raw, plan=plan)
    assert hist_merged.utterances[2].id == orig_sub.id
    assert hist_merged.header.options["source_units"][str(orig_sub.id)] == {"window": b.id}
    assert hist_merged.header.options["source_units"][str(hist_merged.utterances[1].id)]["source_utterance_ids"] == [
        str(orig_mid.id)
    ]

    # 2. Fully removed -> recovered row gets empty source_utterance_ids without crediting unrelated same-window rows.
    rows_rec = [
        start(a), segment(a, left, start=None, end=None), end(a),
        start(b), segment(b, "telling you what it thinks", start=None, end=None),
        segment(b, "middle.", start=None, end=None),
        segment(b, r1_text, start=None, end=None), end(b),
    ]
    src_rec = disk_reload(projection(plan, speech_map, rows_rec))
    raw_rec = projection(plan, speech_map, rows_rec, text_ownership=False)
    assert [u.text for u in src_rec.utterances] == [left, "middle.", r1_text]
    rec_mid, rec_sub = src_rec.utterances[1], src_rec.utterances[2]
    cand_rec = projection(plan, speech_map, [
        start(a), segment(a, left, words=align_words(left, [0.2, 0.4, 0.6, 0.8, 1.0, 2.2, 2.4]),
                          timing_origin="aligned", word_joiner=" "), end(a),
        *rows_rec[3:],
    ], text_ownership=False)
    merged_rec = merge_timing(src_rec, cand_rec, aligned_windows=(a.id,), raw_source=raw_rec, plan=plan)
    assert [u.text for u in merged_rec.utterances] == ["An example telling you what", "it thinks", "middle.", r1_text]
    assert merged_rec.utterances[2].id == rec_mid.id and merged_rec.utterances[3].id == rec_sub.id
    assert merged_rec.header.options["source_units"][str(merged_rec.utterances[1].id)]["source_utterance_ids"] == []
    assert [f.utterance_id for f in merged_rec.flags if f.reason.startswith("marker-phrase:")] == [rec_sub.id]

    # 3. Right-side full removal drops removed row's flags while preserving sibling, then pass 2 recovers it cleanly.
    rows_rem = [
        start(a), segment(a, r1_text, start=None, end=None),
        segment(a, "telling you what it thinks", start=None, end=None, no_speech_prob=0.9, avg_logprob=-2.0), end(a),
        start(b), segment(b, "telling you what it thinks next example", start=None, end=None), end(b),
    ]
    src_rem = disk_reload(projection(plan, speech_map, rows_rem))
    raw_rem = projection(plan, speech_map, rows_rem, text_ownership=False)
    rem_sub, rem_drop = src_rem.utterances[0], src_rem.utterances[1]
    src_rem = replace(src_rem, flags=(
        *src_rem.flags,
        ReviewFlag(OpaqueId.mint(IdKind.RECORD), rem_drop.id, P, "alignment-text-mapping-unavailable: prior", ()),
    ))
    b_text = "telling you what it thinks next example"
    cand_rem1 = projection(plan, speech_map, [
        *rows_rem[:4],
        start(b), segment(b, b_text, words=align_words(b_text, [1.1, 1.2, 1.3, 1.4, 1.5, 1.7, 1.9]),
                          timing_origin="aligned", word_joiner=" "), end(b),
    ], text_ownership=False)
    enr_rem1 = merge_timing(src_rem, cand_rem1, aligned_windows=(b.id,), raw_source=raw_rem, plan=plan)
    assert [u.text for u in enr_rem1.utterances] == [r1_text, b_text]
    assert enr_rem1.utterances[0].id == rem_sub.id
    assert [f.reason for f in enr_rem1.flags if f.utterance_id is not None] == [
        "marker-phrase: whole utterance matches a configured marker"
    ]
    assert enr_rem1.flags[0].utterance_id == rem_sub.id
    # Pass 2: right neighbor drops first 3 words -> left recovers row 1 with empty source_utterance_ids while row 0 keeps UID.
    cand_rem2 = projection(plan, speech_map, [
        *rows_rem[:4],
        start(b), segment(b, b_text, words=align_words(b_text, [0.1, 0.2, 0.3, 1.4, 1.5, 1.7, 1.9]),
                          timing_origin="aligned", word_joiner=" "), end(b),
    ], text_ownership=False)
    enr_rem2 = merge_timing(disk_reload(enr_rem1), cand_rem2, aligned_windows=(b.id,), raw_source=raw_rem, plan=plan)
    assert [u.text for u in enr_rem2.utterances] == [r1_text, "telling you what", "it thinks next example"]
    assert enr_rem2.utterances[0].id == rem_sub.id
    assert enr_rem2.header.options["source_units"][str(enr_rem2.utterances[1].id)]["source_utterance_ids"] == []
    assert [f.utterance_id for f in enr_rem2.flags if f.reason.startswith("no-speech-low-logprob:")] == [
        enr_rem2.utterances[1].id
    ]

    # 4. Identical text at different occurrences (equal coarse timestamps): recovered row 0 never steals row 2's UID.
    plan_dup, map_dup = fixture([Classification.SPEECH, Classification.SPEECH])
    dup_regions = tuple(replace(r, start=i * 8, end=(i + 1) * 8) for i, r in enumerate(map_dup.regions))
    map_dup = replace(map_dup, duration=16, regions=dup_regions)
    dup_chunks = (
        replace(plan_dup.chunks[0], core_start=0, core_end=8, input_start=0, input_end=9),
        replace(plan_dup.chunks[1], core_start=8, core_end=16, input_start=7, input_end=16),
    )
    plan_dup = replace(plan_dup, samples=1600, chunks=dup_chunks)
    da, db = dup_chunks
    filler = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen"
    rows_dup = [
        start(da), segment(da, left, start=None, end=None), end(da),
        start(db), segment(db, "telling you what it thinks", start=None, end=None),
        segment(db, filler, start=None, end=None),
        segment(db, "telling you what it thinks", start=None, end=None),
        segment(db, r1_text, start=None, end=None), end(db),
    ]
    src_dup = disk_reload(projection(plan_dup, map_dup, rows_dup))
    raw_dup = projection(plan_dup, map_dup, rows_dup, text_ownership=False)
    assert [u.text for u in src_dup.utterances] == [left, filler, "telling you what it thinks", r1_text]
    dup_filler, dup_second, dup_sub = src_dup.utterances[1], src_dup.utterances[2], src_dup.utterances[3]
    cand_dup = projection(plan_dup, map_dup, [
        start(da), segment(da, left, words=align_words(left, [0.2, 0.4, 8.1, 8.2, 8.3, 8.4, 8.5]),
                           timing_origin="aligned", word_joiner=" "), end(da),
        *rows_dup[3:],
    ], text_ownership=False)
    merged_dup = merge_timing(src_dup, cand_dup, aligned_windows=(da.id,), raw_source=raw_dup, plan=plan_dup)
    assert [u.text for u in merged_dup.utterances] == [
        "An example", "telling you what it thinks", filler, "telling you what it thinks", r1_text,
    ]
    assert merged_dup.utterances[1].id != dup_second.id
    assert merged_dup.utterances[2].id == dup_filler.id
    assert merged_dup.utterances[3].id == dup_second.id
    assert merged_dup.utterances[4].id == dup_sub.id
    assert merged_dup.header.options["source_units"][str(merged_dup.utterances[1].id)]["source_utterance_ids"] == []

    # Identical trimmed-to-same-text rows: changing row 0 cites only row 0, preserving row 1's UID and marker flag.
    rows_same = [
        start(a), segment(a, left, start=None, end=None), end(a),
        start(b), segment(b, f"telling you what it thinks {r1_text}", start=None, end=None),
        segment(b, r1_text, start=None, end=None), end(b),
    ]
    src_same = disk_reload(projection(plan, speech_map, rows_same))
    raw_same = projection(plan, speech_map, rows_same, text_ownership=False)
    same0, same1 = src_same.utterances[1], src_same.utterances[2]
    assert same0.text == same1.text == r1_text and (same0.start, same0.end) == (same1.start, same1.end)
    merged_same = merge_timing(src_same, cand, aligned_windows=(a.id,), raw_source=raw_same, plan=plan)
    assert [u.text for u in merged_same.utterances] == ["An example telling you what", f"it thinks {r1_text}", r1_text]
    assert merged_same.utterances[1].id != same0.id and merged_same.utterances[2].id == same1.id
    assert merged_same.header.options["source_units"][str(merged_same.utterances[1].id)]["source_utterance_ids"] == [
        str(same0.id)
    ]
    assert [f.utterance_id for f in merged_same.flags if f.reason.startswith("marker-phrase:")] == [same1.id]

    # 5. Earlier trimmed row preserved across subsequent enrichments while sibling changes on the other boundary.
    plan3, map3 = fixture([Classification.SPEECH] * 3)
    w0, w1, w2 = plan3.chunks
    w0_t = "An example telling you what it thinks"
    w1_r0 = "telling you what it thinks middle."
    w1_r1 = "alpha beta gamma delta"
    w2_t = "alpha beta gamma delta ending"
    rows3 = [
        start(w0), segment(w0, w0_t, start=None, end=None), end(w0),
        start(w1), segment(w1, w1_r0, start=None, end=None), segment(w1, w1_r1, start=None, end=None), end(w1),
        start(w2), segment(w2, w2_t, start=None, end=None), end(w2),
    ]
    src3 = disk_reload(projection(plan3, map3, rows3))
    raw3 = projection(plan3, map3, rows3, text_ownership=False)
    assert [u.text for u in src3.utterances] == [w0_t, "middle.", w1_r1, "ending"]
    s3_mid, s3_tail = src3.utterances[1], src3.utterances[2]
    cand3_p1 = projection(plan3, map3, [
        *rows3[:7],
        start(w2), segment(w2, w2_t, words=align_words(w2_t, [0.1, 0.3, 1.2, 1.5, 1.8]),
                           timing_origin="aligned", word_joiner=" "), end(w2),
    ], text_ownership=False)
    enr3_p1 = merge_timing(src3, cand3_p1, aligned_windows=(w2.id,), raw_source=raw3, plan=plan3)
    assert [u.text for u in enr3_p1.utterances] == [w0_t, "middle.", "alpha beta", "gamma delta ending"]
    assert enr3_p1.utterances[1].id == s3_mid.id
    p1_tail = enr3_p1.utterances[2]
    assert p1_tail.id != s3_tail.id
    assert enr3_p1.header.options["source_units"][str(p1_tail.id)]["source_utterance_ids"] == [str(s3_tail.id)]
    cand3_p2 = projection(plan3, map3, [
        start(w0), segment(w0, w0_t, words=align_words(w0_t, [0.2, 0.4, 0.6, 0.8, 1.0, 2.2, 2.4]),
                           timing_origin="aligned", word_joiner=" "), end(w0),
        *rows3[3:],
    ], text_ownership=False)
    enr3_p2 = merge_timing(disk_reload(enr3_p1), cand3_p2, aligned_windows=(w0.id,), raw_source=raw3, plan=plan3)
    assert [u.text for u in enr3_p2.utterances] == ["An example telling you what", "it thinks middle.", "alpha beta", "gamma delta ending"]
    assert enr3_p2.utterances[1].id != s3_mid.id
    assert enr3_p2.header.options["source_units"][str(enr3_p2.utterances[1].id)]["source_utterance_ids"] == [str(s3_mid.id)]
    assert enr3_p2.utterances[2].id == p1_tail.id
    assert enr3_p2.header.options["source_units"][str(p1_tail.id)]["source_utterance_ids"] == [str(s3_tail.id)]

    # 6. Ambiguous identical text without position/cut proof refuses to guess unique ancestry from text alone.
    ambig_b = [dict(src_dup.header.options["chunk_text_overlap"]["boundaries"][0])]
    ambig_b[0].pop("right_prefix_characters", None)
    ambig_b[0].pop("removed_right_prefix", None)
    ambig_b[0]["normalized_units"] = ["unrelated", "tokens"]
    ambig_src = replace(src_dup, header=replace(src_dup.header, options={
        **src_dup.header.options,
        "chunk_text_overlap": {**src_dup.header.options["chunk_text_overlap"], "boundaries": ambig_b},
    }))
    # Re-create with only original source_overlap kept so reconciliation still runs while active cut cannot replay.
    ambig_b[0]["source_overlap"] = {
        "owner": da.id, "language": None, "normalized_units": ["telling", "you", "what", "it", "thinks"],
        "left_trailing_units": 0, "right_leading_units": 0,
    }
    ambig_merged = merge_timing(ambig_src, cand_dup, aligned_windows=(da.id,), raw_source=raw_dup, plan=plan_dup)
    assert all(u.id not in {dup_filler.id, dup_second.id, dup_sub.id} for u in ambig_merged.utterances[1:])
    for u in ambig_merged.utterances[1:]:
        assert ambig_merged.header.options["source_units"][str(u.id)]["source_utterance_ids"] == [
            str(dup_filler.id), str(dup_second.id), str(dup_sub.id),
        ]

    # 7. source-is-raw in a partly changed window mints a fresh UID for the changed row and keeps the unchanged row's UID/flags.
    sr_rows = [
        start(a), segment(a, r1_text, start=None, end=None, no_speech_prob=0.9, avg_logprob=-2.0),
        segment(a, "An example telling you what it thinks", start=None, end=None, no_speech_prob=0.9, avg_logprob=-2.0), end(a),
        start(b), segment(b, b_text, start=None, end=None), end(b),
    ]
    sr_cut = projection(plan, speech_map, sr_rows)
    sr_raw = projection(plan, speech_map, sr_rows, text_ownership=False)
    src_raw_only = replace(sr_raw, header=replace(sr_raw.header, options={
        **sr_raw.header.options,
        "chunk_text_overlap": {
            **sr_cut.header.options["chunk_text_overlap"],
            "boundaries": [{
                "left": a.id, "right": b.id,
                "rule": sr_cut.header.options["chunk_text_overlap"]["boundaries"][0]["rule"],
                "shared_input_seconds": 2.0, "merged": False,
                "reason": "missing-incomplete-or-timed-output", "retained_left_units": 5,
                "source_overlap": {
                    k: sr_cut.header.options["chunk_text_overlap"]["boundaries"][0][k]
                    for k in ("owner", "language", "normalized_units", "left_trailing_units",
                              "right_leading_units", "left_tail", "removed_right_prefix", "right_prefix_characters")
                },
            }],
        },
    }))
    sr_sub, sr_tail = src_raw_only.utterances[0], src_raw_only.utterances[1]
    cand_sr = projection(plan, speech_map, [
        start(a), segment(a, r1_text, start=None, end=None),
        segment(a, "An example telling you what it thinks", start=None, end=None), end(a),
        start(b), segment(b, b_text, words=align_words(b_text, [0.1, 0.2, 0.3, 1.4, 1.5, 1.7, 1.9]),
                          timing_origin="aligned", word_joiner=" "), end(b),
    ], text_ownership=False)
    merged_sr = merge_timing(src_raw_only, cand_sr, aligned_windows=(b.id,), raw_source=src_raw_only, plan=plan)
    assert [u.text for u in merged_sr.utterances] == [r1_text, "An example telling you what", "it thinks next example"]
    assert merged_sr.utterances[0].id == sr_sub.id and merged_sr.utterances[1].id != sr_tail.id
    assert merged_sr.header.options["source_units"][str(merged_sr.utterances[1].id)]["source_utterance_ids"] == [str(sr_tail.id)]
    assert {f.utterance_id for f in merged_sr.flags if f.reason.startswith("no-speech-low-logprob:")} == {
        sr_sub.id, merged_sr.utterances[1].id,
    }
    assert len([f for f in merged_sr.flags if f.reason.startswith("no-speech-low-logprob:")]) == 2

    # 8. Legal split, merge, and regroup fall back to window-level ancestry instead of forcing false 1-to-1 parentage.
    split_raw = projection(plan, speech_map, [
        start(a), segment(a, left, start=None, end=None), end(a),
        start(b), segment(b, "telling you what it thinks middle.", start=None, end=None),
        segment(b, "next part", start=None, end=None), end(b),
    ], text_ownership=False)
    split_src = disk_reload(projection(plan, speech_map, [
        start(a), segment(a, left, start=None, end=None), end(a),
        start(b), segment(b, "telling you what it thinks middle. next part", start=None, end=None), end(b),
    ]))
    merged_split = merge_timing(split_src, cand, aligned_windows=(a.id,), raw_source=split_raw, plan=plan)
    for u in merged_split.utterances[1:]:
        assert merged_split.header.options["source_units"][str(u.id)]["source_utterance_ids"] == [
            str(split_src.utterances[1].id)
        ]
    merge_raw = projection(plan, speech_map, [
        start(a), segment(a, left, start=None, end=None), end(a),
        start(b), segment(b, "telling you what it thinks middle. next part", start=None, end=None), end(b),
    ], text_ownership=False)
    merge_src = disk_reload(projection(plan, speech_map, [
        start(a), segment(a, left, start=None, end=None), end(a),
        start(b), segment(b, "telling you what it thinks middle.", start=None, end=None),
        segment(b, "next part", start=None, end=None), end(b),
    ]))
    merged_join = merge_timing(merge_src, cand, aligned_windows=(a.id,), raw_source=merge_raw, plan=plan)
    assert merged_join.header.options["source_units"][str(merged_join.utterances[1].id)]["source_utterance_ids"] == [
        str(merge_src.utterances[1].id), str(merge_src.utterances[2].id),
    ]
    regroup_src_rows = [
        start(a), segment(a, left, start=None, end=None), end(a),
        start(b), {**segment(b, "telling you what it thinks middle. next", start=None, end=None), "segment_index": 0},
        {**segment(b, "part", start=None, end=None), "segment_index": 1}, end(b),
    ]
    regroup_raw_rows = [
        start(a), segment(a, left, start=None, end=None), end(a),
        start(b), {**segment(b, "telling you what it thinks middle.", start=None, end=None), "segment_index": 0},
        {**segment(b, "next part", start=None, end=None), "segment_index": 1}, end(b),
    ]
    regroup_src = disk_reload(projection(plan, speech_map, regroup_src_rows))
    regroup_raw = projection(plan, speech_map, regroup_raw_rows, text_ownership=False)
    merged_regroup = merge_timing(regroup_src, cand, aligned_windows=(a.id,), raw_source=regroup_raw, plan=plan)
    for u in merged_regroup.utterances[1:]:
        assert merged_regroup.header.options["source_units"][str(u.id)]["source_utterance_ids"] == [
            str(regroup_src.utterances[1].id), str(regroup_src.utterances[2].id),
        ]

    # 9. Matching fragment_indices on cloud-turns regrouped rows proves per-row identity even when boundary cut chars are omitted.
    frag_rows = [
        start(a), segment(a, left, start=None, end=None), end(a),
        start(b), segment(b, r0_text, start=None, end=None, fragment_indices=[0, 2]),
        segment(b, r1_text, start=None, end=None, fragment_indices=[1, 3]), end(b),
    ]
    frag_src = disk_reload(projection(plan, speech_map, frag_rows))
    frag_raw = projection(plan, speech_map, frag_rows, text_ownership=False)
    frag_b = [dict(frag_src.header.options["chunk_text_overlap"]["boundaries"][0])]
    frag_b[0].pop("right_prefix_characters", None)
    frag_b[0].pop("removed_right_prefix", None)
    frag_b[0]["normalized_units"] = ["unrelated", "tokens"]
    frag_b[0]["source_overlap"] = {
        "owner": a.id, "language": None, "normalized_units": ["telling", "you", "what", "it", "thinks"],
        "left_trailing_units": 0, "right_leading_units": 0,
    }
    frag_src_stripped = replace(frag_src, header=replace(frag_src.header, options={
        **frag_src.header.options,
        "chunk_text_overlap": {**frag_src.header.options["chunk_text_overlap"], "boundaries": frag_b},
    }))
    frag_merged = merge_timing(frag_src_stripped, cand, aligned_windows=(a.id,), raw_source=frag_raw, plan=plan)
    assert frag_merged.utterances[2].id == frag_src.utterances[2].id
    assert frag_merged.header.options["source_units"][str(frag_merged.utterances[2].id)]["fragment_indices"] == [1, 3]
    assert frag_merged.header.options["source_units"][str(frag_merged.utterances[1].id)]["source_utterance_ids"] == [
        str(frag_src.utterances[1].id)
    ]
