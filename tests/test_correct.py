from pathlib import Path
from ai_transcribe.convert import read_projection
from ai_transcribe.correct import correct
from ai_transcribe.domain import EvidenceRecord
from ai_transcribe.evidence import read_bytes
from support.correct import RULE, rules, transcribe, contribution
from support.correct import utterances


def test_timed_words_keep_ownership_order_speakers_timings_and_drop_text_confidence(context, tmp_path):
    """Only token text changes; corrected text names the transformation, not the recognizer, as its supplier."""
    source = transcribe(context, tmp_path)
    destination = Path(correct(source, rules(RULE), store=context[2]).data["bundle_dir"])
    selected = contribution(destination)
    before = utterances(destination, selected.data["projection"]["id"])
    after = utterances(destination, selected.data["correction"]["projection"]["id"])
    assert [u.id for u in after] == [u.id for u in before]
    for old, new in zip(before, after):
        assert (new.start, new.end, new.timing_origin, new.speaker, new.region_ids, new.labels) == (
            old.start, old.end, old.timing_origin, old.speaker, old.region_ids, old.labels)
        assert [(w.start, w.end, w.timing_origin) for w in new.words] == [(w.start, w.end, w.timing_origin) for w in old.words]
        assert [w.text for w in new.words] == [" Whisper then"]
    header = read_projection(destination, selected.data["correction"]["projection"]["id"])[0]
    units = EvidenceRecord.from_bytes(read_bytes(destination / header.options["layer_selection"]["path"])).data["units"]
    supplier = selected.data["correction"]["transformation"]
    assert all(u["text"] == supplier and [w["text"] for w in u["words"]] == [supplier] for u in units)
    assert all(u["timing"] != supplier and u["timing"]["path"] != header.options["correction"]["path"] for u in units)
    source_header = read_projection(destination, selected.data["projection"]["id"])[0]
    prior = EvidenceRecord.from_bytes(read_bytes(destination / source_header.options["layer_selection"]["path"])).data["units"]
    assert [u["timing"] for u in units] == [u["timing"] for u in prior]
    assert all(u["text"] != supplier for u in prior)
