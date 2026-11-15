import json
from dataclasses import replace
from pathlib import Path
import pytest
from support.catalog import OPENROUTER_MAI_2
from ai_transcribe.domain import Processing
from ai_transcribe.evidence import read_bytes
from ai_transcribe.provider import provide
from support.media_stages import FakeTools
from support.cloud_turns import ConfirmedMai
from support.provider_surface import records, summary
import support

FIXTURES = support.FIXTURES / "cloud"


@pytest.mark.parametrize("fixture,labelled", [("alternating-speakers", True), ("alternating-lines", False)])
@pytest.mark.parametrize("mode", ["optional", "prefer"])
def test_requested_speakers_are_exposed_and_their_absence_keeps_the_text(context, fixture, labelled, mode):
    # Rejects requested speakers left hidden on a capable route, or a missing label failing the transcript.
    request, policy, store = context
    request = replace(request, engine="openrouter", model=OPENROUTER_MAI_2.model, features={"speakers": mode})
    result = provide(request, store=store, policy=policy, runner=FakeTools(duration=20),
                     http_transport=ConfirmedMai(read_bytes(FIXTURES / f"{fixture}.json")))
    assert result.status.processing is Processing.SUCCEEDED, result.to_dict()
    directory = Path(request.bundle_dir)
    data = summary(directory)
    rows = [json.loads(line) for line in read_bytes(directory / data["projection"]["file"]).splitlines()]
    utterances = [r for r in rows if r["kind"] == "utterance"]
    assert utterances and all((u["speaker"] is not None) == labelled for u in utterances)
    assert (rows[0]["options"].get("speaker_scope") == "chunk-local") is labelled
    layers = next(r for r in records(directory) if r.kind == "evidence-layers").data["layers"]
    assert layers["speakers"]["state"] == ("available" if labelled else "failed")
    assert layers["speakers"]["requested"] == mode and result.status.result_kind.value == "nonempty"
