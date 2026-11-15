import json
from types import SimpleNamespace
import pytest
from ai_transcribe.domain import Reference, SampleClock, Sha256
from ai_transcribe.phonotope import _bundle, _map
from support.frame_parity_fixture import replay_native, synthetic_bundle
from support.phonotope_fixture import summary
import support


FIXTURE = json.loads((support.FIXTURES / "regions/frame-parity.json").read_text())


@pytest.fixture(params=FIXTURE["cases"], ids=lambda c: c["id"])
def native_case(request, tmp_path):
    case = request.param
    directory = tmp_path / "bundle"
    if "native_files" in case:
        replay_native(directory, case["native_files"])
    else:
        synthetic_bundle(directory, case)
    assert summary(directory) == case["summary"]
    descriptor = json.loads((directory / "evidence.json").read_bytes())["input"]
    reference = SimpleNamespace(samples=descriptor["samples"], sample_rate=descriptor["sample_rate"],
        duration=descriptor["samples"] / descriptor["sample_rate"],
        content=SimpleNamespace(sha256=Sha256.parse(descriptor["pcm_sha256"])),
        clock=SampleClock.from_dict(descriptor["clock"]), record=Reference("records/reference.json"))
    evidence, _, _ = _bundle(directory, case["summary"], reference)
    source = _map({p.name: p for p in directory.iterdir()}, evidence, reference, ())
    detected = SimpleNamespace(speech_map=source, record=Reference("records/detected.json"), directory=directory)
    return case, directory, reference, detected
