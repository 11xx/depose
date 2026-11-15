import sys
from pathlib import Path


from ai_transcribe.evidence import read_bytes
from ai_transcribe.domain import SpeechMap
from ai_transcribe.local.executable import register_executable
from support.provider_surface import records


def executable(tmp_path, paths, mode):
    binary = tmp_path / "phonotope-example"
    body = read_bytes(Path(__file__).with_name("phonotope_fixture.py")).decode("utf-8")
    binary.write_text(f"#!{sys.executable}\n" + body + f"\nmain({mode!r})\n")
    binary.chmod(0o755)
    return register_executable("phonotope", binary, paths=paths)


def detection(directory):
    record = next(r for r in records(directory) if r.kind == "segmentation" and r.options.get("schema") == "phonotope-regions/1")
    return SpeechMap.from_dict(record.data["speech_map"])
