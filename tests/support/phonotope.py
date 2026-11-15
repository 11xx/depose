import os
import subprocess
from types import SimpleNamespace
from dataclasses import replace
from support.provider_surface import records
import sys
from pathlib import Path


from ai_transcribe.evidence import read_bytes
from ai_transcribe.domain import SpeechMap
from ai_transcribe.local.executable import register_executable


def executable(tmp_path, paths, mode):
    binary = tmp_path / "phonotope-example"
    body = read_bytes(Path(__file__).with_name("phonotope_fixture.py")).decode("utf-8")
    binary.write_text(f"#!{sys.executable}\n" + body + f"\nmain({mode!r})\n")
    binary.chmod(0o755)
    return register_executable("phonotope", binary, paths=paths)


def detection(directory):
    record = next(r for r in records(directory) if r.kind == "segmentation" and r.options.get("schema") == "phonotope-regions/1")
    return SpeechMap.from_dict(record.data["speech_map"])


def native_executable(version_timeout):
    binary = Path(os.environ["PHONOTOPE_BIN"]).absolute()
    version = subprocess.run([str(binary), "--version"], check=True, capture_output=True,
                             timeout=version_timeout).stdout.decode().strip()

    def run(arguments, *, timeout):
        return subprocess.run([str(binary), *arguments], check=True, capture_output=True, timeout=timeout)

    return SimpleNamespace(identity={"version": version}, run=run)


def retain_evidence_document(writer, body):
    from ai_transcribe.domain import Artifact, Sha256

    manifest = writer.finish()
    digest = Sha256.of(body)
    artifact = Artifact(f"files/sha256-{digest}.json", digest, len(body), "phonotope-evidence")
    (writer.directory / artifact.path).write_bytes(body)
    (writer.directory / "manifest.json").write_bytes(replace(manifest, files=(*manifest.files, artifact)).to_bytes())
