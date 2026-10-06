"""Digest-bound source discovery and reference-audio reproduction."""
from __future__ import annotations

import json
import subprocess
import uuid
from pathlib import Path

from .domain import ProviderFailure, SampleClock, json_bytes
from .stage_tools import ByteObservation, invalid, observe, run, subprocess_runner


def subject(content):
    return {"platform": "ai-transcribe", "kind": "sources", "native_id": str(content.sha256)}


def validate_settings(value):
    if not isinstance(value, dict) or set(value) - {"retain_source", "custodian", "root", "archive_id"}:
        raise ValueError("custody: expected retain_source, custodian, root and archive_id")
    if "retain_source" in value and type(value["retain_source"]) is not bool:
        raise ValueError("custody.retain_source: expected boolean")
    connection = set(value) - {"retain_source"}
    if connection:
        if connection != {"custodian", "root", "archive_id"} or value["custodian"] != "mediahold":
            raise ValueError("custody: mediahold requires custodian, root and archive_id")
        if not isinstance(value["root"], str) or not Path(value["root"]).is_absolute():
            raise ValueError("custody.root: expected absolute archive path")
        try:
            if str(uuid.UUID(value["archive_id"])) != value["archive_id"]:
                raise ValueError()
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError("custody.archive_id: expected archive UUID") from exc
    return dict(value)


def _holdings(config, acquisition, expected, invoke):
    request = {"schema": "mediahold.request/1", "expected_archive_id": config["archive_id"],
        "caller_id": "ai-transcribe", "operation_key": f"resolve:{expected.sha256}",
        "subjects": [acquisition.data.get("custody_subject") or subject(expected)],
        "profile": None, "requirements": ["media"], "bounds": {}}
    result = invoke(["mediahold", "resolve", "--root", config["root"], "--request", "-", "--json"],
                    input=json_bytes(request), capture_output=True, check=False, timeout=30)
    envelope = json.loads(result.stdout)
    if result.returncode or envelope.get("schema") != "mediahold.result/1" or envelope.get("ok") is not True:
        raise ValueError(f"mediahold resolve failed (exit {result.returncode})")
    resolved = envelope["result"]
    if resolved["schema"] != "mediahold.resolve/1":
        raise ValueError("unsupported mediahold resolve schema")
    paths = []
    root = Path(config["root"])
    for item in resolved["items"]:
        if item["subject"] != request["subjects"][0]:
            raise ValueError("mediahold returned a different subject")
        for capture in item["captures"]:
            for artifact in capture["artifacts"]:
                if artifact["sha256"] != str(expected.sha256) or artifact["size"] != expected.bytes:
                    continue
                holding = artifact["holding"]
                locator = Path(holding["locator"])
                if holding["kind"] == "managed":
                    if locator.is_absolute() or ".." in locator.parts:
                        raise ValueError("mediahold managed locator escapes its root")
                    path = root / locator
                    if not path.resolve().is_relative_to(root.resolve()):
                        raise ValueError("mediahold managed locator escapes its root")
                elif holding["kind"] == "external" and locator.is_absolute():
                    path = locator
                else:
                    raise ValueError("invalid mediahold holding")
                paths.append(path)
    return paths


def resolve_source(directory, manifest, acquisition, work, *, source_path=None, custody=None,
                   runner=subprocess_runner, custodian_runner=subprocess.run):
    """Prefer a retained copy, then explicit path, custodian, local path and URL."""
    from .everyday import _artifact_bytes
    from .settings import read_settings

    expected = ByteObservation.from_dict(acquisition.data["observation"]["content"])
    tried = []

    def candidate(path, origin):
        path = Path(path).expanduser().absolute()
        try:
            actual = observe(path)
            if actual == expected:
                return path
            tried.append({"origin": origin, "path": str(path), "actual": actual.to_dict()})
        except ProviderFailure as exc:
            tried.append({"origin": origin, "path": str(path), "error": exc.problem.message})
        return None

    retained = next((a for a in manifest.files if str(a.sha256) == str(expected.sha256)
                     and a.bytes == expected.bytes), None)
    if retained:
        path = Path(work) / ("source" + Path(retained.path).suffix)
        path.write_bytes(_artifact_bytes(Path(directory), manifest, retained.path))
        found = candidate(path, "bundle")
        if found:
            return found
    if source_path is not None:
        found = candidate(source_path, "caller")
        if found:
            return found
    config = validate_settings(custody if custody is not None else read_settings().get("custody", {}))
    if config.get("custodian"):
        try:
            paths = _holdings(config, acquisition, expected, custodian_runner)
            if not paths:
                tried.append({"origin": "mediahold", "error": "no matching holding"})
            for path in paths:
                found = candidate(path, "mediahold")
                if found:
                    return found
        except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
            tried.append({"origin": "mediahold", "error": str(exc)})
    local = acquisition.options.get("local_path")
    if local:
        found = candidate(local, "recorded-local")
        if found:
            return found
    url = acquisition.options.get("url")
    if url:
        download = Path(work) / "reacquired"
        download.mkdir()
        argv = ["yt-dlp", "--ignore-config", "--no-playlist", "--no-simulate", "--no-overwrites",
                "--fixup", "never", "-f", acquisition.data["format_id"],
                "-o", str(download / "source.%(ext)s"), "--print", "after_move:filepath", "--", url]
        try:
            result = run(runner, argv)
            lines = result.stdout.decode().splitlines()
            if len(lines) != 1:
                raise ValueError("re-acquisition must return one media path")
            path = Path(lines[0]).absolute()
            if path.parent != download.absolute() or not path.name.startswith("source."):
                raise ValueError("re-acquisition returned an uncontained media path")
            found = candidate(path, "recorded-url")
            if found:
                return found
        except (ProviderFailure, OSError, ValueError, UnicodeError) as exc:
            tried.append({"origin": "recorded-url", "url": url, "error": str(exc)})
    raise invalid("source", "Source resolution refused: " + json.dumps(
        {"identity": expected.to_dict(), "container": acquisition.data["observation"]["container"],
         "tried": tried}, sort_keys=True))


def prepared_input(directory, manifest, records, preparation, work, **options):
    from .everyday import _artifact_bytes

    expected = ByteObservation.from_dict(preparation.data["input"])
    retained = next((a for a in manifest.files if str(a.sha256) == str(expected.sha256)
                     and a.bytes == expected.bytes), None)
    if retained:
        path = Path(work) / ("prepared" + Path(retained.path).suffix)
        path.write_bytes(_artifact_bytes(Path(directory), manifest, retained.path))
    else:
        linked = {r.path for r in preparation.references}
        acquisition = next((r for r in records if r.kind == "acquisition"
                            and f"records/{r.id}.json" in linked), None)
        rendition = next((r for r in records if r.kind == "retained-audio"
                         and f"records/{r.id}.json" in linked), None)
        if acquisition is None or rendition is None:
            raise invalid("source", "Preparation has no acquired source identity")
        source = resolve_source(directory, manifest, acquisition, work, **options)
        if rendition.options["policy"] == "native-opus":
            path = source
        else:
            argv = list(rendition.options["argv"])
            path = Path(work) / ("prepared" + Path(argv[-1]).suffix)
            argv[argv.index("-i") + 1], argv[-1] = str(source), str(path)
            run(options.get("runner", subprocess_runner), argv)
            if observe(source).to_dict() != acquisition.data["observation"]["content"]:
                raise invalid("source", "Resolved source changed during preparation")
    if observe(path) != expected:
        raise invalid("source", "Prepared media differs from recorded identity: " + json.dumps(expected.to_dict()))
    return path


def reference_audio(directory, manifest, records, preparation, work, **options):
    from .everyday import _artifact_bytes
    from .prepare import _decode_reports, _ffmpeg, _wav_samples

    data = preparation.data
    reference = Path(work) / "reference.wav"
    if data.get("pcm"):
        reference.write_bytes(_artifact_bytes(Path(directory), manifest, data["pcm"]["path"]))
    else:
        source = prepared_input(directory, manifest, records, preparation, work, **options)
        result = run(options.get("runner", subprocess_runner), _ffmpeg(source, reference, preparation.options["filters"],
                     ["-c:a", "pcm_s16le", "-ar", "16000", "-ac", "1"]))
        decoded, samples, _, _ = _decode_reports(result.stderr)
        clock = SampleClock(data["source_offset"] + decoded.offset, decoded.rate)
        if clock.to_dict() != data["clock"] or samples != data["samples"]:
            raise invalid("clock", "Reprepared audio does not reproduce the recorded source clock")
        if observe(source).to_dict() != data["input"]:
            raise invalid("source", "Prepared source changed during decoding")
    if observe(reference).to_dict() != data["output"] or _wav_samples(reference) != data["samples"]:
        raise invalid("reference_pcm", "Reused PCM must have the exact recorded digest and sample count")
    return reference
