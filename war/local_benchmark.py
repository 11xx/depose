#!/usr/bin/env python3
"""Qualification matrix over private, independently annotated audio."""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import itertools
import json
import platform
import re
import sys
import time
import tomllib
from contextlib import ExitStack
from pathlib import Path

from depose.acquire import acquire_local
from depose.domain import EngineLimits, IdKind, OpaqueId, Producer, ProviderFailure
from depose.evidence import EvidenceWriter
from depose.local.assets import LocalError
from depose.local.launch import launch_worker
from depose.local.models import verify_model
from depose.local.preflight import preflight
from depose.local.worker import DECODING, WORKER_SCHEMA
from depose.local.families import compute_types
from depose.prepare import prepare_audio
from depose.region_policy import RegionPolicy
from depose.segment import plan_chunks, segment_audio
from depose.stage_tools import subprocess_runner

from local_corpus import LANGUAGES, load_corpus, number
from local_resources import ResourceSampler
from local_scores import percentile, rate, score
from local_slices import recording_windows, slice_reference

REPOSITORY = Path(__file__).resolve().parent.parent
PRODUCER = Producer("ai-transcribe.local-benchmark", "1")
SCHEMA = "ai-transcribe-local-benchmark/5"


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def variants(settings):
    if settings.get("engine", "faster-whisper") != "faster-whisper":
        raise ValueError("only the owned faster-whisper engine is supported")
    if type(settings.get("batch_size", 1)) is not int or settings.get("batch_size", 1) != 1:
        raise ValueError("the worker benchmark requires batch_size 1")
    profile = settings.get("profile", "cuda")
    if profile not in ("cuda", "cpu"):
        raise ValueError("profile must be cuda or cpu")
    models = settings.get("models", ["large-v3", "turbo"])
    computes = settings.get("compute_types", list(compute_types("faster-whisper", profile)))
    if "routes" in settings:
        raise ValueError("use arms with a transcription route and explicit passes")
    if (not isinstance(models, list) or any(not isinstance(model, str) or not model for model in models)
            or not isinstance(computes, list) or not computes
            or any(compute not in compute_types("faster-whisper", profile) for compute in computes)):
        raise ValueError("models must be names/digests and compute_types must match the profile")
    repeats = settings.get("repeats", 3)
    if type(repeats) is not int or not 1 <= repeats <= 100:
        raise ValueError("repeats must be an integer from 1 to 100")
    number(settings.get("sample_interval_seconds", .5), "sample interval", positive=True)
    arms = settings.get("arms", [{"id": "whisper", "route": "local:faster-whisper", "models": models,
                                  "compute_types": computes}])
    if not isinstance(arms, list) or not arms:
        raise ValueError("arms must contain at least one arm")
    result, seen = [], set()
    for arm in arms:
        if not isinstance(arm, dict) or set(arm) - {"id", "route", "models", "compute_types", "passes", "bundles",
                                                   "region_policies", "region_options"}:
            raise ValueError("unknown arm option")
        identifier = arm.get("id")
        if (not isinstance(identifier, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", identifier)
                or identifier in seen or identifier == "whisper-auditor"):
            raise ValueError("arm IDs must be unique safe names")
        seen.add(identifier)
        route = arm["route"]
        engine = {"local:faster-whisper": "faster-whisper", "local:cohere-transcribe": "cohere-transcribe",
                  "retained:cloud": "retained-cloud"}.get(route)
        cloud = route.startswith(("openrouter:", "openai:"))
        if cloud:
            from depose.surface import route_selector

            engine, cloud_model, _ = route_selector(route)
        if engine is None:
            raise ValueError("arm route must name an owned local engine, retained:cloud or a catalog cloud route")
        passes = arm.get("passes", [])
        if passes not in ([], ["qwen3-align"]) or engine == "faster-whisper" and passes:
            raise ValueError("passes accepts qwen3-align; faster-whisper uses native timing")
        if cloud and ("models" in arm or "bundles" in arm):
            raise ValueError("cloud arms select their model in route and do not consume retained bundles")
        arm_models = [cloud_model] if cloud else arm.get("models", ["large-v3", "turbo"]) if engine == "faster-whisper" else [engine]
        alignment_engine = "qwen3-align" if engine == "retained-cloud" or cloud else engine
        arm_computes = arm.get("compute_types", computes if engine == "faster-whisper" else
                               ["none"] if cloud and not passes else list(compute_types(alignment_engine, profile)))
        allowed = ("none",) if cloud and not passes else compute_types(alignment_engine, profile)
        if (not isinstance(arm_models, list) or not arm_models or any(not isinstance(m, str) or not m for m in arm_models)
                or not isinstance(arm_computes, list) or not arm_computes or any(c not in allowed for c in arm_computes)):
            raise ValueError("invalid arm models or compute_types")
        bundles = arm.get("bundles", {})
        if not isinstance(bundles, dict) or any(not isinstance(k, str) or not isinstance(v, str) or not v for k, v in bundles.items()):
            raise ValueError("retained bundles must map recording IDs to bundle directories")
        modes = arm.get("region_policies", settings.get("region_policies", ["off"]))
        if not isinstance(modes, list) or not modes or any(mode not in ("off", "observe", "gate") for mode in modes):
            raise ValueError("region_policies must be a nonempty list of off, observe or gate")
        if not isinstance(settings.get("region_options", {}), dict) or not isinstance(arm.get("region_options", {}), dict):
            raise ValueError("region_options must be a table")
        options = {**settings.get("region_options", {}), **arm.get("region_options", {})}
        if set(options) - {"vocal_threshold", "min_skip_seconds", "bridge_seconds", "padding_seconds"}:
            raise ValueError("unknown benchmark region option")
        provider = settings.get("region_provider", "phonotope")
        for mode in modes:
            RegionPolicy(mode=mode, provider=provider, **options)
        result.extend({"arm": identifier, "engine": engine, "model": model, "route": route, "passes": passes,
                       "region_policy": RegionPolicy(mode=mode, provider=provider, **options).to_dict(),
                       "compute_type": compute, "profile": profile, "batch_size": 1, "repeat": repeat,
                       **({"bundles": bundles} if engine == "retained-cloud" else {})}
                      for model, compute, repeat, mode in itertools.product(dict.fromkeys(arm_models), dict.fromkeys(arm_computes),
                                                                           range(1, repeats + 1), dict.fromkeys(modes)))
    if any(v["region_policy"]["mode"] != "off" and v["engine"] != "retained-cloud" for v in result):
        for repeat in range(1, repeats + 1):
            if not any(v["engine"] == "faster-whisper" and v["model"] == "large-v3" and v["repeat"] == repeat
                       and v["region_policy"]["mode"] == "off" for v in result):
                result.append({"arm": "whisper-auditor", "engine": "faster-whisper", "model": "large-v3",
                    "route": "local:faster-whisper", "passes": [], "compute_type": compute_types("faster-whisper", profile)[0], "profile": profile,
                    "batch_size": 1, "repeat": repeat, "auditor_only": True,
                    "region_policy": RegionPolicy(mode="off", provider=provider).to_dict()})
    return result


def asset_key(variant):
    return variant["engine"], variant["model"], variant["profile"], tuple(variant["passes"])


def reported_model(report):
    variant = report["variant"]
    return (report.get("retained_source") or {}).get("route", variant["route"]
        if variant.get("engine") in ("openai", "openrouter") else variant["model"])


def lifted_words(records, reference):
    chunks, result = {}, []
    for record in records:
        if record["record"] == "chunk-start":
            chunks[record["chunk"]["id"]] = record
        elif record["record"] == "segment":
            chunk = chunks[record["chunk"]["id"]]
            native = record["native"]
            offset = chunk["sample_start"] / reference.sample_rate
            words = native.get("words") or [{"word": native["text"], "start": native["start"], "end": native["end"]}]
            for word in words:
                start, end = offset + word["start"], offset + word["end"]
                if chunk["bounds"]["core_start"] <= (start + end) / 2 < chunk["bounds"]["core_end"]:
                    result.append({"text": word["word"],
                                   "start": reference.clock.offset + start * reference.sample_rate * reference.clock.rate,
                                   "end": reference.clock.offset + end * reference.sample_rate * reference.clock.rate,
                                   "timing": "word" if native.get("words") else "segment",
                                   "chunk_id": record["chunk"]["id"]})
    return sorted(result, key=lambda word: (word["start"], word["end"]))


def read_records(path):
    records, error = [], None
    if not path.exists():
        return records, "worker output unavailable"
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
            if record.get("schema") != WORKER_SCHEMA or not isinstance(record.get("record"), str):
                raise ValueError("invalid worker record")
            records.append(record)
        except ValueError as exc:
            error = str(exc)
            break
    return records, error


def run_attempt(clip, variant, assets, reference, plan, directory, settings, preparation,
                *, paths=None, launcher=launch_worker, sampler_factory=ResourceSampler, writer=None, segmentation=None,
                runner=subprocess_runner):
    if variant["engine"] in ("openai", "openrouter"):
        from cloud_benchmark import run_cloud

        return run_cloud(clip, variant, assets, reference, plan, directory, settings, preparation,
                         paths=paths, launcher=launcher, sampler_factory=sampler_factory,
                         writer=writer, segmentation=segmentation, runner=runner)
    if variant["engine"] in ("cohere-transcribe", "retained-cloud"):
        from local_route import run_passes

        return run_passes(clip, variant, assets, reference, plan, directory, settings, preparation,
                            paths=paths, launcher=launcher, sampler_factory=sampler_factory,
                            writer=writer, segmentation=segmentation, runner=runner)
    directory.mkdir()
    request = plan.worker_request(reference, language=LANGUAGES[clip["language"]])
    request_path, output_path = directory / "request.json", directory / "worker.jsonl"
    write_json(request_path, {"audio_path": str(request.audio_path), "language": request.language,
                              "decoding": request.decoding,
                              "chunks": [dataclasses.asdict(chunk) for chunk in request.chunks]})
    code, failure = None, None
    with sampler_factory(settings.get("sample_interval_seconds", .5)) as sampler:
        started = time.perf_counter()
        try:
            code = launcher(request_path, output_path, profile=variant["profile"],
                            model_digest=assets.model["manifest_digest"], model_name=variant["model"],
                            compute_type=variant["compute_type"], paths=paths)
        except (OSError, ValueError, LocalError) as exc:
            failure = exc.as_dict() if isinstance(exc, LocalError) else {"type": type(exc).__name__, "message": str(exc)}
        except KeyboardInterrupt:
            code, failure = 130, {"type": "KeyboardInterrupt", "message": "benchmark interrupted"}
        elapsed = time.perf_counter() - started
    records, record_error = read_records(output_path)
    terminal = next((record for record in reversed(records) if record["record"] == "terminal"), None)
    loaded = next((record for record in records if record["record"] in ("loaded", "load-failed")), {})
    audio = next((record for record in records if record["record"] == "audio"), {})
    ends = [record for record in records if record["record"] == "chunk-end"]
    complete = (code == 0 and not failure and not record_error and terminal is not None and records[-1] == terminal
                and terminal["status"] == "complete" and len(ends) == len(plan.plan.chunks)
                and terminal["completed_chunks"] == len(plan.plan.chunks)
                and all(end["status"] == "complete" for end in ends))
    inference = sum(end["inference_wall_seconds"] for end in ends) if ends else None
    words = lifted_words(records, reference)
    identity_matches = (loaded.get("device") == variant["profile"]
                        and loaded.get("compute_type") == variant["compute_type"]
                        and loaded.get("model_manifest_digest") == assets.model["manifest_digest"])
    status = "complete" if complete else "interrupted" if code == 130 else "failed"
    report = {"schema": SCHEMA, "recording": clip, "variant": variant,
              "observed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "manifest_sha256": preparation["manifest_sha256"],
              "runtime_identity_digest": assets.runtime["record"]["identity_digest"],
              "model_manifest_digest": assets.model["manifest_digest"],
              "host": {"platform": platform.platform(), "python": platform.python_version()},
              "resident_context": settings.get("resident_context", "unspecified"),
              "decoding": dict(DECODING), "status": status, "returncode": code,
              "error": failure or record_error or (terminal or {}).get("error") or (None if complete else "worker did not complete"),
              "worker_terminal": terminal, "loaded": loaded, "audio": audio,
              "preparation": preparation, "plan_id": str(plan.plan.id),
              "plan_record": plan.record.to_dict(), "reference_sha256": str(reference.content.sha256),
              "clock": reference.clock.to_dict(), "words": words,
              "wall_seconds": {"worker": elapsed, "load": loaded.get("load_wall_seconds"),
                               "decode": audio.get("decode_wall_seconds"), "inference": inference},
              "rtf": {"worker": elapsed / reference.duration,
                      "inference": inference / reference.duration if inference is not None else None,
                      "with_media_stages": (elapsed + preparation["wall_seconds"]) / reference.duration},
              "resources": sampler.report(), "scores": score(clip, words, timing_producer=variant["engine"]),
              "asr_seconds_dispatched": sum(r["sample_end"] - r["sample_start"] for r in records
                                            if r["record"] == "chunk-start") / reference.sample_rate,
              "passes": [{"kind": "transcribe", "route": variant["route"], "status": status}],
              "stages": [{"engine": "faster-whisper", "resources": sampler.report()}],
              "qualification_eligible": complete and identity_matches,
              "identity_matches_request": identity_matches}
    write_json(directory / "report.json", report)
    return report


def skipped_report(clip, variant, directory, preparation, reason, *, created=False):
    if not created:
        directory.mkdir()
    empty = {"rss": {"peak_bytes": None}, "vram": {"devices": {}}}
    report = {"schema": SCHEMA, "recording": clip, "variant": variant, "status": "skipped", "error": reason,
              "qualification_eligible": False, "identity_matches_request": False, "words": [],
              "scores": score({**clip, "reference_segments": [], "word_boundaries": []}, []),
              "asr_seconds_dispatched": 0,
              "wall_seconds": {"worker": None, "load": None, "decode": None, "inference": None},
              "rtf": {"worker": None}, "resources": empty, "preparation": preparation, "stages": [], "passes": []}
    write_json(directory / "report.json", report)
    return report


def resolve_assets(variant, paths):
    if variant["engine"] in ("openai", "openrouter"):
        return tuple(preflight(variant["profile"], verify_model(engine, paths=paths)["manifest_digest"],
                               paths=paths, engine=engine) for engine in variant["passes"])
    if variant["engine"] in ("cohere-transcribe", "retained-cloud"):
        engines = (["cohere-transcribe"] if variant["engine"] == "cohere-transcribe" else []) + variant["passes"]
        return tuple(preflight(variant["profile"], verify_model(engine, paths=paths)["manifest_digest"],
                               paths=paths, engine=engine) for engine in engines)
    model = verify_model(variant["model"], paths=paths)
    return preflight(variant["profile"], model["manifest_digest"], paths=paths)


def run_matrix(corpus, settings, output, *, paths=None, runner=subprocess_runner,
               launcher=launch_worker, sampler_factory=ResourceSampler, region_adapter=None,
               budget_usd=None, spend_ledger=None, http_transport=None):
    from local_regions import detect_regions, region_attempt, finish_region_audits

    matrix = variants(settings)
    cloud = any(v["engine"] in ("openai", "openrouter") for v in matrix)
    windows = recording_windows(corpus, settings, cloud=cloud)
    spend = None
    if cloud:
        from cloud_benchmark import SpendRun, estimates, ledger_total

        if budget_usd is None:
            raise ValueError("--run with cloud arms requires --budget-usd")
        spend = SpendRun(spend_ledger or output.parent / "spend.jsonl", budget_usd, http_transport)
        if spend.path.resolve().is_relative_to(output.resolve()):
            raise ValueError("persistent spend ledger must be outside the fresh results directory")
        estimates(matrix, windows)
        ledger_total(spend.path)
    assets = {}
    for variant in matrix:
        key = asset_key(variant)
        if key not in assets and variant["region_policy"]["mode"] == "off" and not variant.get("auditor_only"):
            assets[key] = resolve_assets(variant, paths)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "settings.json", settings)
    (output / "corpus.json").write_bytes(corpus["manifest_bytes"])
    reports = []
    with ExitStack() as stack:
        prepared = []
        for clip in windows:
            clip_directory = output / clip["id"]
            clip_directory.mkdir()
            started = time.perf_counter()
            writer = stack.enter_context(EvidenceWriter(clip_directory / "media",
                job_id=OpaqueId.mint(IdKind.JOB), producer=PRODUCER))
            acquired = acquire_local(Path(clip["path"]), writer, runner=runner)
            reference = stack.enter_context(prepare_audio(acquired, writer, work_directory=clip_directory,
                                                         retain_pcm=True, runner=runner))
            if abs(reference.duration - clip["source_duration"]) > max(.1, 1 / reference.sample_rate):
                raise ValueError("manifest duration disagrees with prepared audio by more than 0.1 seconds")
            if abs(reference.clock.offset - clip.get("source_start", 0.0)) > .1:
                raise ValueError("manifest source_start disagrees with the prepared source clock by more than 0.1 seconds")
            clip, reference = slice_reference(clip, reference, writer, clip_directory)
            segmentation = segment_audio(reference, writer)
            plan = plan_chunks(reference, segmentation, writer, limits=EngineLimits(Producer("faster-whisper", "1")))
            preparation = {"wall_seconds": time.perf_counter() - started, "evidence": "../media/manifest.json",
                           "manifest_sha256": hashlib.sha256(corpus["manifest_bytes"]).hexdigest(),
                           "speech_map_id": str(segmentation.speech_map.id)}
            regions, measurement = detect_regions(matrix, writer, reference, plan, segmentation, clip_directory,
                stack=stack, paths=paths, adapter=region_adapter, sampler_factory=sampler_factory,
                interval=settings.get("sample_interval_seconds", .5))
            preparation["regions"] = measurement
            preparation["wall_seconds"] += measurement["wall_seconds"]
            prepared.append((clip, writer, reference, plan, segmentation, regions, clip_directory, preparation))
        if spend:
            from cloud_benchmark import reserve_matrix

            reserve_matrix(spend, matrix, prepared, paths)
            settings = {**settings, "_cloud_run": spend}
        for clip, writer, reference, plan, segmentation, regions, clip_directory, preparation in prepared:
            clip_reports = []
            for index, variant in enumerate(matrix, 1):
                report = region_attempt(clip, variant, assets, reference, plan, segmentation, regions,
                    clip_directory / f"run-{index:03}", settings, preparation, paths=paths, launcher=launcher,
                    sampler_factory=sampler_factory, writer=writer, runner=runner)
                clip_reports.append(report)
                reports.append(report)
                write_summary(output / "summary.md", reports)
                if report["status"] == "interrupted":
                    finish_region_audits(clip_reports, clip_directory)
                    write_summary(output / "summary.md", reports)
                    writer.finish()
                    return reports
            finish_region_audits(clip_reports, clip_directory)
            write_summary(output / "summary.md", reports)
            writer.finish()
    return reports


def write_summary(path, reports):
    lines = ["# Local benchmark observations", "", "These measurements do not change catalog defaults.", "",
             "Timing basis is reported per attempt. Provisional comparisons measure agreement, not accuracy; self-reference is excluded.", "",
             "| Recording | Language | Arm | Policy | Model | Compute | Repeat | Status | Load s | Decode s | Infer s | Worker RTF | WER | CER | Whole text WER | Whole text CER | Omit | Insert | Loops | Silence | Timing basis | Timing p50/p95 s | Peak VRAM above baseline MiB | Peak RSS MiB |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    def cell(value):
        if value is None:
            return "unavailable"
        if isinstance(value, float):
            return f"{value:.4f}"
        return str(value).replace("|", "\\|").replace("\n", " ")
    for report in reports:
        scores, variant, wall = report["scores"], report["variant"], report["wall_seconds"]
        whole = scores.get("whole_recording", {})
        timing, controls = scores["timestamps"], scores["controls"]
        comparisons = dict(sorted(timing_comparisons(timing).items())) or {"none": timing}
        devices = report["resources"]["vram"]["devices"]
        vram = ", ".join(f"GPU {index}: {(device['peak_bytes'] - device['baseline_bytes']) / 1024**2:.1f}"
                         for index, device in devices.items()) or None
        rss = report["resources"]["rss"]["peak_bytes"]
        status = report["status"]
        if status == "complete" and not report["identity_matches_request"]:
            status += " (identity mismatch)"
        values = [report["recording"]["id"], report["recording"]["language"], variant.get("arm"),
                  variant.get("region_policy", {}).get("mode", "off"), reported_model(report),
                  variant["compute_type"], variant["repeat"], status, wall["load"], wall["decode"],
                  wall["inference"], report["rtf"]["worker"], (scores["wer"] or {}).get("rate"),
                  (scores["cer"] or {}).get("rate"), (whole.get("wer") or {}).get("rate"),
                  (whole.get("cer") or {}).get("rate"), scores["omissions"], scores["insertions"],
                  controls["repetition_loops"], controls["silence_hallucinations"], "; ".join(comparisons),
                  "; ".join(f"{cell(c['p50_seconds'])}/{cell(c['p95_seconds'])}" for c in comparisons.values()), vram,
                  rss / 1024**2 if rss is not None else None]
        lines.append("| " + " | ".join(map(cell, values)) + " |")
    for report in reports:
        if report["status"] == "skipped":
            v = report["variant"]
            lines.append(f"\nSkipped {cell(report['recording']['id'])}/{cell(v['arm'])}/{cell(v['region_policy']['mode'])}: {cell(report['error'])}")
    lines.extend(["", "## Per-language totals", "",
                  "Complete worker attempts with matching identities and attributed gate abstentions contribute. "
                  "Timing columns list one entry per reference basis, in the same order; bases are never pooled.", "",
                  "| Language | Arm | Policy | Model | Compute | Repeat | Eligible/attempted clips | WER | CER | Whole text clips | Whole text WER | Whole text CER | Timing basis | Timing matched/reference | Timing p50/p95 s |",
                  "|---|---|---|---|---|---:|---|---:|---:|---:|---:|---:|---|---|---|"])
    for group in language_totals(reports):
        timing = group["timestamps"]["comparisons"] or {"none": group["timestamps"]}
        values = [group["language"], group["arm"], group["region_policy"].get("mode", "off"), group["model"], group["compute_type"], group["repeat"],
                  f"{group['eligible_clips']}/{group['attempted_clips']}",
                  (group["wer"] or {}).get("rate"), (group["cer"] or {}).get("rate"),
                  group["whole_recording_clips"], (group["whole_recording"]["wer"] or {}).get("rate"),
                  (group["whole_recording"]["cer"] or {}).get("rate"),
                  "; ".join(timing), "; ".join(f"{t['matched_units']}/{t['reference_units']}" for t in timing.values()),
                  "; ".join(f"{cell(t['p50_seconds'])}/{cell(t['p95_seconds'])}" for t in timing.values())]
        lines.append("| " + " | ".join(map(cell, values)) + " |")
    lines.extend(["", "## Region audits per recording", "",
        "Pure non-vocal control acceptance: selected core time is at most the untrusted-frame floor per control, and inserted characters drop by at least 95% versus ungated transcription.", "",
        "The floor selects untrusted frames with trusted vocal scores zeroed, preserving run length, bridging, boundary padding and uncovered samples. Trusted vocal-presence vetoes do not inflate it. False-positive excess is selected core time minus the floor, clamped at zero.", "",
        "Selected core seconds count the selection map once, before chunk context. ASR input dispatched seconds are reported for information and include chunk context. Worker eligibility does not establish gate acceptance.", "",
        "Subtitle and auditor counts show contained/overlapping normalized units. Unavailable audits cannot qualify a gate.", "",
        "| Recording | Arm | Policy | Compute | Repeat | Selected core s | Untrusted-frame floor s | False-positive excess s | Uncovered detector tail s | Control core limit s | Core passes | ASR input dispatched s | Control inserted chars | Control loops | Subtitle skipped | Subtitle would skip | Whisper would skip |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---|---|---|"])
    def audit_cell(value):
        return f"{value['contained_units']}/{value['overlapping_units']}" if value is not None else "unavailable"
    for report in reports:
        if "region_metrics" not in report:
            continue
        v, m = report["variant"], report["region_metrics"]
        values = [report["recording"]["id"], v["arm"], v["region_policy"]["mode"], v["compute_type"], v["repeat"],
                  m["selected_core_seconds"], m.get("untrusted_frame_floor_seconds"), m.get("false_positive_excess_seconds"),
                  m["uncovered_detector_tail_seconds"], m["control_core_limit_seconds"], m.get("control_core_passes"),
                  m["asr_seconds_dispatched"], m["control_inserted_characters"], m["control_loops"],
                  audit_cell(m["subtitle_audit"]), audit_cell(m["would_skip_subtitle_audit"]), audit_cell(m["whisper_audit"])]
        lines.append("| " + " | ".join(map(cell, values)) + " |")
    lines.extend(["", "## Region totals per stratum", "",
        "Strata are language and each category tag; recordings with several tags appear in each. Diagnostics include partial worker output.", "",
        "| Language | Stratum | Arm | Policy | Model | Compute | Repeat | Eligible/observed/attempted | Core measurements and selected s | Floor measurements and s | Excess measurements and s | ASR input dispatched s | Control chars | Loops | Subtitle skipped audits and units | Whisper audits and units |",
        "|---|---|---|---|---|---|---:|---|---|---|---|---:|---:|---:|---|---|"])
    for group in stratum_totals(reports):
        subtitle, whisper = group["subtitle_audit"], group["whisper_audit"]
        values = [group["language"], group["stratum"], group["arm"], group["policy"], group["model"], group["compute_type"],
            group["repeat"], f"{group['eligible_clips']}/{group['observed_clips']}/{group['attempted_clips']}",
            f"{group['selected_core_available_clips']}: {cell(group['selected_core_seconds'])}",
            f"{group['untrusted_frame_floor_available_clips']}: {cell(group['untrusted_frame_floor_seconds'])}",
            f"{group['false_positive_excess_available_clips']}: {cell(group['false_positive_excess_seconds'])}",
            group["asr_seconds_dispatched"], group["control_inserted_characters"], group["control_loops"],
            f"{subtitle['available_clips']}: {subtitle['contained_units']}/{subtitle['overlapping_units']}",
            f"{whisper['available_clips']}: {whisper['contained_units']}/{whisper['overlapping_units']}"]
        lines.append("| " + " | ".join(map(cell, values)) + " |")
    clouds = cloud_totals(reports)
    if clouds:
        lines.extend(["", "## Cloud observations", "",
            "Reported costs take confirmed generation charges over response usage and are unavailable if any dispatched request lacks a confirmed charge. Conservative costs charge such a request its catalog estimate, as the spend ledger does. Catalog costs include chunk context; latency measures each transport call. Quality includes eligible attempts only.", "",
            "| Language | Arm | Route | Compute | Repeat | Policy | Eligible/attempted | WER | CER | Whole text clips | Whole text WER | Whole text CER | Reported USD | Conservative USD | Catalog USD dispatched | Reported/catalog USD per audio min | Request latency p50/p95 s | HTTP failures | Failed/skipped arms |",
            "|---|---|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---|"])
        for group in clouds:
            values = [group["language"], group["arm"], group["model"], group["compute_type"], group["repeat"],
                group["region_policy"].get("mode", "off"), f"{group['eligible_clips']}/{group['attempted_clips']}",
                (group["wer"] or {}).get("rate"), (group["cer"] or {}).get("rate"),
                group["whole_recording_clips"], (group["whole_recording"]["wer"] or {}).get("rate"),
                (group["whole_recording"]["cer"] or {}).get("rate"),
                group["provider_reported_cost_usd"], group["conservative_cost_usd"], group["catalog_cost_usd"],
                f"{cell(group['reported_usd_per_audio_minute'])}/{cell(group['catalog_usd_per_audio_minute'])}",
                f"{cell(group['latency_p50_seconds'])}/{cell(group['latency_p95_seconds'])}",
                group["http_failures"], f"{group['failed_arms']}/{group['skipped_arms']}"]
            lines.append("| " + " | ".join(map(cell, values)) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    path.with_suffix(".json").write_text(json.dumps({"schema": "ai-transcribe-local-benchmark-summary/4",
        "normalizations": sorted({r["scores"]["normalization"] for r in reports}),
        "languages": language_totals(reports), "strata": stratum_totals(reports), "cloud": clouds},
        ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def cloud_totals(reports):
    groups = {}
    for report in reports:
        v = report["variant"]
        if v.get("engine") not in ("openai", "openrouter"):
            continue
        key = (report["recording"]["language"], v["route"], v["arm"], v["compute_type"], v["repeat"],
               json.dumps(v["region_policy"], sort_keys=True), report["scores"]["normalization"])
        groups.setdefault(key, []).append(report)
    if not groups:
        return []
    from cloud_benchmark import charged
    result = []
    for selected in groups.values():
        group, = language_totals(selected)
        requests = [r for report in selected for r in report.get("cloud", {}).get("requests", [])]
        costs = [r["provider_reported_cost_usd"] for r in requests]
        reported = sum(costs) if costs and all(c is not None for c in costs) else None
        seconds = sum(r["audio_seconds"] for r in requests)
        catalog = sum(r["estimate_usd"] for r in requests)
        latencies = [r["wall_seconds"] for r in requests]
        group.update(provider_reported_cost_usd=reported, catalog_cost_usd=catalog,
            conservative_cost_usd=float(sum(charged(r) for r in requests)),
            dispatched_audio_seconds=seconds, requests=len(requests),
            reported_usd_per_audio_minute=reported / seconds * 60 if reported is not None and seconds else None,
            catalog_usd_per_audio_minute=catalog / seconds * 60 if seconds else None,
            latency_p50_seconds=percentile(latencies, .5), latency_p95_seconds=percentile(latencies, .95),
            http_failures=sum(report.get("cloud", {}).get("failures", 0) for report in selected),
            failed_arms=sum(report["status"] in ("failed", "interrupted") for report in selected),
            skipped_arms=sum(report["status"] == "skipped" for report in selected))
        result.append(group)
    return result


def stratum_totals(reports):
    groups = {}
    for report in reports:
        if "region_metrics" not in report:
            continue
        v, clip, metrics = report["variant"], report["recording"], report["region_metrics"]
        for tag in dict.fromkeys(clip.get("tags") or ["untagged"]):
            key = (clip["language"], tag, v["arm"], reported_model(report), v["compute_type"], v["repeat"],
                   json.dumps(v["region_policy"], sort_keys=True), report["scores"].get("normalization", "unknown"))
            group = groups.setdefault(key, {"language": key[0], "stratum": tag, "arm": v["arm"], "model": reported_model(report),
                "compute_type": v["compute_type"], "repeat": v["repeat"], "policy": v["region_policy"]["mode"],
                "region_policy": v["region_policy"], "normalization": key[-1],
                "attempted_clips": 0, "observed_clips": 0, "eligible_clips": 0,
                "selected_core_available_clips": 0, "selected_core_seconds": None,
                "untrusted_frame_floor_available_clips": 0, "untrusted_frame_floor_seconds": None,
                "false_positive_excess_available_clips": 0, "false_positive_excess_seconds": None,
                "asr_seconds_dispatched": 0, "control_inserted_characters": None, "control_loops": None,
                **{name: {"available_clips": 0, "contained_units": 0, "overlapping_units": 0}
                   for name in ("subtitle_audit", "would_skip_subtitle_audit", "whisper_audit")}})
            group["attempted_clips"] += 1
            group["eligible_clips"] += int(report["qualification_eligible"])
            group["asr_seconds_dispatched"] += metrics["asr_seconds_dispatched"]
            if metrics["selected_core_seconds"] is not None:
                group["selected_core_available_clips"] += 1
                group["selected_core_seconds"] = (group["selected_core_seconds"] or 0) + metrics["selected_core_seconds"]
            for name in ("untrusted_frame_floor", "false_positive_excess"):
                value = metrics.get(name + "_seconds")
                if value is not None:
                    group[name + "_available_clips"] += 1
                    group[name + "_seconds"] = (group[name + "_seconds"] or 0) + value
            if report["status"] == "skipped":
                continue
            group["observed_clips"] += 1
            for name in ("control_inserted_characters", "control_loops"):
                if metrics[name] is not None:
                    group[name] = (group[name] or 0) + metrics[name]
            for name in ("subtitle_audit", "would_skip_subtitle_audit", "whisper_audit"):
                if metrics[name] is not None:
                    group[name]["available_clips"] += 1
                    for count in ("contained_units", "overlapping_units"):
                        group[name][count] += metrics[name][count]
    return list(groups.values())


def language_totals(reports):
    groups = {}
    for report in reports:
        variant = report["variant"]
        policy = variant.get("region_policy", {})
        key = (report["recording"]["language"], reported_model(report), variant["compute_type"], variant["repeat"], variant.get("arm"),
               json.dumps(policy, sort_keys=True), report["scores"]["normalization"])
        group = groups.setdefault(key, {"language": key[0], "model": key[1], "compute_type": key[2],
                                        "repeat": key[3], "arm": key[4], "region_policy": policy, "normalization": key[-1],
                                        "attempted_clips": 0, "eligible_clips": 0,
                                        "wer": None, "cer": None,
                                        "whole_recording": {"wer": None, "cer": None}, "whole_recording_clips": 0,
                                        "timestamps": {"matched_units": 0, "reference_units": 0,
                                                       "boundary_errors_seconds": [], "comparisons": {}}})
        group["attempted_clips"] += 1
        if not report["qualification_eligible"]:
            continue
        group["eligible_clips"] += 1
        whole = report["scores"].get("whole_recording", {})
        group["whole_recording_clips"] += int(any(whole.get(metric) is not None for metric in ("wer", "cer")))
        for source, target in ((report["scores"], group), (whole, group["whole_recording"])):
            for metric in ("wer", "cer"):
                counts = source.get(metric)
                if counts is None:
                    continue
                if target[metric] is None:
                    target[metric] = {name: 0 for name in ("reference_units", "substitution", "deletion", "insertion")}
                for name in target[metric]:
                    target[metric][name] += counts[name]
        timing = report["scores"]["timestamps"]
        for basis, comparison in timing_comparisons(timing).items():
            for target in (group["timestamps"], group["timestamps"]["comparisons"].setdefault(
                    basis, {"matched_units": 0, "reference_units": 0, "boundary_errors_seconds": []})):
                for name in ("matched_units", "reference_units"):
                    target[name] += comparison[name]
                target["boundary_errors_seconds"].extend(comparison["boundary_errors_seconds"])
    for group in groups.values():
        for target in (group, group["whole_recording"]):
            for metric in ("wer", "cer"):
                if target[metric] is not None:
                    target[metric]["rate"] = rate(target[metric])
        timing = group["timestamps"]
        comparisons = timing["comparisons"] = dict(sorted(timing["comparisons"].items()))
        for comparison in comparisons.values():
            comparison["p50_seconds"] = percentile(comparison["boundary_errors_seconds"], .5)
            comparison["p95_seconds"] = percentile(comparison["boundary_errors_seconds"], .95)
        mixed = len(comparisons) > 1
        timing["p50_seconds"] = None if mixed else percentile(timing["boundary_errors_seconds"], .5)
        timing["p95_seconds"] = None if mixed else percentile(timing["boundary_errors_seconds"], .95)
        group["timing_basis"] = timing["basis"] = (next(iter(comparisons)) if len(comparisons) == 1
            else "mixed-reference-differences" if comparisons else "none")
    return list(groups.values())


def timing_comparisons(timing):
    """One attempt's timing per reference basis; scores that predate bases hold one legacy comparison."""
    if "comparisons" in timing:
        return timing["comparisons"]
    return {timing.get("basis", "unverified-reference-difference"): timing} if timing["reference_units"] else {}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Fresh private results directory")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("local_bench.toml"))
    parser.add_argument("--run", action="store_true", help="Execute selected arms using installed assets")
    parser.add_argument("--budget-usd", type=float, help="Total cloud spend ceiling, including the persistent ledger (at most 4)")
    parser.add_argument("--spend-ledger", type=Path, help="Persistent JSONL ledger; default: spend.jsonl beside results")
    args = parser.parse_args(argv)
    try:
        corpus = load_corpus(args.manifest, repository=REPOSITORY)
        settings = tomllib.loads(args.config.read_text())["settings"]
        matrix = variants(settings)
        output = args.output.resolve()
        if output.is_relative_to(REPOSITORY) and not output.is_relative_to(REPOSITORY / "war/runs"):
            raise ValueError("results must be outside the repository or under ignored war/runs")
        if output.exists():
            raise FileExistsError("results directory must not exist")
        cloud = any(v["engine"] in ("openai", "openrouter") for v in matrix)
        windows = recording_windows(corpus, settings, cloud=cloud)
        ledger = (args.spend_ledger or output.parent / "spend.jsonl").resolve()
        if cloud and ledger.is_relative_to(REPOSITORY) and not ledger.is_relative_to(REPOSITORY / "war/runs"):
            raise ValueError("spend ledger must be outside the repository or under ignored war/runs")
        if not args.run:
            from cloud_benchmark import estimates, ledger_total

            costs = estimates(matrix, windows)
            print(json.dumps({"recordings": len(windows), "matrix": matrix,
                              "attempts": len(windows) * len(matrix),
                              "slices": [{"recording": c["id"], **c["slice"]} for c in windows],
                              "cloud": {"estimates": costs, "estimate_usd": sum(c["estimate_usd"] for c in costs),
                                        "ledger_total_usd": float(ledger_total(ledger)) if cloud else 0,
                                        "spend_ledger": str(ledger)}}, indent=2))
            return 0
        reports = run_matrix(corpus, settings, output, budget_usd=args.budget_usd, spend_ledger=ledger)
        return 130 if any(report["status"] == "interrupted" for report in reports) else int(any(not report["qualification_eligible"] for report in reports))
    except (OSError, ValueError, KeyError, TypeError, LocalError, ProviderFailure) as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
