"""An attributed region pass over the consumer's unchanged reference samples."""
from __future__ import annotations

import subprocess
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Protocol

from .domain import (Classification, ErrorCode, Problem, Processing, Producer, ProviderFailure,
                     Reference, ResultKind, SpeechMap, Status, Wire)
from .local.assets import LocalError, LocalPaths
from .local.executable import PinnedExecutable, verify_executable
from .passes import plan_pass, record_pass
from .prepare import PreparedAudio
from .phonotope import PhonotopeRegionsAdapter
from .segment import FixedSegmenter, SegmentedAudio, _same_reference, segment_audio_stage

OPTIONS = {"device": "cpu", "threads": 1}


class RegionAdapter(Protocol):
    def observe(self, reference: PreparedAudio, executable: PinnedExecutable, *,
                work_directory: Path, options: dict):
        """Yield retention effects and return a SpeechMap and optional scratch track path."""
        ...


@dataclass(frozen=True)
class RegionProvider(Wire):
    id: str
    executable: dict | None
    verification: dict | None


@dataclass(frozen=True)
class RegionPass:
    detected: SegmentedAudio | None
    entry: dict
    record: Reference
    problem: Problem | None
    integrity_failure: bool = False


@dataclass(frozen=True)
class ReturnedRegionMap:
    speech_map: SpeechMap

    def segment(self, reference):
        return self.speech_map


def classify_regions_stage(observations, prepared, planned, segmentation, *, provider="phonotope", paths=None,
                     adapter: RegionAdapter | None = None, work_directory):
    paths = paths or LocalPaths()
    executable, plan_ref, detected, problem = None, None, None, None
    selected = RegionProvider(f"local:{provider}", None, None)
    state, integrity_failure = Processing.UNAVAILABLE, False
    try:
        _same_reference(prepared, prepared.content.sha256, prepared.samples, prepared.sample_rate)
        executable = verify_executable(provider, paths=paths)
        selected = RegionProvider(f"local:{provider}", executable.identity, executable.verification)
        plan_ref = yield from plan_pass(observations, "classify-regions", selected, planned, segmentation, prepared,
                             options=OPTIONS)
        speech_map, vocal_path = yield from (adapter or PhonotopeRegionsAdapter()).observe(
            prepared, executable, work_directory=work_directory, options=dict(OPTIONS))
        current = verify_executable(provider, paths=paths)
        if current.identity != executable.identity:
            raise LocalError("executable-changed", "Executable registration changed during classification",
                             "Re-register the executable and submit a fresh request.")
        _same_reference(prepared, prepared.content.sha256, prepared.samples, prepared.sample_rate)
        speech_map = SpeechMap.from_bytes(speech_map.to_bytes())
        speech_map = replace(speech_map, references=tuple(dict.fromkeys((*speech_map.references, plan_ref))),
            options={**speech_map.options, "execution": OPTIONS,
                     "executable_identity_digest": executable.identity["identity_digest"]})
        detected = yield from segment_audio_stage(prepared, segmenter=ReturnedRegionMap(speech_map), vocal_path=vocal_path)
        state = Processing.SUCCEEDED
    except LocalError as exc:
        state = Processing.FAILED if exc.code == "regions-failed" else Processing.UNAVAILABLE
        problem = Problem.make(ErrorCode(exc.code), exc.detail,
            arguments={"provider": provider, "recovery": exc.recovery,
                       "request_changes": {"regions.requires_regions": False, "regions.mode": "off"}})
    except (ProviderFailure, ValueError, TypeError, AttributeError) as exc:
        state, integrity_failure = Processing.FAILED, True
        problem = exc.problem if isinstance(exc, ProviderFailure) else Problem.make(
            ErrorCode.INVALID_REQUEST, "Region adapter must return a valid map of the unchanged prepared audio",
            field="regions", arguments={"provider": provider, "integrity_reason": str(exc)})
    except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
        state = Processing.FAILED
        problem = Problem.make(ErrorCode.REGIONS_FAILED, "Region detector failed; audio remains selected",
            arguments={"provider": provider, "failure_type": type(exc).__name__,
                       "recovery": "Retry classification or submit with regions off.",
                       "request_changes": {"regions.requires_regions": False, "regions.mode": "off"}})
    if plan_ref is None:
        plan_ref = yield from plan_pass(observations, "classify-regions", selected, planned, segmentation, prepared, options=OPTIONS)
    if state is Processing.FAILED and not integrity_failure:
        fallback = FixedSegmenter(segmentation.speech_map.options["region_seconds"]).segment(prepared)
        fallback = replace(fallback, producer=Producer("ai-transcribe.region-fallback", "1"),
            references=(prepared.record, plan_ref),
            regions=tuple(replace(r, classification=Classification.UNKNOWN,
                                 selection_reason="detector failed: selected") for r in fallback.regions),
            options={**fallback.options, "detector_failure": problem.to_dict()})
        detected = yield from segment_audio_stage(prepared, segmenter=ReturnedRegionMap(fallback))
    partial = detected and any(p["outcome"]["status"] in ("failed", "unavailable")
                               for p in detected.speech_map.options.get("passes", []))
    status = Status(state, ResultKind.PARTIAL if state is Processing.SUCCEEDED and partial else
                   ResultKind.NONEMPTY if state is Processing.SUCCEEDED else ResultKind.NONE)
    entry, pass_ref = yield from record_pass(observations, "classify-regions", selected.id, planned, segmentation,
        status=status, consumed=(prepared.record, plan_ref), outputs=(detected.record,) if detected else (),
        problems=(problem,) if problem else ())
    return RegionPass(detected, entry, pass_ref, problem, integrity_failure)


@contextmanager
def classify_regions(writer, *args, work_directory, **options):
    """Keep the observed track available to consumers inside the returned scope."""
    from .pipeline.retention import persisted_observations, retain
    observations = persisted_observations(writer)
    with TemporaryDirectory(prefix="regions-", dir=work_directory) as scratch:
        yield retain(writer, classify_regions_stage(observations, *args, work_directory=Path(scratch), **options),
                     observations)
