"""The result document every `run` and `plan` returns, and what a person is shown of it."""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import groupby
from typing import Any, Literal

from .adapters.contract import join_utterances
from .domain import (ErrorCode, Problem, Processing, ProviderFailure, ResultKind, Sha256, Status, TimingOrigin,
                     Wire, absent_when_none)

SCHEMA = "ai-transcribe-result/1"
# A status, and the exit code a command that returns it ends with.
EXIT_CODES = {"succeeded": 0, "planned": 0, "failed": 1, "refused": 2, "partial": 3, "unavailable": 4, "cancelled": 130}
# Problems that refuse the input itself, before or instead of any work.
REFUSALS = frozenset({ErrorCode.INVALID_REQUEST, ErrorCode.UNKNOWN_KEY, ErrorCode.JOB_OUTDATED})


# The stages a run is timed by, in the order they happen; `total` is the whole call.
STAGES = ("acquire", "prepare", "regions", "identify-language", "transcribe", "align", "reconcile", "publish", "export",
          "total")


@dataclass(frozen=True)
class Cost(Wire):
    """US dollars: what planning estimated, and what the provider reported once it did."""
    estimated_usd: float | None = None
    reported_usd: float | None = None


@dataclass(frozen=True)
class Bundle(Wire):
    """The evidence bundle a run wrote."""
    path: str
    job_id: str
    bundle_id: str | None = None
    manifest_sha256: str | None = None


@dataclass(frozen=True)
class Segment(Wire):
    text: str
    start: float | None
    end: float | None
    timing_origin: TimingOrigin
    speaker: str | None = None


def segments(utterances):
    return tuple(Segment(row.text, row.start, row.end, row.timing_origin, row.speaker) for row in utterances)


def projection_text(header, utterances):
    if not header.options.get("verbatim_fragments"):
        return join_utterances(row.text for row in utterances)
    units = header.options.get("source_units", {})

    def verbatim_window(row):
        unit = units.get(str(row.id), {})
        return unit.get("window") if unit.get("verbatim_fragments") else None

    text = ""
    for window, group in groupby(utterances, key=verbatim_window):
        piece = "".join(row.text for row in group) if window else join_utterances(row.text for row in group)
        if text and piece and not (text[-1].isspace() or piece[0].isspace()):
            text += " "
        text += piece
    return text


@dataclass(frozen=True)
class Result(Wire):
    operation: str
    status: Literal["succeeded", "planned", "failed", "refused", "partial", "unavailable", "cancelled"]
    text: str | None = None
    layers: tuple[str, ...] = ()
    route: str | None = None
    reported_model: str | None = None
    cost: Cost = Cost()
    timings: dict[str, float] = field(default_factory=dict)
    problems: tuple[Problem, ...] = ()
    bundle: Bundle | None = None
    request_sha256: Sha256 | None = None
    policy_sha256: Sha256 | None = absent_when_none()
    plan: dict[str, Any] | None = None
    schema: Literal["ai-transcribe-result/1"] = SCHEMA
    segments: tuple[Segment, ...] | None = None
    language: str | None = None
    duration_seconds: float | None = None
    provider_inference_seconds: float | None = None
    partial: bool = False
    requested_route: str | None = None
    reused: bool = False
    layer_observations: dict[str, Any] | None = absent_when_none()
    dictionary_correction: dict[str, Any] | None = absent_when_none()

    coverage: dict[str, Any] | None = absent_when_none()
    export_path: str | None = absent_when_none()
    execution: dict[str, Any] | None = absent_when_none()
    diagnostics: tuple[str, ...] | None = absent_when_none()

    @property
    def exit_code(self) -> int:
        return EXIT_CODES[self.status]


def consensus(values):
    values = {value if isinstance(value, str) and value.strip() else None for value in values}
    return next(iter(values)) if len(values) == 1 else None


def reported_model(data, route):
    if route and route.startswith("local:"):
        from .adapters.local import observed_local_model
        parts = route.split(":", 3)
        if len(parts) == 4 and data.get("device") == parts[2] and data.get("model") == parts[3]:
            return observed_local_model(data)
        return None
    return consensus(item.get("reported_model") for item in data.get("requests", ())
                     if item.get("route") == route and item.get("status") == "succeeded")


def primary_reading(records):
    """Find the attribution and duration for a verified bundle's primary projection."""
    inventory = next((r for r in records if r.kind == "transcription-passes"), None)
    primary = inventory and next((entry for entry in inventory.data["passes"]
                                  if entry.get("projection_id") and
                                  entry["projection_id"] == inventory.options["primary_projection_id"]), None)
    inference = primary and primary["inference"] and next(
        (r.data for r in records if f"records/{r.id}.json" == primary["inference"]["path"]), None)
    duration = next((r.data["observation"]["duration"] for r in records if r.kind == "acquisition"), None)
    return primary, inference or {}, duration


def reading_language(data, header, records):
    """Return a single language supplied by the primary reading or its bound language pass."""
    from .adapters.fixture import BACKEND
    if data.get("route_kind") == BACKEND:
        return data.get("language")
    if data.get("route_kind") != "local":
        return consensus(item.get("language") for item in data.get("requests", ())
                         if item.get("status") == "succeeded")
    selected = header.options.get("layer_selection") if header else None
    selection = records.get(selected["path"]) if selected else None
    if selection:
        units = selection.data["units"]
        reference = consensus(unit["language"]["path"] if unit.get("language_basis") == "identified" else None
                              for unit in units)
        selected_pass = records.get(reference)
        if selected_pass:
            identified = next((record for ref in selected_pass.references
                               if (record := records.get(ref.path)) and record.kind == "language-identification"), None)
            if identified:
                if identified.status.processing is Processing.SUCCEEDED:
                    return consensus(window.get("language") for window in identified.data["windows"])
                return None
    return data.get("language")


def status_word(status: Status | None, problems=()) -> str:
    """The one word a result gives for a job's status and problems."""
    status = status or Status()
    if status.processing is Processing.CANCELLED:
        return "cancelled"
    if status.processing is Processing.UNAVAILABLE:
        return "unavailable"
    if status.result_kind is ResultKind.PARTIAL:
        return "partial"
    if any(problem.code in REFUSALS for problem in problems):
        return "refused"
    if status.processing is Processing.FAILED or problems:
        return "failed"
    return "succeeded"


def envelope_exit_code(envelope) -> int:
    """The exit code of a command that prints a job's envelope."""
    return EXIT_CODES[status_word(envelope.status, envelope.problems)]


def refused(operation: str, *problems: Problem) -> Result:
    """The result of a call that was not taken: `refused` for bad input, `failed` for anything else."""
    return Result(operation, "refused" if any(problem.code in REFUSALS for problem in problems) else "failed",
                  problems=tuple(problems))


def call_failure(operation: str, exc: BaseException) -> Result:
    """Render a handled call exception without changing its problem or exit code."""
    if isinstance(exc, KeyboardInterrupt):
        return Result(operation, "cancelled")
    if isinstance(exc, ProviderFailure):
        return refused(operation, exc.problem)
    if isinstance(exc, OSError):
        return refused(operation, Problem.make(ErrorCode.STORAGE_FAILURE, exc.strerror or type(exc).__name__,
                                               arguments={"operation": "store open"}))
    return refused(operation, Problem.make(ErrorCode.INVALID_REQUEST, str(exc), arguments={"operation": operation}))


def render(result: Result) -> tuple[str, str]:
    """What a person is shown of a result: the text for standard output, and the account for standard error."""
    lines = [f"depose: {problem.code.value}: {problem.message}" for problem in result.problems]
    lines.extend(result.diagnostics or ())
    lines.append(f"Status: {result.status}" + (" (reused job)" if result.reused else ""))
    if result.requested_route:
        lines.append(f"Requested route: {result.requested_route}")
    if result.plan:
        if "fallback" in result.plan:
            lines.append("Cross-kind fallback: " + ("allowed" if result.plan["fallback"] else "disabled"))
        if (ceiling := result.plan.get("max_cost_usd")) is not None:
            lines.append(f"Cost ceiling: ${ceiling:g}")
        for number, planned in enumerate(result.plan["passes"], 1):
            routes = " -> ".join(f"{entry['route']} (${entry['estimated_usd']:.6f})" if entry["estimated_usd"] is not None
                                 else entry["route"] for entry in planned["routes"])
            lines.append(f"Pass {number}: {routes or 'no eligible route'}")
            if not result.bundle:
                lines.extend(f"  not taken: {entry['route']} ({', '.join(entry['eligibility_reasons']) or entry['reason']})"
                             for entry in planned["skipped"] if entry["reason"] in ("ineligible", "fallback-disabled"))
        for name, layer in result.plan.get("layer_plan", {}).get("layers", {}).items():
            detail = (f"{layer['supplier']} ({layer['binding']})" if layer["supplier"] else layer["reason"])
            lines.append(f"  {name} ({layer['mode']}): {detail}")
    if result.route:
        lines.append(f"{'Planned route' if result.operation == 'plan' else 'Route'}: {result.route}" + (f" (reported model {result.reported_model})" if result.reported_model else ""))
    if result.layers:
        lines.append("Layers: " + ", ".join(result.layers))
    estimated, reported = result.cost.estimated_usd, result.cost.reported_usd
    if estimated is not None or reported is not None:
        lines.append("Cost: " + "; ".join(f"{name} ${amount:.6f}" for name, amount in (("estimated", estimated), ("reported", reported))
                                         if amount is not None))
    if result.execution:
        from .everyday import cost_lines, reconcile_hint

        for fallback in result.execution["fallbacks"]:
            label = "Recorded fallback" if result.reused else "Fallback decision"
            lines.append(f"{label}: {fallback['from']} -> {fallback['to']} ({fallback['reason']})")
        lines.extend(cost_lines(result.execution, reused=result.reused, bundle=result.bundle.path if result.bundle else None,
                                include_hint=False))
    elif result.operation == "run" and result.status == "unavailable" and not result.route and estimated == reported == 0:
        lines.append("Task cost: $0 (no inference ran)")
    if result.coverage:
        covered = sum(end - start for start, end in result.coverage.get("covered", ()))
        missing = sum(end - start for start, end in result.coverage.get("missing", ()))
        lines.append(f"Coverage: {covered:g}s covered, {missing:g}s missing")
    if result.timings:
        stages = sorted(result.timings, key=lambda stage: STAGES.index(stage) if stage in STAGES else len(STAGES) - 1)
        lines.append("Timings: " + ", ".join(f"{stage} {result.timings[stage]:.2f}s" for stage in stages))
    if result.bundle:
        lines.append(f"Job: {result.bundle.job_id}")
        lines.append(f"Bundle: {result.bundle.path}")
    if result.dictionary_correction:
        correction = result.dictionary_correction
        lines.append(f"Dictionary correction: {correction['bundle']['path']}" if "bundle" in correction
                     else f"Dictionary correction: {correction['state']}")
    if result.execution:
        lines.extend(reconcile_hint(result.execution, result.bundle.path if result.bundle else None))
    output = result.export_path or result.text
    return (output + "\n" if output else ""), "\n".join(lines) + "\n"
