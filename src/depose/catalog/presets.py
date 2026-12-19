"""The shipped catalog's cloud rows, presets and use cases, and the table that lists them."""
from __future__ import annotations

import re
import textwrap

from .data import shipped
from .rows import (MediaPolicy, ModelCandidate, ModelCapabilities, Preset, Promotion,  # noqa: F401
                   ShutdownAnnouncement, StructuredTimingQualification)

_SHIPPED = shipped()
PRESET_SNAPSHOT_DATE = _SHIPPED.snapshot_date
DICTATION_ROUTES = _SHIPPED.dictation_routes
SETUP_ROUTES = {"protected": DICTATION_ROUTES, "evidence": _SHIPPED.evidence_routes}
# Each use case designates one catalog model, the candidate with its unique highest
# positive leaning; --for selects that model the way an explicit --model does.
USE_CASES = _SHIPPED.use_cases
USE_CASE_ALIASES = dict(_SHIPPED.use_case_aliases)
USE_CASE_CHOICES = (*USE_CASES, *USE_CASE_ALIASES)
PRESETS: dict[str, Preset] = dict(_SHIPPED.presets)
SPECIAL_CANDIDATES: dict[str, ModelCandidate] = dict(_SHIPPED.special)
# Explicit models and designated use-case models can select catalog-only routes.
CATALOG_CANDIDATES: tuple[ModelCandidate, ...] = _SHIPPED.listed
TABLE_NOTES = _SHIPPED.table_notes
ALIGNER_MODEL = _SHIPPED.aligner.model


def canonical_use_case(value: str | None) -> str | None:
    return USE_CASE_ALIASES.get(value, value)


def preset_names() -> tuple[str, ...]:
    return tuple(PRESETS)


def builtin_candidate(model: str) -> ModelCandidate | None:
    for candidate in (*_listed_candidates(), *SPECIAL_CANDIDATES.values()):
        if candidate.model == model:
            return candidate
    return None


def get_preset(name: str) -> Preset:
    return PRESETS[name]


def _wer_value(aa_wer: str) -> float:
    """Leading percentage in an AA-WER string, for sorting; unranked sorts last."""
    match = re.search(r"\d+(?:\.\d+)?", aa_wer)
    return float(match.group()) if match else float("inf")


def _model_preset_roles() -> dict[str, list[str]]:
    """model id -> ["best #1", "balanced #2", ...] across every preset it is in."""
    roles: dict[str, list[str]] = {}
    for preset in PRESETS.values():
        for rank, candidate in enumerate(preset.candidates, start=1):
            roles.setdefault(candidate.model, []).append(f"{preset.name} #{rank}")
    return roles


def _unique_preset_candidates() -> list[ModelCandidate]:
    seen: dict[str, ModelCandidate] = {}
    for preset in PRESETS.values():
        for candidate in preset.candidates:
            seen.setdefault(candidate.model, candidate)
    return sorted(seen.values(), key=lambda c: (_wer_value(c.aa_wer), c.model))


def _listed_candidates(*, public_prices=False) -> list[ModelCandidate]:
    """Preset models ranked by WER, then catalog-only models by price."""
    preset_rows, listed = _unique_preset_candidates(), CATALOG_CANDIDATES
    if public_prices:
        from .refresh import effective_rows
        rows = effective_rows((*preset_rows, *listed))
        preset_rows, listed = rows[:len(preset_rows)], rows[len(preset_rows):]
    catalog = sorted(
        listed,
        key=lambda c: (c.usd_per_1000min is None, c.usd_per_1000min or 0.0, c.model),
    )
    return [*preset_rows, *catalog]


def _wrap(text: str, width: int) -> list[str]:
    return textwrap.wrap(text, width=width) or [text]


def _use_case_tags(candidate: ModelCandidate) -> str:
    """Render use-case leanings, strongest first, counted-against ones as -tag."""
    ranked = sorted(
        (use_case for use_case in USE_CASES if candidate.use_cases.get(use_case, 0) > 0),
        key=lambda use_case: candidate.use_cases[use_case],
        reverse=True,
    )
    against = [use_case for use_case in USE_CASES if candidate.use_cases.get(use_case, 0) < 0]
    tags = [*ranked, *(f"-{use_case}" for use_case in against)]
    return ",".join(tags) or "—"


def _capability_tags(candidate: ModelCandidate) -> str:
    capabilities = candidate.capabilities
    tags: list[str] = []
    if capabilities.prompt:
        tags.append("prompt")
    if capabilities.keywords:
        tags.append("keywords")
    if capabilities.language_hints is None:
        tags.append("languages")
    elif capabilities.language_hints:
        tags.append("language")
    if capabilities.formatting_prompt:
        tags.append("format")
    if (candidate.backend == "openrouter" and candidate.structured_timing is not None
            or candidate.backend != "openrouter" and capabilities.timestamps):
        tags.append("timestamps")
    if capabilities.diarization:
        tags.append("diarize")
    if candidate.auto_requires_language_hint:
        tags.append("auto:language-required")
    tags.extend("inline-events" if support.output_scope == "inline-text" else name
                for name, support in candidate.features.items()
                if support.status == "qualified" and name != "timing")
    return ",".join(tags) or "plain"


def _render_table(headers: list[str], rows: list[list[str]], indent: str = "  ") -> list[str]:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    # Right-align the numeric score columns; left-align identifiers and notes.
    right = {"WER", "SPEED", "PRICE"}

    def fmt(cells: list[str]) -> str:
        parts = [
            cell.rjust(widths[i]) if headers[i] in right else cell.ljust(widths[i])
            for i, cell in enumerate(cells)
        ]
        return (indent + "  ".join(parts)).rstrip()

    out = [fmt(headers), fmt(["-" * w for w in widths])]
    out.extend(fmt(row) for row in rows)
    return out


def comparison() -> dict:
    from . import LOCAL_CANDIDATES, use_case_routes
    from .install import BENCHMARKS
    from .features import support_matrix

    from .published import inventory

    candidates = _listed_candidates(public_prices=True)
    roles = _model_preset_roles()
    headers = ["MODEL", "BACKEND", "WER", "SPEED", "PRICE", "ZDR", "FEATURES", "SUITS", "PRESETS"]
    rows: list[list[str]] = []
    for candidate in candidates:
        speed = f"{candidate.speed_factor:g}x" if candidate.speed_factor else "—"
        price = f"${candidate.usd_per_1000min:.2f}" if candidate.usd_per_1000min is not None else candidate.price
        if candidate.promotion is not None:
            price += f" (${candidate.promotion.usd_per_1000min:.2f} to {candidate.promotion.last_day})"
        zdr = "—" if candidate.zdr is None else ("yes" if candidate.zdr else "no")
        rows.append(
            [
                candidate.model,
                candidate.backend,
                candidate.aa_wer,
                speed,
                price,
                zdr,
                _capability_tags(candidate),
                _use_case_tags(candidate),
                " ".join(roles.get(candidate.model, [])) or "—",
            ]
        )
    return {"schema": "ai-transcribe-model-comparison/1", "snapshot_date": PRESET_SNAPSHOT_DATE,
            "presets": {name: {"summary": preset.summary,
                               "routes": [f"{row.backend}:{row.model}" for row in preset.candidates]}
                        for name, preset in PRESETS.items()},
            "local_benchmarks": [b for b in BENCHMARKS if any(
                (r.engine, r.model) == (b["engine"], b["model"]) for r in LOCAL_CANDIDATES)],
            "published": inventory(),
            "columns": headers, "rows": rows, "notes": TABLE_NOTES, "features": support_matrix(),
            "use_cases": use_case_routes(), "aliases": USE_CASE_ALIASES,
            "leanings": {row.model: row.use_case_note for row in candidates if row.use_case_note}}


def format_presets(document=None) -> str:
    document = comparison() if document is None else document
    lines = [f"STT preset snapshot: {document['snapshot_date']}", ""]
    lines.append("PRESETS (each --preset picks the first reachable model in its list)")
    for name, preset in document["presets"].items():
        lines.append(f"  {name:<9} {preset['summary']}")
    lines.append("")
    from .published import format_inventory
    lines.extend(format_inventory(document.get("published", [])))
    lines.append("")
    lines.append("ROUTING MODELS (historical selection evidence, preset models by WER, then catalog models by standard price; WER=word error rate, speed=xRT, "
                 "price=USD/1000min unless stated, a promotion beside it with its last day)")
    lines.extend(_render_table(document["columns"], document["rows"]))
    lines.extend(f"  {note}" for note in document["notes"])
    for row in document.get("local_benchmarks", []):
        lines.extend(("", f"LOCAL {row['model']} ({row['engine']}, {row['profile']}, {row['precision']}), ${row['provider_cost_usd']} provider cost",
                      f"  {row['conditions']}: {row['wer_percent']}% WER, {row['speed_factor']}x",
                      f"  {row['limitation']}", f"  {row['observed_on']} {row['source']}"))
    lines.append("")

    aliases = {use_case: alias for alias, use_case in document["aliases"].items()}
    lines.append("USE CASES (--for selects the designated model as --model does; eligibility still applies)")
    for use_case, route in document["use_cases"].items():
        name = f"{use_case} ({aliases[use_case]})" if use_case in aliases else use_case
        lines.append(f"  {name:<17} {route}")
    lines.append("")

    observed = document["leanings"]
    if observed:
        lines.append("SUITS (dated leanings; the highest positive leaning designates each use case's model)")
        for model, note in observed.items():
            lines.append(f"  {model}")
            for line in _wrap(note, 74):
                lines.append(f"    {line}")
        lines.append("")

    lines.append("SPECIAL MODES")
    lines.append("  --timestamps segment        filters to routes with native segment timing")
    lines.append("  --timestamps word           filters to routes with native words or local alignment; "
                 f"cloud routes need a verified local:{ALIGNER_MODEL}")
    lines.append("  --speakers                  selects eligible speaker routes under the cost ceiling; labels are chunk-local")
    lines.append("  --speakers prefer|optional  orders speaker routes first within a kind, or exposes labels where supplied")
    lines.append("")

    lines.append("USAGE")
    lines.append("  Local first, balanced cloud routes   depose URL")
    lines.append("  Force a provider within a preset  depose --backend openai --preset best URL")
    lines.append("  Pick one exact model              depose --model MODEL URL")
    lines.append("  Context-aware transcript          depose --prompt '…' --keyword TERM URL")
    lines.append("  Fastest reachable in a preset     depose --preset best --sort speed URL")
    lines.append("  Jargon and proper nouns           depose --for technical URL")
    lines.append("  Transcription evidence            depose --for evidence URL")
    lines.append("  Clinical terminology              depose --for medical URL")
    lines.append("  Compare two models in one run     depose --preset best --also BACKEND:MODEL URL")
    return "\n".join(lines)
