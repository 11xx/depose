"""Bounded transformer transcription with attributed per-window inputs."""
from __future__ import annotations

from dataclasses import dataclass, replace

from ..domain import ErrorCode, Problem
from ..engines import EngineResult, yield_problems
from ..segment import bound_plan_stage
from .families import COHERE_MAX_INPUT_SECONDS


def stage_route(route, stage):
    return replace(route, engine=stage["engine"], model=stage["model"], model_digest=stage["model_digest"],
                   model_repo=stage["model_repo"], model_revision=stage["model_revision"],
                   runtime_digest=stage["runtime_digest"], stages=(),
                   id=route.id + "/" + stage["engine"])


def _has_timed_words(row):
    return any(w.get("start") is not None and w.get("end") is not None
               for w in row["native"].get("words", []))


def _text_units(text):
    return "".join(char.casefold() for char in text if char.isalnum())


def _bind_fragments(text, words):
    if not words:
        return None
    spans, cursor = [], 0
    folded = text.casefold()
    fold_ok = len(folded) == len(text)
    for word in words:
        token = word.get("word", "")
        if not token:
            return None
        pos = text.find(token, cursor)
        if pos < 0 and fold_ok:
            folded_token = token.casefold()
            if len(folded_token) == len(token):
                pos = folded.find(folded_token, cursor)
        if pos < 0:
            return None
        spans.append((pos, word))
        cursor = pos + len(token)
    boundaries = [0, *(start for start, _ in spans[1:]), len(text)]
    return [{**word, "text_fragment": text[left:right]}
            for (_, word), left, right in zip(spans, boundaries, boundaries[1:])]


def _partition_aligned_words(lexical_rows, aligned_words):
    if len(lexical_rows) == 1:
        return [list(aligned_words)]
    if _text_units("".join(r["native"]["text"] for r in lexical_rows)) != _text_units(
            "".join(w.get("word", "") for w in aligned_words)):
        return None
    remaining, groups = list(aligned_words), []
    for row in lexical_rows:
        target, width, words = len(_text_units(row["native"]["text"])), 0, []
        while remaining and width < target:
            word = remaining.pop(0)
            width += len(_text_units(word.get("word", "")))
            words.append(word)
        if width != target:
            return None
        groups.append(words)
    return groups if not remaining else None


def _apply_aligned_words(row, aligned_row, words):
    if not words:
        return row
    native = dict(row["native"])
    aligned_native = aligned_row["native"]
    bound = _bind_fragments(native["text"], words) if native.get("verbatim_fragments") else None
    native["words"] = bound if bound is not None else words
    native["start"] = None
    native["end"] = None
    native["timing_origin"] = aligned_native.get("timing_origin", "aligned")
    native.pop("word_timing_origin", None)
    if "word_joiner" in aligned_native:
        native["word_joiner"] = aligned_native["word_joiner"]
    if bound is None:
        native.pop("verbatim_fragments", None)
    return {**row, "native": native}


def merge_alignment(asr_rows, alignment_rows, *, preserve_native=True):
    aligned = {row["chunk"]["id"]: row for row in alignment_rows if row["record"] == "segment"}
    by_chunk = {}
    for row in asr_rows:
        if row["record"] == "segment":
            by_chunk.setdefault(row["chunk"]["id"], []).append(row)
    chunk_plans = {}
    for key, segments in by_chunk.items():
        aligned_row = aligned.get(key)
        if aligned_row is None:
            continue
        lexical = [row for row in segments if not row["native"].get("audio_event")]
        if not lexical:
            continue
        has_events = len(lexical) != len(segments)
        has_verbatim = any(row["native"].get("verbatim_fragments") for row in lexical)
        native_flags = [_has_timed_words(row) for row in lexical]
        if preserve_native and all(native_flags):
            continue
        if not has_events and not has_verbatim and not (preserve_native and any(native_flags)):
            chunk_plans[key] = ("replace", aligned_row)
            continue
        groups = _partition_aligned_words(lexical, aligned_row["native"].get("words", []))
        if groups is not None:
            replaced = [
                row if preserve_native and is_native else _apply_aligned_words(row, aligned_row, words)
                for row, is_native, words in zip(lexical, native_flags, groups)
            ]
            chunk_plans[key] = ("per-segment", iter(replaced))
        elif not (preserve_native and any(native_flags)):
            chunk_plans[key] = ("replace", aligned_row)
    results, emitted = [], set()
    for row in asr_rows:
        key = row.get("chunk", {}).get("id")
        if row["record"] == "segment" and not row["native"].get("audio_event") and key in chunk_plans:
            mode, payload = chunk_plans[key]
            if mode == "per-segment":
                results.append(next(payload))
            elif key not in emitted:
                results.append(payload)
                emitted.add(key)
        else:
            results.append(row)
    return tuple(results)


@dataclass(frozen=True)
class TransformerEngine:
    infer_worker: object
    worker: object

    def infer(self, route, context, fallback_reason):
        planned = yield from bound_plan_stage(context.prepared, context.planned, max_input_seconds=COHERE_MAX_INPUT_SECONDS)
        stages = route.stages
        asr_route = stage_route(route, stages[0])
        failure, asr_ref, asr_rows, status = yield from self.infer_worker(
            asr_route, context.policy, self.worker, context.work, planned, context.prepared,
            context.route_ref, context.price_ref, fallback_reason, compute_type=context.local_compute_type,
            available_local_profiles=context.available_local_profiles, recovery_preset=context.recovery_preset,
            languages=context.languages, recovery_route=route, window_languages=context.window_languages,
            language_ref=context.language_ref, progress=context.progress)
        truncations = [row for row in asr_rows if row["record"] == "truncation"]
        problems = yield_problems(asr_rows, route, context)
        if truncations:
            problems += (Problem.make(ErrorCode.GENERATION_TRUNCATED,
                "ASR reached its generation bound; partial hypotheses are retained",
                arguments={"route": route.id, "windows": [{"chunk": row["chunk"], **row["observation"]}
                           for row in truncations], "operation": "submit a fresh job with shorter input windows"}),)
        unsupported = [row for row in asr_rows if row["record"] == "window-outcome"]
        if unsupported:
            problems += (Problem.make(ErrorCode.LANGUAGE_UNSUPPORTED, "Observed languages are unsupported for some windows",
                arguments={"route": route.id, "windows": [{"chunk": row["chunk"], **row["observation"]}
                           for row in unsupported]}),)
        return EngineResult(planned, asr_ref, asr_rows, status, failure, problems=problems)
