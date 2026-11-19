"""Producer-native word confidence bound to the projection whose words it describes.

Values are retained exactly as their producer supplied them. They are uncalibrated,
comparable only within one route and model, and never a ranking signal.
"""
from __future__ import annotations

import math
from dataclasses import replace

from .pipeline.effects import Record
from .domain import (EvidenceRecord, IdKind, OpaqueId, Producer, Reference, Sha256, Status, TimingOrigin,
                     Utterance, json_bytes)

SCHEMA = "ai-transcribe-word-observations/1"
PRODUCER = Producer("ai-transcribe.word-observations", "1")
# Only a word whose timing its producer supplied carries that producer's native field:
# faster-whisper engine words their probability, accepted OpenRouter words the
# provider's confidence. Aligned, untimed and derived words carry none.
NATIVE = {TimingOrigin.ENGINE: ("probability", "engine-probability"),
          TimingOrigin.CLOUD_WORD: ("confidence", "provider-0-1")}
SCALES = dict(NATIVE.values())


def native_confidence(word, origin):
    """The native `(field, value)` a producer supplied for one of its own words, or None."""
    field = NATIVE.get(origin, (None,))[0]
    value = word.get(field) if field else None
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
        return None
    return field, value


def _producers(projection, requests, local_route, catalog_view):
    """Each window's producing route, model and whether the route applies word confidence."""
    from . import catalog
    from .feature_requests import supports

    windows = {unit["window"] for unit in projection.header.options.get("source_units", {}).values()}
    windows.update(projection.completed_windows)
    if local_route is not None:
        candidate = next((row for row in catalog.LOCAL_CANDIDATES if row.engine == local_route.engine
                          and row.model == local_route.model), None)
        producer = (local_route.id, local_route.model_digest or local_route.model,
                    supports(candidate, "word_confidence", {}))
        return {window: producer for window in windows}
    final = {r["interval"]["id"]: r for r in requests if r.get("status") == "succeeded"}
    routes = {f"{row.backend}:{row.model}": row
              for row in (catalog_view.rows if catalog_view is not None else catalog.cloud_candidates())}

    def producer(request):
        route = request["route"]
        row = routes.get(route)
        timing = request.get("timing") or {}
        model = timing.get("reported_model")
        supported = supports(row, "word_confidence", {})
        if supported and catalog_view is not None:
            shape = row.structured_timing
            supported = shape is not None and timing.get("status") == "accepted" and any(q.matches(
                transport=row.backend, model=model, provider=timing.get("reported_provider"),
                options=timing.get("provider_options", {}), response_format=shape.response_format,
                granularities=shape.granularities) for q in row.features["word_confidence"].qualifications)
        return route, model, supported

    return {window: producer(final[window]) for window in windows if window in final}


def observe_words(projection, *, inference, requests=(), local_route=None, catalog_view=None):
    """Bind the projection's native word confidence and classify each window's supply.

    Returns the projection, whose header binds the sidecar when any word was observed,
    and the windows by kind: `supplied`, `empty` (no text), `omitted` (native words
    without a native value), `untimed` (text without producer-timed words) and
    `unsupported` (the producing route does not apply word confidence).
    """
    producers = _producers(projection, requests, local_route, catalog_view)
    observed = {}
    for utterance_id, index, window, field, value in projection.word_confidence:
        route, model, supported = producers.get(window, (None, None, False))
        if supported and model:
            observed.setdefault(window, []).append((utterance_id, index, f"{route}@{model}", field, value))
    units = projection.header.options.get("source_units", {})
    by_window = {}
    for utterance in projection.utterances:
        by_window.setdefault(units[str(utterance.id)]["window"], []).append(utterance)
    chunks = {kind: [] for kind in ("supplied", "empty", "omitted", "untimed", "unsupported")}
    for window in sorted(set(producers) | set(by_window)):
        utterances = by_window.get(window, ())
        native = sum(w.timing_origin in NATIVE for u in utterances for w in u.words)
        observed_count = len(observed.get(window, ()))
        kind = ("unsupported" if not producers.get(window, (None, None, False))[2]
                else "supplied" if observed_count else "empty" if not any(u.text.strip() for u in utterances)
                else "omitted" if native else "untimed")
        chunks[kind].append(window)
        if catalog_view is not None and observed_count and observed_count < native:
            chunks["omitted"].append(window)
    if not observed:
        return projection, chunks
    words, sources = [], {}
    for window in sorted(observed):
        for utterance_id, index, comparable, field, value in observed[window]:
            route, model, _ = producers[window]
            sources[comparable] = {"route": route, "model": model, "inference": inference.to_dict()}
            words.append({"utterance_id": utterance_id, "index": index, "confidence": {
                "native_field": field, "value": value, "scale": SCALES[field],
                "calibration": "uncalibrated", "comparable_within": comparable}})
    header = projection.header
    data = {"schema": SCHEMA, "projection_id": str(header.id), "producers": sources, "words": words}
    publication = Record(EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "word-observations", PRODUCER, {},
                                        Status(), (inference,), data),
                         failure="Word observations could not be published")
    artifact = yield publication
    ref = publication.reference
    binding = {**artifact.to_dict(), "data_sha256": str(Sha256.of(json_bytes(data)))}
    return replace(projection, header=replace(header, references=tuple(dict.fromkeys((*header.references, ref))),
                                              options={**header.options, "word_observations": binding})), chunks


def verify(header, rows, read):
    """Refuse a binding that differs from its sidecar or names a word its producer did not time."""
    binding = header.options.get("word_observations")
    if not binding:
        return
    body = read(binding["path"])
    if (len(body) != binding["bytes"] or str(Sha256.of(body)) != binding["sha256"]
            or Reference(binding["path"]) not in header.references):
        raise ValueError("Word observations differ from their binding")
    record = EvidenceRecord.from_bytes(body)
    data = record.data
    if (record.kind != "word-observations" or data["schema"] != SCHEMA or data["projection_id"] != str(header.id)
            or str(Sha256.of(json_bytes(data))) != binding["data_sha256"]):
        raise ValueError("Word observation identity or digest differs")
    if any(Reference.from_dict(p["inference"]) not in record.references for p in data["producers"].values()):
        raise ValueError("Word observation producers must be closure references")
    utterances = {str(row.id): row for row in rows if isinstance(row, Utterance)}
    seen = set()
    for item in data["words"]:
        words, index, confidence = utterances[item["utterance_id"]].words, item["index"], item["confidence"]
        if type(index) is not int or not 0 <= index < len(words) or (item["utterance_id"], index) in seen:
            raise ValueError("Word observation addresses no distinct projected word")
        seen.add((item["utterance_id"], index))
        field, scale = NATIVE.get(words[index].timing_origin, (None, None))
        value = confidence["value"]
        if (confidence["native_field"] != field or confidence["scale"] != scale
                or confidence["calibration"] != "uncalibrated" or confidence["comparable_within"] not in data["producers"]
                or type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1):
            raise ValueError("Word observation must keep its producer's native value for a word it timed")
