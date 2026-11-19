"""Observe layer supply and relate provider claims on one prepared audio clock."""
from __future__ import annotations

from bisect import bisect_left

from .domain import EvidenceRecord, IdKind, OpaqueId, Reference, Status, TimingOrigin
from .passes import speaker_layer, word_confidence_layer
from .pipeline.effects import record_to
from .summary import PRODUCER

UNTIMED = {TimingOrigin.UNTIMED, TimingOrigin.CHUNK_ONLY}


def _clock(plan):
    return plan.reference_sha256, plan.samples, plan.sample_rate, plan.clock


def _interval(clock, start, end, lower, upper):
    if start is None or end is None:
        return None
    # Round inward: a fractional sample cannot add claimed coverage.
    from math import ceil, floor, isclose

    def sample(time, rounding):
        index = (time - clock.offset) / clock.rate
        return round(index) if isclose(index, round(index), rel_tol=0, abs_tol=1e-6) else rounding(index)

    first, last = max(lower, sample(start, ceil)), min(upper, sample(end, floor))
    return (first, last) if first < last else None


def _claims(plan, projection, requests):
    """Claimed intervals clipped to each labelled chunk's owned core."""
    accepted = {r["interval"]["id"]: r for r in requests if r.get("status") == "succeeded"
                and (r.get("speakers") or {}).get("exposed")}
    chunks = {chunk.id: chunk for chunk in plan.chunks}
    units = projection.header.options["source_units"]
    claims = []
    for utterance in projection.utterances:
        unit = units[str(utterance.id)]
        window = unit["window"]
        if unit.get("speaker_scope") != "chunk-local" or window not in accepted:
            continue
        chunk = chunks[window]
        bounds = (round(chunk.core_start * plan.sample_rate), round(chunk.core_end * plan.sample_rate))
        interval = (_interval(plan.clock, utterance.start, utterance.end, *bounds)
                    if utterance.timing_origin not in UNTIMED else None)
        entry = accepted[window]
        claims.append({"unit": str(utterance.id), "window": window, "label": unit["speaker_id"],
                       "scope": "chunk-local", "route": entry["route"], "reported_model": entry.get("reported_model"),
                       "reported_provider": entry.get("reported_provider"), "samples": interval})
    return claims


def relate_speakers(supplier_plan, claims, target_plan, projection):
    """Relate provider labels to units without modifying a reading or making global identities."""
    if _clock(supplier_plan) != _clock(target_plan):
        return {"state": "abstained", "reason": "reference-audio-or-clock-mismatch", "units": []}
    timed = sorted((claim["samples"], index) for index, claim in enumerate(claims) if claim["samples"])
    starts = [span[0] for span, _ in timed]
    furthest_end = []
    for span, _ in timed:
        furthest_end.append(max(furthest_end[-1] if furthest_end else 0, span[1]))

    chunk_associations = {}

    def associate(utterance):
        window = projection.header.options["source_units"][str(utterance.id)]["window"]
        if window not in chunk_associations:
            target = next(c for c in target_plan.chunks if c.id == window)
            source_windows = {c.id for c in supplier_plan.chunks
                              if c.core_start < target.core_end and target.core_start < c.core_end}
            chunk_associations[window] = [index for index, claim in enumerate(claims)
                                          if claim["window"] in source_windows]
        return chunk_associations[window]

    units = []
    for utterance in projection.utterances:
        targets = [(index, word) for index, word in enumerate(utterance.words)]
        if not targets:
            targets = [(None, utterance)]
        for index, unit in targets:
            span = (_interval(target_plan.clock, unit.start, unit.end, 0, target_plan.samples)
                    if unit.timing_origin not in UNTIMED else None)
            matches, state = [], "untimed"
            if span:
                first = bisect_left(furthest_end, span[0] + 1)
                last = bisect_left(starts, span[1])
                hits = [(bounds, claim) for bounds, claim in timed[first:last] if bounds[1] > span[0]]
                matches = [claim for _, claim in hits]
                labels = {(claims[i]["window"], type(claims[i]["label"]).__name__, claims[i]["label"]) for i in matches}
                cursor = span[0]
                for (left, right), _ in hits:
                    if left > cursor:
                        break
                    cursor = max(cursor, right)
                overlaps = False
                farthest = {}
                for (left, right), claim in hits:
                    key = (claims[claim]["window"], type(claims[claim]["label"]).__name__, claims[claim]["label"])
                    overlaps |= any(other != key and prior > max(left, span[0])
                                    for other, prior in farthest.items())
                    farthest[key] = max(right, farthest.get(key, 0))
                state = ("assigned-provider-claim" if len(labels) == 1 and cursor >= span[1] else
                         "overlap" if overlaps else "ambiguous" if len(labels) > 1 else "incomplete-coverage" if labels
                         else "no-coverage")
            units.append({"utterance": str(utterance.id), "word": index, "samples": span, "claims": matches,
                          "state": state, **({"chunk_associations": associate(utterance)} if not span else {})})
    return {"state": "compared" if units else "abstained", "units": units}


def _timing_outcome(name, projection, empty):
    def timed(utterance):
        if name == "segments":
            return utterance.timing_origin not in UNTIMED and utterance.end > utterance.start
        return bool(utterance.words) and all(w.timing_origin not in UNTIMED and w.end > w.start for w in utterance.words)

    units = projection.utterances
    count = sum(map(timed, units))
    if count and count == len(units):
        return {"state": "available"}
    if empty:
        return {"state": "successful-empty"}
    return {"state": "partial" if count else "unavailable", "reason": "producer-omitted-timing"}


def observe_layers(decision, layer_plan_ref, prepared, readings, observations, passes, confidence_chunks):
    references = [layer_plan_ref, prepared.record]
    joined = {}
    outcomes = {}
    for name, spec in decision.layers.items():
        route = spec["reading"]
        outcome = {**spec, "requested": spec["mode"], "state": "unavailable"}
        outcomes[name] = outcome
        if route not in readings:
            continue
        planned, projection, projection_ref, inference_ref = readings[route]
        entry = next((p for p in passes if p["kind"] == "transcribe" and p.get("projection_id") ==
                      str(projection.header.id)), None)
        outcome.update(projection_id=str(projection.header.id), suppliers=[projection_ref.to_dict()])
        references.extend([planned.record, projection_ref])
        if name == "regions":
            regions = next((p for p in passes if p["kind"] == "classify-regions"
                            and p["route"] == f"local:{spec['supplier']}"), None)
            if regions and regions["status"]["processing"] == "succeeded":
                state = "partial" if regions["status"]["result_kind"] == "partial" else "available"
                outcome.update(state=state, suppliers=[regions["record"]],
                               reason=None if state == "available" else "incomplete-region-coverage")
                references.append(Reference.from_dict(regions["record"]))
            else:
                outcome["reason"] = "regions-unavailable"
            continue
        if not entry or entry["status"]["processing"] != "succeeded" or not inference_ref:
            outcome["reason"] = "reading-unavailable"
            continue
        references.append(inference_ref)
        inference = observations.records[inference_ref.path]
        empty = entry["status"]["result_kind"] == "successful-empty"
        if name == "text":
            outcome.update(state="successful-empty" if empty else
                           "available" if projection.utterances and entry["status"]["result_kind"] != "partial" else
                           "partial", reason=None)
        elif name in ("segments", "words"):
            outcome.update(_timing_outcome(name, projection, empty))
        elif name == "confidence":
            confidence = word_confidence_layer(spec["mode"], confidence_chunks.get(projection.header.id),
                                               binding=projection.header.options.get("word_observations"))
            outcome.update(confidence)
            references.extend(Reference.from_dict(ref) for ref in confidence.get("suppliers", ()))
        elif name == "speakers":
            requests = inference.data.get("speaker_observations", inference.data.get("requests", ()))
            outcome.update(speaker_layer(spec["mode"], requests, text_available=True))
            claims = _claims(planned.plan, projection, requests)
            basis = (prepared.content.sha256, prepared.samples, prepared.sample_rate, prepared.clock)
            joins = {}
            for other, (plan, target, ref, _) in readings.items():
                if other == route:
                    continue
                references.extend((plan.record, ref))
                comparison = (relate_speakers(planned.plan, claims, plan.plan, target)
                    if _clock(planned.plan) == basis else
                    {"state": "abstained", "reason": "reference-audio-or-clock-mismatch", "units": []})
                joins[str(target.header.id)] = comparison
            joined[name] = {"projection_id": str(projection.header.id), "claims": claims, "targets": joins}
        elif name == "language":
            windows = inference.data.get("language_observations", ())
            if windows and _clock(planned.plan) == (prepared.content.sha256, prepared.samples,
                                                    prepared.sample_rate, prepared.clock):
                complete = {w["window"] for w in windows} == {chunk.id for chunk in planned.plan.chunks}
                outcome.update(state="available" if complete else "partial", windows=windows,
                               reason=None if complete else "incomplete-language-coverage",
                               suppliers=[inference_ref.to_dict()])
            else:
                outcome["reason"] = "producer-omitted-language"
    references.extend(inference for _, _, _, inference in readings.values() if inference)
    record = EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "layer-observations", PRODUCER, {}, Status(),
        tuple(dict.fromkeys(references)), {"schema": "ai-transcribe-layer-observations/1",
        "reference": {"preparation": prepared.record.to_dict(), "sha256": str(prepared.content.sha256),
                      "bytes": prepared.content.bytes, "samples": prepared.samples, "sample_rate": prepared.sample_rate,
                      "clock": prepared.clock.to_dict()}, "layers": outcomes, "joins": joined,
        "readings": [{"route": route, "projection_id": str(projection.header.id), "projection": ref.to_dict(),
                      "plan": planned.record.to_dict(), "inference": inference.to_dict() if inference else None}
                     for route, (planned, projection, ref, inference) in readings.items()]})
    ref = yield from record_to(record)
    return ref, outcomes
