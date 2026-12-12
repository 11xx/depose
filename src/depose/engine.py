"""The engine: one request in, one result out, whichever command or program asked."""
from __future__ import annotations

import math
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from urllib.parse import urlparse

from . import catalog, everyday, setups
from .acquire import probe_media_stage
from .domain import ErrorCode, Problem, Processing, ProviderEnvelope, ProviderFailure, ResultKind, Status, cost_upper_bound
from .evidence import _projection
from .everyday import Outcome
from .jobs import JobStore
from .provider import ProviderPolicy
from .pipeline import raw, usage
from .pipeline.retention import MemorySink
from .pipeline.runner import Runner
from .pipeline.scratch import scoped, spooled_source
from .request import RETENTION, Request
from .resolution import RoutePlan, resolve_pass
from .result import (REFUSALS, Bundle, Cost, Result, call_failure, primary_reading, projection_text, reading_language, refused,
                     reported_model, segments, status_word)
from .stage_tools import invalid, json_object, run as run_tool, subprocess_runner
from .surface import admit, execute_private, pass_selections, plan_digest, provide, requested_plan


def execute(request: Request, *, store: JobStore | None = None, progress=None, setup=None, audio=None,
            surface="run", background=None, require_text=False, _native_edits=None, **seams) -> Outcome:
    """Transcribe one request, optionally retaining evidence and rendering exports."""
    seams = {name: value for name, value in seams.items() if value is not None}
    with usage.account(request, surface, progress, setup) as call:
        call.background = background
        if request[RETENTION] != "evidence":
            outcome = _private(request, call, audio, seams,
                               native_edits=_native_edits if surface == usage.NATIVE_DICTATION else None)
        else:
            outcome = _retained(request, call, store, audio, seams)
    timings = call.timer.timings()
    if outcome.reading is None:
        return replace(outcome, timings=timings, envelope=call.envelope(outcome.envelope, timings=timings),
                       call_cost=call.cost,
                       call_duration=call.duration, provider_inference_seconds=call.provider_inference_seconds)
    reading = replace(outcome.reading, timings=timings, requested_route=request["routing.model"],
                      provider_inference_seconds=call.provider_inference_seconds)
    envelope = outcome.envelope
    if require_text and reading.status == "succeeded" and not (reading.text or "").strip():
        empty = Problem.make(ErrorCode.ROUTE_EXHAUSTED, "Transcription returned no text", field="result.text")
        reading = replace(reading, status="failed", problems=(*reading.problems, empty))
        envelope = replace(envelope, problems=(*envelope.problems, empty))
    problem = call.record(reading.status, timings)
    if problem:
        reading = replace(reading, status="failed", problems=(*reading.problems, problem))
        envelope = replace(envelope, problems=(*envelope.problems, problem))
    return replace(outcome, reading=reading, envelope=envelope, timings=timings)


def _retained(request, call, store, audio, seams):
    try:
        with spooled_source(request, audio) as source:
            if source["output.bundle_dir"] is None:
                return everyday.transcribe(source, store=store, _usage=call, **seams)
            envelope = provide(source, store=store, _usage=call, **seams)
            return Outcome(envelope, source, Path(source["output.bundle_dir"]), reused=call.reused)
    except (ProviderFailure, ValueError, TypeError, OSError, KeyboardInterrupt) as exc:
        reading = replace(call_failure("run", exc), cost=call.cost, duration_seconds=call.duration)
        status = Status(Processing.CANCELLED if reading.status == "cancelled" else Processing.FAILED)
        return Outcome(ProviderEnvelope("run", status=status, problems=reading.problems), request, reading=reading)


def _simple_utterances(request, projection, languages, digest, edits_by_row=None):
    if not request.dictionary_rules or digest is None:
        return projection.utterances
    from .corrections import LITERAL_TOKENIZER, correct_text
    rows = []
    for row in projection.utterances:
        identifier = str(row.id)
        reading = correct_text(row.text, request.dictionary_rules, projection_sha256=str(digest),
                               utterance_id=identifier, language=(languages or {}).get(identifier))
        if (edits_by_row is not None and request.dictionary_rules.tokenizer == LITERAL_TOKENIZER
                and reading.get("edits")):
            edits_by_row[len(rows)] = reading["edits"]
        rows.append(replace(row, text=reading["text"]))
    return tuple(rows)


def _joined_edits(original, corrected, text, edits_by_row):
    """Translate local code-point spans through the exact whitespace of the rendered projection."""
    edits = []
    cursor = growth = 0
    for index, (source, row) in enumerate(zip(original, corrected, strict=True)):
        # Literal replacements preserve edge whitespace. Walk every row in order,
        # including repeated text and verbatim fragments with no separator.
        piece = row.text.strip()
        if not piece:
            continue
        start = text.find(piece, cursor)
        if start < 0 or text[cursor:start].strip():
            return []
        cursor = start + len(piece)
        offset = start - (len(row.text) - len(row.text.lstrip()))
        for edit in edits_by_row.get(index, ()):
            a, b = edit["span"]
            x, y = edit["output_span"]
            before, after = edit["before"], edit["after"]
            if (edit["action"] != "apply" or not 0 <= a < b <= len(source.text)
                    or not 0 <= x < y <= len(row.text) or source.text[a:b] != before or row.text[x:y] != after):
                return []
            edits.append({"before": before, "after": after, "span": [a + offset - growth, b + offset - growth],
                          "output_span": [x + offset, y + offset]})
        growth += len(row.text) - len(source.text)
    return edits


def _private(request, call, audio, seams, *, native_edits=None):
    try:
        with scoped(request) as work, spooled_source(request, audio) as spooled:
            source = admit(spooled)
            location = source["source.location"]
            if location is not None and "pcm_facts" not in seams and urlparse(location).scheme not in ("http", "https"):
                path, info, _ = everyday.inspect_source(location, source["source.info_json"], None)
                source = source.with_values({"source.location": path, "source.info_json": info})
            values = execute_private(source, work, measurement=call, progress=call.timer, **seams)
            status, problems = values.attempt.status, values.attempt.problems
            reading = _private_result(request if request["source.location"] == "-" else source, values, call.cost,
                                      text_only=call.background is not None, native_edits=native_edits)
    except ProviderFailure as exc:
        status, problems = None, (exc.problem,)
        reading = replace(refused("run", *problems), cost=call.cost, duration_seconds=call.duration)
    except OSError:
        status, problems = None, (Problem.make(ErrorCode.STORAGE_FAILURE, "Private scratch could not be used"),)
        reading = replace(refused("run", *problems), cost=call.cost, duration_seconds=call.duration)
    except KeyboardInterrupt:
        status, problems = Status(Processing.CANCELLED), ()
        reading = Result("run", "cancelled", cost=call.cost, duration_seconds=call.duration)
    return Outcome(ProviderEnvelope("run", status=status, problems=problems), request, reading=reading)


def _private_result(request, values, cost, *, text_only=False, native_edits=None):
    status, problems = values.attempt.status, values.attempt.problems
    projection, inference = values.projection, values.inference
    plan = (_plan_document(values.plans, str(plan_digest(values.plans, values.layer_plan)))
            if not text_only and (values.plans or values.layer_plan) else None)
    if not text_only and values.layer_plan:
        plan["layer_plan"] = values.layer_plan
    if plan is not None:
        plan.update(retention=request[RETENTION], processing="raw" if values.original_media else "staged",
                    require_zdr=request["routing.zdr"], max_cost_usd=request["cloud.max_cost_usd"],
                    fallback=request["routing.fallback"])
    data = inference.data if inference else {}
    route = projection.header.options.get("route") if projection else None
    if route is None and data.get("backend") and data.get("model"):
        route = f"{data['backend']}:{data['model']}"
    reported = reported_model(data, route)
    edits_by_row = {} if native_edits is not None else None
    utterances = (_simple_utterances(request, projection, values.correction_languages, values.projection_sha256,
                                     edits_by_row)
                  if projection else ())
    text = projection_text(projection.header, utterances) if projection else None
    if edits_by_row and text:
        try:
            native_edits.extend(_joined_edits(projection.utterances, utterances, text, edits_by_row))
        except (KeyError, TypeError, ValueError):
            # Optional teaching context must never prevent delivery of a usable transcript.
            pass
    if not text and status.processing is Processing.FAILED:
        status = replace(status, result_kind=ResultKind.NONE)
    return Result("run", status_word(status, problems), problems=problems,
                  request_sha256=None if text_only else request.digest(), text=text,
                  route=route, reported_model=reported, layers=values.layers, plan=plan,
                  cost=cost,
                  segments=segments(utterances) if projection and not text_only else None,
                  language=values.language,
                  duration_seconds=values.duration, partial=_partial(status, text),
                  layer_observations=values.layer_observations, execution=values.execution)


def _partial(status, text):
    return status is not None and status.result_kind is ResultKind.PARTIAL and (
        status.processing is not Processing.CANCELLED or bool(text))


def result(operation: str, outcome: Outcome) -> Result:
    """The result document of a run, read from the job's envelope and the bundle it wrote."""
    if outcome.reading is not None:
        return replace(outcome.reading, operation=operation)
    envelope = outcome.envelope
    notes = list(outcome.notes)
    if (outcome.reused and outcome.request["output.bundle_dir"] is None
            and outcome.reused_prior_status is not None and outcome.reused_prior_status != "succeeded"):
        job_ref = f" {envelope.job_id}" if envelope.job_id else ""
        notes.append(
            f"Reused prior {outcome.reused_prior_status} job{job_ref} without running a new attempt; "
            "pass --force to submit a new job"
        )
    diagnostics = tuple(notes) or None
    common = {"problems": envelope.problems, "timings": outcome.timings, "request_sha256": outcome.request.digest(),
              "requested_route": outcome.request["routing.model"], "reused": outcome.reused,
              "provider_inference_seconds": outcome.provider_inference_seconds, "diagnostics": diagnostics}
    status = status_word(envelope.status, envelope.problems)
    if outcome.bundle is None:
        return Result(operation, status, duration_seconds=outcome.call_duration, cost=outcome.call_cost or Cost(), **common)
    verified = outcome.verified or everyday._result_records(outcome.bundle, envelope)
    if verified is None:
        return Result(operation, status, duration_seconds=outcome.call_duration,
                      cost=outcome.call_cost if outcome.call_duration is not None and outcome.call_cost else Cost(),
                      **common)
    manifest, records = verified
    data = envelope.data or {}
    bundle = Bundle(str(outcome.bundle), str(manifest.job_id), str(manifest.id), data.get("manifest_sha256"))
    cost = everyday._cost_outcome(records)
    primary, inference, duration = primary_reading(records)
    text = route = reported = language = intervals = None
    if primary:
        route = primary["route"]
        header, rows = _projection(everyday._artifact_bytes(outcome.bundle, manifest, primary["projection"]["path"]))
        utterances = tuple(row for row in rows if row.kind == "utterance")
        text = projection_text(header, utterances)
        intervals = segments(utterances)
        reported = reported_model(inference, route)
        language = reading_language(inference, header, {f"records/{r.id}.json": r for r in records})
    layers = next((r.data["layers"] for r in records if r.kind == "evidence-layers"), {})
    report = everyday.run_report(outcome.records or records)
    retained_coverage = next((r.data.get("coverage") for r in records if r.kind == "transcription-summary"), None)
    coverage = ({key: retained_coverage[key] for key in ("counts", "covered", "missing") if key in retained_coverage}
                if isinstance(retained_coverage, dict) else None)
    plans = [r.data for r in records if r.kind == "route-plan" and "route" in r.data]
    plan = _plan_document(plans, cost.data.get("plan_sha256") if cost else None) if plans else None
    decision = next((r.data for r in records if r.kind == "layer-plan"), None)
    if decision:
        if plan is None:
            plan = _plan_document((), cost.data.get("plan_sha256") if cost else None)
        plan["layer_plan"] = decision
    if plan is not None:
        plan.update(fallback=outcome.request["routing.fallback"], max_cost_usd=outcome.request["cloud.max_cost_usd"])
    export_path = str(outcome.transcript) if outcome.transcript and (text or status == "succeeded") else None
    return Result(operation, status, text=text, route=route, reported_model=reported,
                  export_path=export_path, execution=report, coverage=coverage,
                  segments=intervals, language=language, duration_seconds=duration,
                  partial=_partial(envelope.status, text),
                  layers=tuple(name for name, layer in layers.items() if layer.get("state") == "available"),
                  cost=outcome.call_cost or (Cost(cost.data.get("estimated_cost_usd"), cost.data.get("actual_cost_usd"))
                                             if cost else Cost()),
                  bundle=bundle, plan=plan, dictionary_correction=data.get("dictionary_correction"),
                  **common)


def recorded_request(bundle: Path) -> Request | None:
    """The resolved request a bundle records, or None for a bundle written before bundles recorded one."""
    _, records = everyday._records(Path(bundle))
    record = next((r for r in records if r.kind == "request"), None)
    return Request.from_document(record.data) if record else None


def plan(request: Request, *, policy: ProviderPolicy | None = None, runner=None, custodian_runner=None) -> Result:
    """Plan the request and dispatch nothing: each pass's routes in order, those not taken, and the estimated cost."""
    with scoped(request):
        return _plan(request, policy, runner or subprocess_runner, custodian_runner)


def _plan(request, policy, runner, custodian_runner=None):
    from contextlib import ExitStack
    from . import mediahold

    request = admit(request)
    policy_hash = setups.policy_digest(request)
    policy = replace(policy, request=request) if policy else ProviderPolicy(request)
    policy = replace(policy, as_of=policy.scope()["as_of"], catalog_view=policy.catalog_view or catalog.read_view())
    facts = None
    hold_input = request["source.hold"]
    resolved_hold = None
    with ExitStack() as stack:
        if hold_input is not None:
            stage_dir = stack.enter_context(mediahold.hold_stage_directory())
            hold_root, hold_subject, hold_archive_id = hold_input
            resolved_hold = mediahold.resolve_hold_subject(
                hold_root, hold_subject, expected_archive_id=hold_archive_id,
                invoke=custodian_runner, runner=runner, stage_dir=stage_dir,
            )
            local = True
        else:
            local = urlparse(request["source.location"]).scheme not in ("http", "https")
        if local and (request[RETENTION] != "evidence" or request["source.observations"]):
            if resolved_hold is not None:
                media_path = resolved_hold.media_path
            else:
                path, _, _ = everyday.inspect_source(request["source.location"], request["source.info_json"], runner)
                media_path = Path(path)
            facts, probe = Runner(MemorySink()).run(probe_media_stage(media_path, runner=runner))
            if resolved_hold is not None:
                if facts.content != resolved_hold.content:
                    raise invalid("source.hold", "source.hold: held media changed during probing")
                mediahold.validate_probed_hold_media(resolved_hold, probe)
        duration = (raw.quote_duration(request, policy, facts) if facts
                    else source_duration(request, runner, custodian_runner=custodian_runner, resolved_hold=resolved_hold))
    decision = requested_plan(policy, duration, facts)
    if decision is not None:
        plans = tuple(c.plan.to_dict() for c in decision.passes)
        retained = decision.document()
        document = _plan_document(plans, str(plan_digest(plans, retained)))
        original = bool(plans and facts and raw.eligible(request, policy, facts) and all(
            raw.source_format(facts, c.selected, c.policy.catalog_view) for c in decision.passes))
        document.update(layer_plan=retained, retention=request[RETENTION],
                        processing="raw" if original else "staged", require_zdr=policy.require_zdr,
                        max_cost_usd=policy.max_cost_usd)
        status = "planned" if not decision.problems else (
            "refused" if any(p.code in REFUSALS for p in decision.problems) else "unavailable")
        return Result("plan", status, route=decision.passes[0].route if plans else None,
                      problems=decision.problems, request_sha256=request.digest(),
                      policy_sha256=policy_hash, cost=Cost(decision.estimated_usd), plan=document)
    plans, problems = [], []
    charged_routes = {}
    original = False
    for route, pass_policy, observed in pass_selections(policy, duration):
        if route in charged_routes:
            continue
        resolved, pinned = resolve_pass(pass_policy, duration, route=route, observed=observed)
        problems.extend(resolved.problems)
        if resolved.data is not None:
            plans.append(resolved.data)
            if facts and raw.eligible(request, policy, facts):
                selected = RoutePlan.from_dict(resolved.data).routes
                original = bool(selected) and all(raw.source_format(facts, s, pinned.catalog_view) for s in selected)
            if resolved.data["routes"]:
                chosen = resolved.data["routes"][0]["route"]
                charged_routes[chosen["id"]] = chosen["cost"]["estimated_usd"]
    document = _plan_document(plans, str(plan_digest(plans)))
    document.update(retention=request[RETENTION], processing="raw" if original else "staged",
                    require_zdr=request["routing.zdr"], max_cost_usd=policy.max_cost_usd)
    planned = bool(plans) and all(entry["routes"] for entry in document["passes"])
    estimates = list(charged_routes.values())
    total = None
    if estimates and None not in estimates:
        total = cost_upper_bound(sum(Fraction(str(value)) for value in estimates))
    if total is not None and not math.isfinite(total):
        total = None
        problems.append(Problem.make(ErrorCode.COST_UNVERIFIABLE, "Combined cloud passes exceed finite cost bounds"))
        planned = False
    elif total is not None and policy.max_cost_usd is not None and total > policy.max_cost_usd:
        problems.append(Problem.make(ErrorCode.COST_CEILING_EXCEEDED, "Combined cloud passes exceed --max-cost",
                                     arguments={"estimated_usd": total, "max_cost_usd": policy.max_cost_usd}))
        planned = False
    first = document["passes"][0]["routes"] if plans else ()
    status = "refused" if any(problem.code in REFUSALS for problem in problems) else "planned" if planned else "unavailable"
    return Result("plan", status, route=first[0]["route"] if first else None, problems=tuple(problems),
                  request_sha256=request.digest(), policy_sha256=policy_hash,
                  cost=Cost(total), plan=document)


def _plan_document(plans, digest) -> dict:
    def route_details(route):
        evidence = route["price_evidence"]
        details = {"price_evidence": evidence} if "public_quote" in evidence else {}
        if "tariff" in evidence:
            details.update(tariff=evidence["tariff"], estimated_usd=route["cost"]["estimated_usd"])
        if route["segment_timing"] == "cloud-word-derived":
            details.update(segment_timing=route["segment_timing"], word_timing=route["word_timing"])
        return details

    return {"sha256": digest, "passes": [{
        "selection": entry["route"] or f"preset:{entry['preset']}",
        "duration_seconds": entry["duration_seconds"],
        "routes": [{"route": planned["route"]["id"], "activation": planned["activation"],
                    "estimated_usd": planned["route"]["cost"]["estimated_usd"],
                    **route_details(planned["route"])} for planned in entry["routes"]],
        "skipped": [{"route": skipped["route"]["id"], "reason": skipped["reason"],
                     "eligibility_reasons": skipped["eligibility_reasons"],
                     **route_details(skipped["route"])} for skipped in entry["skipped"]],
    } for entry in plans]}


def source_duration(request: Request, runner, *, custodian_runner=None, resolved_hold=None) -> float:
    """The length of the request's audio in seconds, read without decoding or fetching it."""
    hold_input = request["source.hold"]
    if hold_input is not None:
        from contextlib import ExitStack
        from . import mediahold
        from .stage_tools import observe

        with ExitStack() as stack:
            if resolved_hold is None or resolved_hold.staged_path is None:
                stage_dir = stack.enter_context(mediahold.hold_stage_directory())
                hold_root, hold_subject, hold_archive_id = hold_input
                resolved_hold = mediahold.resolve_hold_subject(
                    hold_root, hold_subject, expected_archive_id=hold_archive_id,
                    invoke=custodian_runner, runner=runner, stage_dir=stage_dir,
                    pin=resolved_hold.pin() if resolved_hold is not None else None,
                )
            media_path = resolved_hold.media_path
            if observe(media_path) != resolved_hold.content:
                raise invalid("source.hold", "source.hold: held media changed before probing")
            probe = mediahold.probe_hold_snapshot(media_path, runner)
            if observe(media_path) != resolved_hold.content:
                raise invalid("source.hold", "source.hold: held media changed during probing")
            mediahold.validate_probed_hold_media(resolved_hold, probe)
            audio_streams = [stream for stream in probe.get("streams", ())
                             if isinstance(stream, dict) and stream.get("codec_type") == "audio"]
            seconds = probe.get("format", {}).get("duration") or audio_streams[0].get("duration")
            if seconds is None:
                from .acquire import _packet_duration
                try:
                    seconds, _ = _packet_duration(runner, media_path, audio_streams[0])
                except (KeyError, TypeError, ValueError, ZeroDivisionError):
                    seconds = None
                if observe(media_path) != resolved_hold.content:
                    raise invalid("source.hold", "source.hold: held media changed during probing")
        field = "source.hold"
    else:
        location = request["source.location"]
        if urlparse(location).scheme in ("http", "https"):
            _, _, metadata = everyday.inspect_source(location, None, runner,
                                                     cookies_from_browser=request["source.cookies_from_browser"])
            seconds = metadata.get("duration")
        else:
            path, _, _ = everyday.inspect_source(location, request["source.info_json"], runner)
            probe = json_object(run_tool(runner, ["ffprobe", "-v", "error", "-protocol_whitelist", "file",
                                                  "-show_format", "-show_streams", "-of", "json",
                                                  path]).stdout, "ffprobe")
            seconds = probe.get("format", {}).get("duration") or next(
                (stream.get("duration") for stream in probe.get("streams", ()) if stream.get("codec_type") == "audio"), None)
        field = "source.location"
    try:
        seconds = float(seconds)
    except (TypeError, ValueError):
        seconds = None
    if seconds is None or not 0 < seconds < float("inf"):
        raise invalid(field, "The source states no audio length to plan a cost for")
    return seconds
