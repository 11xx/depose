"""Durable provider operations over the transcription evidence pipeline."""
from __future__ import annotations

import time
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path
from urllib.parse import urlparse

from .pipeline import raw
from .result import reading_language
from .pipeline import usage
from .pipeline.retention import MemorySink, dispatch_pipeline, open_pipeline, submit_job
from .pipeline.runner import Runner
from .pipeline.effects import Fallbacks, Finish, Integrity, Projection, publish_bytes, publish_file, record_to
from ._archive import read_bytes
from .adapters import fixture
from .adapters.local import (DEFAULT_ENGINE, WorkerOptions, composed_selector, local_adapter,
                             local_engines_with_segment_timing, observed_local_model)
from . import catalog
from .catalog.openrouter import exact_id
from .acquire import SuppliedProvenance, acquire_hold_stage, acquire_local_stage, acquire_url_stage
from .domain import (ContextCurrency, ErrorCode, EvidenceRecord, Fallback,
    IdKind, OpaqueId, Problem, Processing, ProviderEnvelope, ProviderFailure, Reference,
    ReferenceIntegrity, ResultKind, Selection, Sha256, Status, json_bytes)
from .evidence import _verified_bundle
from . import keys, layer_plan
from .cloud_attempts import AttemptTelemetry
from .cloud import HTTPTransport, cloud_engine, continue_rate_limited, inference_transport
from .cloud_generation import reconcile_stage, enrich_result, cost_report, prepare_reconciliation
from .engines import CloudBudget, EngineContext, reporting
from .jobs import AttemptOutcome, JobStore, default_job_directory
from .local import launch as local_launch
from .local.admission import admit_gpu
from .local.assets import LocalError, LocalPaths, canonical_bytes
from .local.launch import WarmWorker, launch_worker
from .local.failures import COMPUTE_TYPES, load_problem
from .local.families import compute_types
from .local.licensing import apache_text
from .local.models import resolve_model
from .local.preflight import preflight
from .native_timing import worker_rows
from .prepare import prepare_audio_stage as prepare_audio
from .project import project
from .provider import LocalTarget, ProviderPolicy, _observe, timing_basis, unverifiable_price
from .feature_requests import required as required_features, supports_request as feature_supported
from .request import RETENTION, SCHEMA, TABLE, Request, refusal
from .settings import normalize_path, resolve_existing_prefix
from .resolution import RoutePlan, cloud_fallback_allowed, resolve_pass, first_refusal, with_routing_recovery
from .segment import FixedSegmenter, bound_plan_stage, plan_chunks_stage, segment_audio_stage
from .stage_tools import invalid, json_object, subprocess_runner
from .region_policy import policy_values
from .regions import RegionSegmenter
from .region_pass import classify_regions_stage
from .summary import PRODUCER, summarize
from .passes import (align_stage, identify_language_stage, record_pass, select_layers_stage, layer_outcomes_stage, partial_windows,
                     controlled_partial, job_outcome, speaker_layer, word_confidence_layer, layer_incomplete)
from .word_observations import observe_words
from .adapters.cloud import input_error


def route_selector(spec):
    """Resolve a catalog model or explicit route without inspecting credentials."""
    if spec == fixture.ROUTE:
        return fixture.BACKEND, fixture.MODEL, None
    composed = composed_selector(spec)
    if composed is not None:
        return composed.engine, composed.engine, None
    if spec.startswith("local:"):
        parts = spec.split(":", 3)
        if len(parts) == 4 and parts[1] in {row.engine for row in catalog.LOCAL_CANDIDATES} and parts[2] in ("cpu", "cuda") and parts[3]:
            return parts[1], parts[3], parts[2]
        raise ValueError("Invalid local route")
    prefix, separator, model = spec.partition(":")
    if separator:
        engine = prefix
    else:
        model = spec
        engine = next((row.engine for row in catalog.LOCAL_CANDIDATES if row.model == model), None) or (
            next((row.backend for row in catalog.cloud_candidates() if row.model == model), None)
            or ("openrouter" if "/" in model else "openai"))
    if engine in {row.engine for row in catalog.LOCAL_CANDIDATES} and model:
        return engine, model, None
    if engine == "openrouter" and exact_id(model):
        return engine, model, None
    if not any(row.backend == engine and row.model == model for row in catalog.cloud_candidates()):
        raise ValueError(f"Unknown catalog route: {spec}")
    return engine, model, None


def named_route(request):
    """The engine, model and profile `routing.model` names, each None when the request names no model."""
    if request["routing.model"] is None:
        return None, None, request["routing.profile"]
    engine, model, profile = route_selector(request["routing.model"])
    if profile and request["routing.profile"] and profile != request["routing.profile"]:
        raise ValueError("routing.profile conflicts with the profile routing.model names")
    return engine, model, profile or request["routing.profile"]


def admit(request: Request) -> Request:
    """The request as a job takes it: checked against the catalog, with its paths made absolute."""
    try:
        if request["source.location"] is None and request["source.hold"] is None:
            raise ValueError("source.location: a URL, local media, or --hold ROOT SUBJECT is required")
        use_case = catalog.presets.canonical_use_case(request["routing.for"])
        if use_case not in (None, *catalog.presets.USE_CASES):
            raise ValueError("routing.for: unknown use case")
        engine, model, profile = named_route(request)
        backend = request["routing.backend"]
        local_engines = {row.engine for row in catalog.LOCAL_CANDIDATES}
        if engine is None and use_case is None and request["routing.preset"] not in catalog.PRESETS:
            raise ValueError("routing.preset: unknown transcription preset")
        if profile is not None or request["routing.compute_type"] is not None:
            if engine not in local_engines:
                raise ValueError("routing.profile and routing.compute_type need routing.model to name a local model")
            if profile not in COMPUTE_TYPES:
                raise ValueError("routing.compute_type needs routing.profile")
            if not compute_types(engine, profile):
                raise ValueError(f"{engine} does not support the {profile} profile")
            if request["routing.compute_type"] is not None and request["routing.compute_type"] not in compute_types(engine, profile):
                raise ValueError("routing.compute_type is unsupported for the selected profile")
        policy = ProviderPolicy(request)
        if backend == fixture.BACKEND or engine == fixture.BACKEND:
            _validate_fixture(request)
        elif request["routing.fixture_sha256"] is not None:
            raise ValueError("routing.fixture_sha256 needs the fixture backend")
        if engine:
            if backend not in ("auto", "local" if engine in local_engines else engine):
                raise ValueError("routing.backend conflicts with routing.model")
            _validate_hints(policy, engine, model)
        if use_case:
            designated = catalog.use_case_route(use_case)
            designated_engine, designated_model = designated.split(":", 1)
            if engine and (engine, model) != (designated_engine, designated_model):
                raise ValueError(f"routing.for {use_case} selects {designated}; routing.model names another model")
            if backend not in ("auto", designated_engine):
                raise ValueError(f"routing.backend conflicts with {designated}, the routing.for {use_case} model")
            _validate_hints(policy, designated_engine, designated_model)
        if not (backend == fixture.BACKEND or engine == fixture.BACKEND) and (
                fixture.ROUTE in (*request["routing.also"], *(request["readings"] if isinstance(request["readings"], tuple) else ()))
                or any(pin == fixture.ROUTE for _, (_, pin) in request["layers"])):
            raise ValueError("Select the fixture as the primary backend")
        for spec in request["routing.also"]:
            _validate_hints(policy, *route_selector(spec)[:2])
        layer_pins = [(f"layers.{name}", pin) for name, (_, pin) in request["layers"] if pin and name != "regions"]
        if isinstance(request["readings"], tuple):
            layer_pins.extend(("readings", spec) for spec in request["readings"])
        for field, spec in layer_pins:
            try:
                pinned_engine, pinned_model, _ = route_selector(spec)
                candidate = catalog.read_view().candidate(pinned_engine, pinned_model)
                if reason := input_error(pinned_engine, request, candidate):
                    raise ValueError(reason)
            except ValueError as exc:
                raise refusal(field, f"{field}: {exc}") from exc
    except ProviderFailure:
        raise
    except (ValueError, TypeError) as exc:
        raise invalid("request", str(exc)) from exc
    paths = {"routing.for": use_case}
    if backend == fixture.BACKEND or engine == fixture.BACKEND:
        paths["routing.backend"] = fixture.BACKEND
        paths["routing.fixture_sha256"] = fixture.Script.from_environment(request["routing.fixture_sha256"]).digest
    for key in ("source.location", "source.info_json", "source.observations", "output.dir", "output.bundle_dir", "state.jobs_dir"):
        value = request[key]
        if value is not None and not (key == "source.location" and urlparse(value).scheme in ("http", "https")):
            try:
                paths[key] = str(normalize_path(Path(value).expanduser()))
            except (OSError, RuntimeError) as exc:
                raise invalid(key, f"{key}: {getattr(exc, 'strerror', None) or 'Could not resolve request path'}") from exc
    if request["source.hold"] is not None:
        hold_root, hold_subject, hold_archive_id = request["source.hold"]
        try:
            resolved_root = str(resolve_existing_prefix(Path(hold_root).expanduser()))
        except (OSError, RuntimeError) as exc:
            raise invalid("source.hold", f"source.hold: {getattr(exc, 'strerror', None) or 'Could not resolve hold root'}") from exc
        paths["source.hold"] = (resolved_root, hold_subject, hold_archive_id)
    return request.with_values(paths)


def _validate_fixture(request):
    location = request["source.location"]
    if location is not None and (urlparse(location).scheme in ("http", "https") or location == "-"):
        raise ValueError("The fixture backend needs an explicit local media file or hold subject")
    if (request["routing.for"] or request["routing.also"] or request["readings"] not in (None, 0)
            or any(name == "regions" or pin not in (None, fixture.ROUTE)
                   for name, (_, pin) in request["layers"])):
        raise ValueError("The fixture backend accepts one reading, without production routes or region layers")
    if (request["custody.hold_only"] or request.custody() or request["regions.requires_regions"] or request["regions.mode"] == "gate"):
        raise ValueError("The fixture backend cannot gate regions or hold media")
    if any(request[key] for key in ("hints.languages", "hints.prompt", "hints.keywords", "features.max_speakers")):
        raise ValueError("The fixture backend does not accept model hints or speaker constraints")


def _validate_hints(policy, engine, model):
    if engine == fixture.BACKEND:
        return
    request = policy.request
    candidate = next((row for row in catalog.cloud_candidates() if row.backend == engine and row.model == model), None)
    if candidate is None and engine == "openrouter":
        return  # Exact-ID routes are admitted for plain text by the pass resolver.
    if reason := input_error(engine, request, candidate):
        raise ValueError(reason)
    capabilities = candidate.capabilities if candidate else None
    local = next((row for row in catalog.LOCAL_CANDIDATES if row.engine == engine and row.model == model), None)
    languages = request["hints.languages"]
    unsupported = [key for key, enabled, supported in (
        ("hints.prompt", request["hints.prompt"] is not None, capabilities is not None and capabilities.prompt),
        ("hints.keywords", bool(request["hints.keywords"]), capabilities is not None and capabilities.keywords),
        ("hints.languages", bool(languages), (capabilities.language_hints is None or len(languages) <= capabilities.language_hints)
         if capabilities is not None else len(languages) <= 1),
        ("features.speakers", policy.diarization, capabilities is not None and capabilities.diarization),
        ("features.timestamps", policy.timing != "any", policy.timing != "segment" or engine in local_engines_with_segment_timing() or candidate is not None
         and timing_basis(candidate, policy.timing, policy) != "chunk-only"
         and (engine == "openrouter" or capabilities.timestamps or policy.diarization)),
    ) if enabled and not supported]
    unsupported += ["features.max_speakers" if name == "speakers" else f"features.{name}"
                    for name, spec in required_features(policy.features).items()
                    if not feature_supported(candidate or local, name, spec, policy)]
    if unsupported:
        raise ValueError(f"{engine}:{model} cannot honor {', '.join(TABLE[key].flag for key in unsupported)}")


def submit(request: Request, *, bundle_dir=None, operation_key=None, store: JobStore | None = None):
    """Record a job for the request. Its bundle goes to `bundle_dir`, or to the request's `output.bundle_dir`."""
    if not isinstance(request, Request):
        raise invalid("request", "A job takes a resolved request")
    request = admit(request)
    if request[RETENTION] != "evidence":
        raise refusal(RETENTION, "output.retention must be evidence for a durable job; use run")
    bundle_dir = bundle_dir or request["output.bundle_dir"]
    if bundle_dir is None:
        raise refusal("output.bundle_dir", "output.bundle_dir: a job needs a directory for its bundle")
    if store is None:
        with JobStore(default_job_directory(request)) as owned:
            return submit(request, bundle_dir=bundle_dir, operation_key=operation_key, store=owned)
    receipt = submit_job(store, request, bundle_dir, operation_key)
    return ProviderEnvelope("submit", receipt.job_id, receipt, store.job_status(receipt.job_id).status,
                            data={"request_sha256": str(receipt.request_sha256)})


def job_request(entry) -> Request:
    """The request a stored job holds, read back whole; a job stored without one is refused by name."""
    if entry.get("schema") != SCHEMA:
        raise ProviderFailure(Problem.make(ErrorCode.JOB_OUTDATED,
            "The job was submitted in a form that is no longer run; submit it again", field="request",
            arguments={"bundle_dir": "fresh", "operation_key": "mint"}))
    return Request.from_stored({key: entry[key] for key in ("schema", "request")})


def _identifier(job_id):
    try:
        identifier = job_id if isinstance(job_id, OpaqueId) else OpaqueId.parse(job_id)
        if identifier.kind is not IdKind.JOB:
            raise ValueError("expected job identifier")
        return identifier
    except (ValueError, TypeError) as exc:
        raise invalid("job_id", "Expected a job handle") from exc


def job_status(job_id, *, store: JobStore | None = None, setup: str | None = None, jobs_dir: Path | str | None = None):
    if store is None:
        with JobStore(default_job_directory(setup=setup, jobs_dir=jobs_dir), create=False) as owned:
            return job_status(job_id, store=owned)
    snapshot = store.job_status(_identifier(job_id))
    root = next((a for a in reversed(snapshot.attempts) if a.parent_id is None), None)
    handles = root.outcome.handles if root and root.outcome else ()
    return ProviderEnvelope("job status", snapshot.submission.job_id, status=snapshot.status,
        handles=handles, counts={"attempts": len(snapshot.attempts)}, problems=snapshot.problems,
        data={"request_sha256": str(snapshot.submission.request_sha256),
              "bundle_dir": snapshot.submission.request["bundle_dir"],
              "custody_evidence": [location.to_dict() for location in store.custody_locations(snapshot.submission.job_id)],
              "fallbacks": [item.to_dict() for item in snapshot.fallbacks]})


def job_result(job_id, *, store: JobStore | None = None, setup: str | None = None, jobs_dir: Path | str | None = None):
    if store is None:
        with JobStore(default_job_directory(setup=setup, jobs_dir=jobs_dir), create=False) as owned:
            return job_result(job_id, store=owned)
    envelope = job_status(job_id, store=store)
    directory = Path(envelope.data["bundle_dir"])
    if not any(handle.path == "manifest.json" for handle in envelope.handles):
        return replace(envelope, operation="job result")
    phonotope_contracts = {}
    manifest, digest, problems = _verified_bundle(directory, phonotope_contracts=phonotope_contracts)
    if problems:
        integrity = (ReferenceIntegrity.MISSING if all("missing" in p.message.lower() for p in problems)
                     else ReferenceIntegrity.CORRUPT)
        return replace(envelope, operation="job result", status=replace(envelope.status, reference_integrity=integrity),
                       problems=(*envelope.problems, *problems))
    submission = store.job_status(envelope.job_id).submission.request
    expected_job = submission.get("source_job_id", str(envelope.job_id))
    if str(manifest.job_id) != expected_job:
        problem = Problem.make(ErrorCode.BUNDLE_INVALID, "Result bundle belongs to another job", field="manifest.job_id")
        return replace(envelope, operation="job result", status=replace(envelope.status, reference_integrity=ReferenceIntegrity.CORRUPT),
                       problems=(*envelope.problems, problem))
    from .custody import load_custody_evidence
    custody_warnings = []
    attachments = load_custody_evidence(directory, manifest, store.custody_locations(manifest.job_id), warnings=custody_warnings)
    contribution = None
    if submission.get("operation") in ("enrich", "correct"):
        candidates = [EvidenceRecord.from_bytes(read_bytes(directory / a.path)) for a in manifest.records if a.role == "contribution"]
        contribution = next((r for r in candidates if r.data["operation_job_id"] == str(envelope.job_id)), None)
        if (contribution is None or contribution.data["source"]["manifest_sha256"] != submission["source_manifest_sha256"]
                or contribution.data["request_sha256"] != str(store.job_status(envelope.job_id).submission.request_sha256)):
            problem = Problem.make(ErrorCode.BUNDLE_INVALID, "Contribution differs from the authorized job inputs", field="contribution")
            return replace(envelope, operation="job result", status=replace(envelope.status, reference_integrity=ReferenceIntegrity.CORRUPT),
                           problems=(*envelope.problems, problem))
    artifacts = (*manifest.files, *manifest.records, *manifest.projections)
    counts = {"files": len(manifest.files), "records": len(manifest.records), "projections": len(manifest.projections),
              "gaps": len(manifest.gaps), "utterances": 0, "words": 0, "coverage": 0, "review_flags": 0}
    from .evidence import _projection
    inventories = [EvidenceRecord.from_bytes(read_bytes(directory / a.path)) for a in manifest.records
                   if a.role == "transcription-passes"]
    selected = {p["projection"]["path"] for p in inventories[-1].data["passes"] if p.get("projection")} if inventories else None
    for artifact in manifest.projections:
        if selected is not None and submission.get("operation") not in ("enrich", "correct") and artifact.path not in selected:
            continue
        _, rows = _projection(read_bytes(directory / artifact.path))
        for row in rows:
            key = {"utterance": "utterances", "coverage": "coverage", "review-flag": "review_flags"}[row.kind]
            counts[key] += 1
            if row.kind == "utterance":
                counts["words"] += len(row.words)
    return replace(envelope, operation="job result", status=manifest.status, counts=counts,
                   data={**envelope.data, "bundle_id": str(manifest.id),
                         "manifest_sha256": str(digest),
                         "artifacts": [item.to_dict() for item in artifacts],
                         "content_job_id": str(manifest.job_id),
                         "phonotope_contracts": phonotope_contracts,
                         "source_recovery_directory": next((EvidenceRecord.from_bytes(read_bytes(directory / a.path)).data.get("source_recovery_directory")
                             for a in reversed(manifest.records) if a.role == "provider-outcome"), None),
                         "custody_warnings": custody_warnings,
                         "custody_evidence": [location.to_dict() for location, _, _ in attachments],
                         "source_custody": attachments[-1][2].data if attachments else next((EvidenceRecord.from_bytes(read_bytes(directory / a.path)).data
                             for a in reversed(manifest.records) if a.role == "source-custody"), None),
                         **({"projection_id": contribution.data["projection"]["id"]} if contribution else {}),
                         **({"corrected_projection_id": contribution.data["correction"]["projection"]["id"]}
                            if contribution and "correction" in contribution.data else {})})


def run(job_id, *, store: JobStore | None = None, setup: str | None = None, jobs_dir: Path | str | None = None,
        authority=None, policy: ProviderPolicy | None = None,
        runner=subprocess_runner, worker=launch_worker, http_transport=None, region_adapter=None, custodian_runner=None,
        hold_pin=None, prefetched_metadata=None, progress=None, _usage=None):
    keys.adopt_environment()
    if store is None:
        with JobStore(default_job_directory(setup=setup, jobs_dir=jobs_dir), create=False) as owned:
            return run(job_id, store=owned, authority=authority, policy=policy, runner=runner, worker=worker,
                       http_transport=http_transport, region_adapter=region_adapter, custodian_runner=custodian_runner,
                       hold_pin=hold_pin, prefetched_metadata=prefetched_metadata, progress=progress, _usage=_usage)
    identifier = _identifier(job_id)
    snapshot = store.job_status(identifier)
    entry = snapshot.submission.request
    operation = entry.get("operation")
    special = operation in ("enrich", "correct")
    if snapshot.attempts and (special or entry.get("schema") != SCHEMA):
        if operation is None:
            return _replay_checkpoint(identifier, store, progress, _usage)
        return replace(job_result(identifier, store=store), operation="run")
    if operation == "enrich":
        from .enrich import run_enrichment
        return run_enrichment(identifier, snapshot, store=store, policy=policy, runner=runner,
                              worker=worker, authority=authority)
    if operation == "correct":
        from .correct import run_correction
        return run_correction(identifier, snapshot, store=store, authority=authority)
    request = job_request(entry)
    options = (authority, policy, runner, worker, http_transport, region_adapter, custodian_runner, hold_pin,
               prefetched_metadata)
    if _usage is not None:
        return _run_transcription(request, snapshot, store, _usage, *options)
    with usage.account(request, "job run", progress, store.usage_setup(identifier)) as call:
        result = _run_transcription(request, snapshot, store, call, *options)
    return call.envelope(result)


def _run_transcription(request, snapshot, store, call, authority, policy, runner, worker,
                       http_transport, region_adapter, custodian_runner, hold_pin=None, prefetched_metadata=None):
    identifier = snapshot.submission.job_id
    bundle_dir = snapshot.submission.request["bundle_dir"]
    if snapshot.attempts:
        return _reuse(identifier, store, call)
    if request[RETENTION] != "evidence":
        raise refusal(RETENTION, "output.retention must be evidence for a durable job; use run")
    policy = replace(policy, request=request) if policy else ProviderPolicy(request)
    policy = replace(policy, as_of=policy.scope()["as_of"])
    try:
        dispatch_pipeline(store, snapshot.submission, authority,
                          lambda attempt: _execute(request, bundle_dir, policy, store, attempt, runner, worker,
                                                   authority, http_transport, region_adapter, custodian_runner,
                                                   reporting(call.timer), call, hold_pin=hold_pin,
                                                   prefetched_metadata=prefetched_metadata))
    except ProviderFailure as exc:
        if exc.problem.code not in (ErrorCode.INVALID_REQUEST, ErrorCode.DISPATCH_INDETERMINATE) or not store.job_status(identifier).attempts:
            raise
        if not call.started:
            return _reuse(identifier, store, call)
    return replace(job_result(identifier, store=store), operation="run")


def _reuse(identifier, store, call):
    envelope = job_result(identifier, store=store)
    call.reuse(_replay_records(envelope) or ())
    return replace(envelope, operation="run")


def _replay_checkpoint(identifier, store, progress, measurement):
    call = measurement or usage.Call(Request.over({RETENTION: "evidence"}), "job run", progress, None)
    envelope = replace(job_result(identifier, store=store), operation="run")
    records = _replay_records(envelope)
    if not records or not any(record.kind == "transcription-passes" for record in records):
        return envelope
    call.reuse(records)
    return envelope if measurement else call.envelope(envelope)


def _replay_records(envelope):
    from .everyday import _result_records
    verified = _result_records(Path(envelope.data["bundle_dir"]), envelope)
    return verified[1] if verified else None


def provide(request: Request, *, wait=True, bundle_dir=None, operation_key=None, store: JobStore | None = None,
            progress=None, _usage=None, **options):
    if not isinstance(request, Request):
        raise invalid("request", "A job takes a resolved request")
    if _usage is not None or not wait:
        return _provide(request, wait, bundle_dir, operation_key, store, _usage, options)
    with usage.account(request, "provide", progress) as call:
        result = _provide(request, wait, bundle_dir, operation_key, store, call, options)
    return call.envelope(result)


def _provide(request, wait, bundle_dir, operation_key, store, call, options):
    if request[RETENTION] != "evidence":
        raise refusal(RETENTION, "output.retention must be evidence for provide; use run")
    if store is None:
        with JobStore(default_job_directory(request)) as owned:
            return _provide(request, wait, bundle_dir, operation_key, owned, call, options)
    submitted = submit(request, bundle_dir=bundle_dir, operation_key=operation_key, store=store)
    result = run(submitted.job_id, store=store, _usage=call, **options) if wait else submitted
    if wait and request.dictionary_rules and (result.data or {}).get("bundle_dir"):
        from .correct import dictionary_contribution
        result = dictionary_contribution(result, result.data["bundle_dir"], request.dictionary_rules, store,
                                         authority=options.get("authority"))
    return replace(result, operation="provide", receipt=submitted.receipt)


def pass_selections(policy, duration_seconds):
    """The route and policy for each pass, starting with the primary.

    None stands for a pass whose route planning chooses.
    """
    request = policy.request
    primary, prepared, observed = _pass_selection(policy, duration_seconds, request["routing.for"], *named_route(request))
    yield primary, prepared, observed
    if not request["routing.also"]:
        return
    seen = {primary}
    extra = policy.with_values({"routing.for": None, "routing.backend": "auto", "routing.model": None,
                                "routing.profile": None, "routing.compute_type": None})
    for spec in dict.fromkeys(request["routing.also"]):
        route, prepared, observed = _pass_selection(extra, duration_seconds, None, *route_selector(spec))
        if route not in seen:
            seen.add(route)
            yield route, prepared, observed


def _pass_selection(policy, duration, use_case, engine, model, profile):
    observed = None
    if not use_case and engine in {row.engine for row in catalog.LOCAL_CANDIDATES}:
        policy = policy.with_values({"routing.prefer": "local", "routing.fallback": False})
        policy = replace(policy, as_of=policy.scope()["as_of"], catalog_view=policy.catalog_view or catalog.read_view())
        # Composed stages use alternate-profile observations to describe recovery
        # after a partial inference. Keep their full planner view.
        target = LocalTarget(engine, model, profile) if not local_adapter(engine).composed else None
        observed = _observe(policy, duration, local_target=target)
    route = _route(policy, duration, use_case, engine, model, profile, observed=observed)
    return route, policy, observed


def _route(policy, duration_seconds, use_case, engine, model, profile, *, observed=None):
    if use_case:
        return catalog.use_case_route(use_case)
    if policy.request["routing.backend"] == fixture.BACKEND and not engine:
        return fixture.ROUTE
    if not engine:
        return None
    if engine not in {row.engine for row in catalog.LOCAL_CANDIDATES}:
        return f"{engine}:{model}"
    routes, _, _ = observed if observed is not None else _observe(policy, duration_seconds)
    matches = [r for r in routes if r.backend == "local" and r.engine == engine and r.model == model]
    if not matches:
        try:
            digest = resolve_model(model, policy.paths or LocalPaths())
        except LocalError as exc:
            raise ProviderFailure(Problem.make(ErrorCode.MODEL_NOT_VERIFIED, exc.detail,
                                               arguments={"model": model})) from exc
        matches = [r for r in routes if r.backend == "local" and r.engine == engine and r.model_digest == digest]
    if not matches:
        raise invalid("model", "Local model is absent from provider observations")
    if profile is not None:
        matches = [r for r in matches if r.profile == profile]
    if not matches:
        raise invalid("profile", "Local route has no matching runtime profile")
    return next((r for r in matches if r.eligible), matches[0]).id


def requested_plan(policy, duration, facts=None):
    if not layer_plan.enabled(policy.request):
        return None
    request = policy.request
    primary = _route(policy, duration, request["routing.for"], *named_route(request))
    from .content_observations import read_observations
    return layer_plan.build(policy, duration, primary=primary,
                            pin_route=lambda spec: _route(policy, duration, None, *route_selector(spec)),
                            content=read_observations(request, facts.content if facts else None))


def plan_digest(plans, layer_decision=None) -> Sha256:
    """One digest for the passes a request plans: each pass's routes, the routes it skips, and why.

    It covers what planning read and decided, so two requests that differ only in fields planning
    does not read share it.
    """
    passes = [plan if isinstance(plan, dict) else plan.to_dict() for plan in plans]
    body = {"passes": [{key: value for key, value in entry.items() if key != "scope_sha256"} for entry in passes]}
    if layer_decision is not None:
        body["layer_plan"] = layer_decision
    return Sha256.of(json_bytes(body))


def _speaker_mode(policy, selected):
    """Speaker mode a planned route applies: required diarization, or a mode its decision applies."""
    if policy.diarization:
        return "require"
    decision = (selected.features or {}).get("speakers", {})
    return decision.get("mode") if decision.get("decision") == "apply" else None


def _unavailable(code, detail, route=None):
    return Problem.make(ErrorCode(code), detail, arguments={"route": route, "operation": "local runtime status"})


def _recovery_directory(bundle_dir, attempt):
    return Path(bundle_dir).absolute().parent / "source-recovery" / str(attempt.job_id)


def _execute(request, bundle_dir, policy, store, attempt, runner, worker, authority, http_transport, region_adapter,
             custodian_runner, progress, measurement, *, hold_pin=None, prefetched_metadata=None):
    measurement.started = True
    try:
        recovery = _recovery_directory(bundle_dir, attempt)
        with (open_pipeline(Path(bundle_dir), PRODUCER, store, attempt, authority) as (pipeline_runner, work),
              inference_transport(http_transport, HTTPTransport) as transport):
            outcome = pipeline_runner.run(_pipeline(request, policy, attempt.job_id, recovery, runner, worker,
                pipeline_runner.observations, work, transport, region_adapter, custodian_runner, progress, measurement,
                hold_pin=hold_pin, prefetched_metadata=prefetched_metadata, store=store))
            if outcome.status.processing is Processing.SUCCEEDED:
                import shutil
                shutil.rmtree(recovery, ignore_errors=True)
            return outcome
    except ProviderFailure as exc:
        return AttemptOutcome(Status(Processing.FAILED), problems=(exc.problem,))
    except OSError:
        return AttemptOutcome(Status(Processing.FAILED), problems=(Problem.make(ErrorCode.STORAGE_FAILURE,
            "Pipeline requires writable bundle storage", arguments={"operation": "store open"}),))


@dataclass(frozen=True)
class RunValues:
    attempt: AttemptOutcome
    projection: object = None
    inference: EvidenceRecord | None = None
    layers: tuple[str, ...] = ()
    plans: tuple[dict, ...] = ()
    original_media: bool = False
    duration: float | None = None
    language: str | None = None
    layer_plan: dict | None = None
    layer_observations: dict | None = None
    correction_languages: dict | None = None
    projection_sha256: Sha256 | None = None
    execution: dict | None = None


def execute_private(request, work, *, authority=None, policy=None, runner=subprocess_runner, worker=launch_worker,
                    http_transport=None, region_adapter=None, custodian_runner=None, progress=None, measurement=None,
                    dispatch_guard=None, pcm_facts=None, check_audio=None, keep_ogg_opus=False):
    keys.adopt_environment()
    policy = replace(policy, request=request) if policy else ProviderPolicy(request)
    policy = replace(policy, as_of=policy.scope()["as_of"])
    sink = MemorySink(authority)
    pipeline_runner = Runner(sink)
    try:
        sink.start(request.stored())
    except ProviderFailure as exc:
        return RunValues(AttemptOutcome(Status(Processing.UNAVAILABLE), problems=(exc.problem,)))
    with inference_transport(http_transport, HTTPTransport) as transport:
        return pipeline_runner.run(_pipeline(request, policy, sink.job_id, work, runner, worker,
            pipeline_runner.observations, work, transport, region_adapter, custodian_runner, reporting(progress),
            measurement, dispatch_guard, pcm_facts, check_audio, keep_ogg_opus))


def _pipeline(request, policy, job_id, recovery, runner, worker, observations, work, http_transport,
              region_adapter, custodian_runner, progress, measurement=None, dispatch_guard=None, pcm_facts=None,
              check_audio=None, keep_ogg_opus=False, hold_pin=None, prefetched_metadata=None, store=None):
    acquired = prepared = segmentation = planned = projection = projection_ref = acquisition_ref = inference_ref = None
    fallbacks, problems = [], []
    status = Status(Processing.UNAVAILABLE, context_currency=ContextCurrency.CURRENT)
    languages, retain_source, hold_only = request["hints.languages"], request["custody.retain_source"], request["custody.hold_only"]
    plans = []
    references = []
    references.append((yield from record_to(EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "request", PRODUCER,
        {"schema": SCHEMA}, Status(Processing.SUCCEEDED), (), request.identity_document()))))
    references.append((yield from record_to(EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "request-retention",
        PRODUCER, {}, Status(Processing.SUCCEEDED), (),
        {"mode": request["evidence.requests"], "payload_storage": "bundle",
         "representation": "body" if request["evidence.requests"] == "full" else "audio-free-recipe",
         "job_store_payload_storage": "artifact-reference"}))))
    background = measurement.background if measurement else None
    may_defer = background is not None and policy.timing == "any" and not policy.diarization and not policy.features
    cloud_budget = CloudBudget(dispatch_guard=dispatch_guard, defer_generation=may_defer)
    if measurement:
        measurement.budget = cloud_budget
        if measurement.surface in usage.EXPOSURE_SURFACES and request[RETENTION] == "receipt":
            cloud_budget.attempts = AttemptTelemetry()
    lookup_transport = http_transport
    cloud_outputs = []
    source_custody = custody_ref = None
    download_work = None
    reconciliation_started = False
    pending_rows = ()
    original_formats = {}
    layer_decision = None
    layer_observation = None
    try:
        from .custody import keeping_client, keep_acquired_stage
        if request["routing.backend"] == fixture.BACKEND:
            client, retention_reason = None, None
        else:
            client, retention_reason = keeping_client(retain_source, hold_only, request.custody(), invoke=custodian_runner)
        retain_local = retain_source and client is None and not hold_only
        progress("acquire")
        hold_input = request["source.hold"]
        source_is_url = hold_input is None and urlparse(request["source.location"]).scheme in ("http", "https")
        if hold_input is not None:
            hold_root, hold_subject, hold_archive_id = hold_input
            acquired = yield from acquire_hold_stage(hold_root, hold_subject, expected_archive_id=hold_archive_id,
                                                     retain_source=retain_local, runner=runner,
                                                     custodian_runner=custodian_runner, check_audio=check_audio,
                                                     work_directory=work, hold_pin=hold_pin)
        elif source_is_url:
            preserve_download = retain_source or hold_only
            download_work = recovery if preserve_download else work
            download_work.mkdir(parents=True, exist_ok=True)
            acquired = yield from acquire_url_stage(request["source.location"], work_directory=download_work, runner=runner,
                                   cookies_from_browser=request["source.cookies_from_browser"], retain_source=retain_local,
                                   preserve_on_failure=preserve_download, prefetched_metadata=prefetched_metadata)
        else:
            provenance = None
            if request["source.info_json"]:
                info_bytes = read_bytes(Path(request["source.info_json"]))
                info = json_object(info_bytes, "info_json")
                format_id = info.get("format_id")
                provenance = SuppliedProvenance(info_bytes, format_id=format_id if isinstance(format_id, str) else None)
            acquired = yield from acquire_local_stage(Path(request["source.location"]), provenance=provenance,
                retain_source=retain_local, runner=runner, pcm_facts=pcm_facts, check_audio=check_audio)
        if measurement:
            measurement.duration = acquired.facts.duration
        if check_audio and (source_is_url or pcm_facts is not None):
            check_audio(acquired.path, runner)
        acquisition_record = acquired.observation
        tool = acquisition_record.data.get("yt_dlp") or acquisition_record.producer.to_dict()
        acquisition_ref = yield from record_to(EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "provider-acquisition", PRODUCER,
            {}, Status(Processing.SUCCEEDED), (acquired.record,),
            {"acquired_at": time.time(), "tool": tool["package"], "tool_version": tool["version"],
             "format_id": acquired.format_id,
             "url": acquisition_record.options.get("url") or acquisition_record.data.get("canonical_url"),
             "supplier_asserted": bool(acquisition_record.data.get("provenance"))}))
        references.append(acquisition_ref)
        acquired, source_custody, custody_ref = yield from keep_acquired_stage(acquired, client=client,
            keep=retain_source, only_hold=hold_only, reason=retention_reason, store=store)
        references.append(custody_ref)
        if source_custody["disposition"] == "not-kept":
            raise invalid("custody", "Source hold failed: " + source_custody["reason"]
                          + "; source remains at " + source_custody["recovery_source"])
        derived_audio = acquired.facts.codec != "opus" or any(s.get("codec_type") != "audio" for s in acquired.facts.streams)
        retain_audio = request["evidence.retained_audio"] or (
            not hold_only and retain_source and (source_custody["disposition"] != "held" or derived_audio)
        )
        duration = raw.quote_duration(request, policy, acquired.facts)
        policy = replace(policy, catalog_view=policy.catalog_view or catalog.read_view())
        decision = requested_plan(policy, duration, acquired.facts)

        def record_layer_decision(decision, *inputs):
            nonlocal layer_decision
            layer_decision = decision.document()
            layer_plan_ref = yield from record_to(EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "layer-plan",
                PRODUCER, {}, Status(Processing.UNAVAILABLE if decision.problems else Processing.SUCCEEDED),
                (acquired.record, *inputs), layer_decision))
            references.append(layer_plan_ref)
            if decision.problems:
                raise ProviderFailure(decision.problems[0])
            return layer_plan_ref

        if decision and decision.problems:
            yield from record_layer_decision(decision)
        early_pass = None
        explicit_engine, _, _ = named_route(request)
        local = local_adapter(explicit_engine) if explicit_engine in {
            row.engine for row in catalog.LOCAL_CANDIDATES} else None
        local_only = (request["routing.backend"] == "local" or local is not None
                      or request["routing.offline"] or not policy.allow_cloud)
        direct = bool(local and local.direct_pcm and not retain_audio and not decision
                      and not request["routing.also"] and not request["readings"])
        early_selection = None
        if direct:
            # Reject unavailable models before decoding a potentially long source.
            early_selection = next(pass_selections(policy, duration))
            selection, pass_policy, observed = early_selection
            early_pass = resolve_pass(pass_policy, duration, route=selection, observed=observed)
            if early_pass[0].problems:
                raise ProviderFailure(early_pass[0].problems[0])
        if raw.eligible(request, policy, acquired.facts) and (decision or not local_only):
            if decision:
                formats = {c.route: raw.source_format(acquired.facts, c.selected, c.policy.catalog_view)
                           for c in decision.passes}
            else:
                selection, pass_policy, observed = next(pass_selections(policy, duration))
                early_pass = resolve_pass(pass_policy, duration, route=selection, observed=observed)
                resolved, pinned = early_pass
                routes = RoutePlan.from_dict(resolved.data).routes if resolved.data else ()
                formats = {s.route.id: raw.source_format(acquired.facts, s, pinned.catalog_view) for s in routes}
            if formats:
                if all(formats.values()):
                    original_formats = formats
        progress("prepare")
        if original_formats:
            prepared, segmentation, planned = yield from raw.plan_original(acquired)
        else:
            prepared = yield from prepare_audio(acquired, work_directory=work, runner=runner, direct_pcm=direct,
                                 retain_pcm=request["evidence.reference_pcm"], retain_audio=retain_audio)
            segmentation = yield from segment_audio_stage(prepared, segmenter=FixedSegmenter(request["audio.chunk_seconds"]))
            planned = yield from plan_chunks_stage(prepared, segmentation, limits=local_adapter(DEFAULT_ENGINE).limits())
        shared_planned = planned
        shared_segmentation = segmentation
        if decision:
            if prepared.duration > duration and not original_formats:
                duration = prepared.duration
                decision = requested_plan(policy, duration, acquired.facts)
            layer_plan_ref = yield from record_layer_decision(decision, planned.record)
        if decision:
            selections = ((c.route, c.policy, c.plan, None) for c in decision.passes)
        else:
            candidates = (early_selection,) if early_selection else pass_selections(policy, duration)
            selections = ((selection, pass_policy, None, observed)
                          for selection, pass_policy, observed in candidates)
        passes = []
        region_results, region_maps, region_plans = {}, {}, {}

        def observe_regions(provider):
            progress("regions", provider=provider)
            result = yield from classify_regions_stage(observations, prepared, shared_planned, shared_segmentation,
                provider=provider, paths=policy.paths, adapter=region_adapter, work_directory=work)
            region_results[provider] = result
            passes.append(result.entry)
            references.append(result.record)
            if result.integrity_failure:
                raise ProviderFailure(result.problem)
            return result

        regions = decision.layers.get("regions", {}) if decision else {}
        if regions.get("mode") == "require":
            result = yield from observe_regions(regions["supplier"])
            if result.problem or result.entry["status"]["result_kind"] == "partial":
                if result.problem:
                    problems.append(result.problem)
                raise refusal("layers.regions", "Required layer regions was not supplied by its planned provider")
        primary = None
        confidence_mode = (policy.features or {}).get("word_confidence", {}).get("mode")
        confidence_chunks = {}
        completed_routes = set()
        observations_by_reading = {}
        for selection, pass_policy, chosen_plan, observed in selections:
            if selection in completed_routes:
                continue
            if primary is not None and status.processing is Processing.CANCELLED:
                break
            planned, segmentation = shared_planned, shared_segmentation
            projection, projection_ref, inference_ref = None, None, None
            pending_rows = ()
            text_entry = None
            language_pass, window_languages = None, None
            status = Status(Processing.UNAVAILABLE, context_currency=ContextCurrency.CURRENT)
            if chosen_plan is not None:
                resolved = ProviderEnvelope("plan resolve", status=Status(), data=chosen_plan.to_dict())
            else:
                resolved, pass_policy = early_pass or resolve_pass(
                    pass_policy, duration, route=selection, observed=observed)
            if resolved.data is None:
                raise ProviderFailure(resolved.problems[0])
            plans.append(resolved.data)
            route_plan = RoutePlan.from_dict(resolved.data)
            if request["routing.backend"] == fixture.BACKEND and resolved.problems:
                raise ProviderFailure(resolved.problems[0])
            execution_policy = pass_policy.with_values({"routing.prefer": route_plan.policy["prefer"],
                "routing.fallback": route_plan.policy["fallback"] and not decision})
            pass_confidence = confidence_mode or (decision.layers.get("confidence", {}).get("mode")
                if decision and decision.layers.get("confidence", {}).get("reading") == selection else None)
            snapshot = (yield from publish_bytes(pass_policy.catalog_view.snapshot_bytes, extension="json",
                                                  role="catalog-snapshot", field="catalog"))
            route_ref = yield from record_to(EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "route-plan", PRODUCER,
                policy.scope(), resolved.status, (snapshot, *((layer_plan_ref,) if decision else ())), route_plan.to_dict()))
            references.append(route_ref)
            price_refs = {}
            for selected in route_plan.routes:
                route = selected.route
                price_refs[route.id] = yield from record_to(EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "price-evidence", PRODUCER,
                    policy.scope(), Status(Processing.SUCCEEDED), (snapshot, route_ref), route.price_evidence))
            failure = None
            previous = None
            if not decision and not any((entry.route.backend in ("local", fixture.BACKEND)) == (execution_policy.prefer == "local")
                       for entry in route_plan.routes):
                routing_refusal = first_refusal(route_plan)
                if routing_refusal:
                    previous, failure = routing_refusal
            local_failure = failure if previous and previous.startswith("local:") else None
            for selected_index, selected in enumerate(route_plan.routes):
                route = selected.route
                adapter = local_adapter(route.engine) if route.backend == "local" else None
                if failure and route.backend == "local" and previous.startswith("local:") and (
                        failure.code is ErrorCode.LOCAL_RESOURCES_UNAVAILABLE):
                    continue
                if previous is not None:
                    crossing = previous.startswith("local:") != (route.backend == "local")
                    if crossing and (not execution_policy.fallback or previous.startswith("local:")
                                     and not cloud_fallback_allowed(failure.code.value)):
                        problems.append(failure)
                        break
                    fallback = Fallback(previous, route.id, failure, replace(route.cost, price_evidence=price_refs[route.id]))
                    fallbacks.append(fallback)
                    progress("fallback", previous=previous, route=route.id, reason=failure.code.value)
                    yield Fallbacks(tuple(fallbacks))
                region_policy = policy_values(selected.region_policy)
                detected = None
                if region_policy.mode != "off":
                    if region_policy.provider not in region_results:
                        region_result = yield from observe_regions(region_policy.provider)
                        if region_result.problem:
                            problems.append(region_result.problem)
                    region_result = region_results[region_policy.provider]
                    if region_policy.requires_regions and region_result.problem is not None:
                        failure, previous = region_result.problem, route.id
                        continue
                    detected = region_result.detected
                if detected is None:
                    segmentation, execution_plan = shared_segmentation, shared_planned
                elif region_result.problem is not None:
                    segmentation = detected
                    execution_plan = yield from plan_chunks_stage(prepared, segmentation,
                                                 limits=shared_planned.plan.engine_limits)
                else:
                    map_key = canonical_bytes({"policy": selected.region_policy, "detected": detected.record.to_dict()})
                    if map_key not in region_maps:
                        region_maps[map_key] = yield from segment_audio_stage(prepared,
                            segmenter=RegionSegmenter(detected, region_policy, request["audio.chunk_seconds"]))
                    segmentation = region_maps[map_key]
                    skips_audio = any(r.selection is Selection.NOT_SELECTED for r in segmentation.speech_map.regions)
                    planner_adapter = adapter if adapter is not None and adapter.composed else local_adapter(DEFAULT_ENGINE)
                    limits = planner_adapter.limits(skips_audio=skips_audio)
                    plan_key = (map_key, planner_adapter.engine)
                    if plan_key not in region_plans:
                        region_plans[plan_key] = yield from plan_chunks_stage(prepared, segmentation, limits=limits,
                            padding_seconds=region_policy.padding_seconds if skips_audio else
                                            shared_planned.plan.options["padding_seconds"])
                    execution_plan = region_plans[plan_key]
                language_pass, window_languages = None, None
                transport = lookup_transport
                scripted = route.backend == fixture.BACKEND
                if scripted:
                    engine = fixture.FixtureEngine()
                elif adapter:
                    engine = adapter.engine_runner(_infer_stage, worker)
                else:
                    engine = cloud_engine(route.backend, transport)
                if adapter and adapter.limit and not adapter.composed:
                    execution_plan = yield from bound_plan_stage(prepared, execution_plan, max_input_seconds=adapter.limit)
                if execution_plan.plan.chunks and adapter and adapter.automatic_language_probe and not languages:
                    execution_plan = yield from bound_plan_stage(prepared, execution_plan, max_input_seconds=adapter.limit)
                    progress("identify-language")
                    window_languages, lid_entry, language_pass, lid_problems = yield from identify_language_stage(
                        observations, execution_plan, segmentation, prepared, policy=execution_policy, work=work,
                        worker=worker, infer_worker=_infer_stage, profile=route.profile)
                    lid_entry["source_plan_id"] = str(shared_planned.plan.id)
                    passes.append(lid_entry)
                    problems.extend(lid_problems)
                context = EngineContext(execution_policy, work, execution_plan, prepared,
                                        route_ref, price_refs[route.id], runner, cloud_budget,
                                        local_compute_type=request["routing.compute_type"] if primary is None else None,
                                        available_local_profiles=tuple(dict.fromkeys(r.profile for r in
                                            (*[s.route for s in route_plan.routes], *[s.route for s in route_plan.skipped])
                                            if r.backend == "local" and r.eligible and r.model_digest == route.model_digest)),
                                        recovery_preset=request["routing.preset"], languages=languages, prompt=request["hints.prompt"],
                                        keywords=request["hints.keywords"], timing=pass_policy.timing,
                                        speakers=(decision.layers["speakers"]["mode"] if decision and
                                            decision.layers.get("speakers", {}).get("reading") == selection
                                            else _speaker_mode(pass_policy, selected)),
                                        request_retention=request["evidence.requests"],
                                        window_languages=window_languages, language_ref=language_pass,
                                        progress=progress, original_format=original_formats.get(route.id),
                                        keep_original=keep_ogg_opus and acquired.facts.container == "ogg"
                                            and acquired.facts.codec == "opus")
                if not execution_plan.plan.chunks:
                    from .engines import EngineResult
                    abstention = yield from record_to(EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "transcription-abstention",
                        PRODUCER, {"route": route.id}, Status(Processing.ABSTAINED),
                        (segmentation.record, execution_plan.record), {"reason": "no selected cores"}))
                    result = EngineResult(execution_plan, abstention, (), Processing.ABSTAINED)
                elif (language_pass is not None and not any(w["language"] for w in window_languages.values())):
                    from .engines import EngineResult
                    result = EngineResult(execution_plan, language_pass, (), Processing.UNAVAILABLE,
                                          lid_problems[0] if lid_problems else Problem.make(ErrorCode.LANGUAGE_REQUIRED,
                                          "No identified language is available", arguments={"operation": "enrich"}))
                else:
                    progress("transcribe", route=route.id)
                    result = yield from engine.infer(route, context, local_failure or failure)
                    if not (adapter or scripted):
                        following = route_plan.routes[selected_index + 1:]
                        candidates = [(s.route, price_refs[s.route.id]) for s in following
                                      if s.route.backend != "local" and s.region_policy == selected.region_policy]
                        def continued(previous_route, next_route, reason, price_ref):
                            fallbacks.append(Fallback(previous_route.id, next_route.id, reason,
                                replace(next_route.cost, price_evidence=price_ref)))
                            progress("fallback", previous=previous_route.id, route=next_route.id, reason=reason.code.value)
                            yield Fallbacks(tuple(fallbacks))
                        result = yield from continue_rate_limited(route, result, context, candidates, transport, continued)
                failure, inference_ref, rows, worker_status = result.unavailable, result.evidence, result.rows, result.status
                planned = result.planned
                pending_rows = rows
                if failure is not None:
                    if route.backend == "local":
                        local_failure = failure
                    previous = route.id
                    references.append(inference_ref)
                    if execution_policy.cloud_route_order and failure.code in (
                            ErrorCode.COST_CEILING_EXCEEDED, ErrorCode.COST_UNVERIFIABLE):
                        problems.append(failure)
                        break
                    continue
                problems.extend(result.problems)
                text_entry, text_pass = yield from record_pass(observations, "transcribe", route.id, planned, segmentation,
                    status=Status(worker_status, ResultKind.NONE if worker_status is Processing.ABSTAINED else
                                  ResultKind.PARTIAL if partial_windows(rows) or worker_status is not Processing.SUCCEEDED
                                  else ResultKind.NONEMPTY if any(r["record"] == "segment" for r in rows) else ResultKind.SUCCESSFUL_EMPTY), inference=inference_ref,
                    consumed=(prepared.record, *((language_pass,) if language_pass else ())),
                    chunk_routes=result.chunk_routes)
                text_entry["source_plan_id"] = str(shared_planned.plan.id)
                passes.append(text_entry)
                timing_pass, route_passes = None, [text_entry]
                if (route.backend == "local" and policy.timing == "word" and worker_status is Processing.SUCCEEDED
                        and not any(r["record"] == "truncation" for r in rows)
                        and any(r["record"] == "segment" and r["native"]["text"] and not r["native"].get("words")
                                for r in rows)):
                    if not languages and window_languages is None:
                        progress("identify-language")
                        window_languages, lid_entry, language_pass, lid_problems = yield from identify_language_stage(
                            observations, planned, segmentation, prepared, policy=execution_policy, work=work,
                            worker=worker, infer_worker=_infer_stage)
                        lid_entry["source_plan_id"] = str(shared_planned.plan.id)
                        passes.append(lid_entry)
                        problems.extend(lid_problems)
                    progress("align")
                    rows, align_entry, timing_pass, align_problems = yield from align_stage(observations, planned, segmentation, prepared, rows,
                        policy=execution_policy, work=work, worker=worker, infer_worker=_infer_stage, text_ref=text_pass,
                        language=languages, profile=route.profile if route.backend == "local" else None,
                        window_languages=window_languages)
                    align_entry["source_plan_id"] = str(shared_planned.plan.id)
                    passes.append(align_entry)
                    route_passes.append(align_entry)
                    problems.extend(align_problems)
                projection = project(rows, planned.plan, segmentation.speech_map, job_id=job_id,
                                     references=(inference_ref, planned.record, segmentation.record),
                                     language=languages[0] if languages else None)
                native_language = bool(adapter and adapter.native_language) or bool(
                    scripted and result.observation and result.observation.data.get("language"))
                projection = yield from select_layers_stage(projection, text_ref=text_pass, timing_ref=timing_pass,
                    language_ref=language_pass or (text_pass if languages or native_language else None),
                    language_basis="identified" if language_pass else "supplier-hint" if languages
                                   else "native" if native_language else None)
                projection = replace(projection, header=replace(projection.header, options={**projection.header.options,
                    "route": route.id, "source_plan_id": str(shared_planned.plan.id),
                    **({"chunk_routes": result.chunk_routes} if result.chunk_routes else {})}))
                if pass_confidence:
                    projection, confidence_chunks[projection.header.id] = yield from observe_words(
                        projection, inference=inference_ref, requests=result.observation.data.get("requests", ())
                        if result.observation else (), local_route=route if route.backend == "local" else None,
                        catalog_view=pass_policy.catalog_view if decision else None)
                projection_ref = yield from _publish_projection(projection)
                processing, result_kind = job_outcome(route_passes, nonempty=bool(projection.utterances))
                status = Status(processing, result_kind, context_currency=ContextCurrency.CURRENT)
                break
            else:
                if failure:
                    if not execution_policy.fallback and selection is None:
                        failure = with_routing_recovery(failure, execution_policy.prefer)
                    problems.append(failure)
                problems.extend(p for p in resolved.problems if p.code not in {item.code for item in problems})
                for skipped in route_plan.skipped:
                    if skipped.reason == "ineligible" and skipped.route.backend != "local":
                        for code in ("cost-ceiling-exceeded", "cost-unverifiable"):
                            if code in skipped.eligibility_reasons and ErrorCode(code) not in {p.code for p in problems}:
                                problems.append(Problem.make(ErrorCode(code),
                                    unverifiable_price(skipped.route.id, skipped.route.price_evidence)
                                    if code == "cost-unverifiable" else
                                    "Cloud estimate exceeds --max-cost; raise --max-cost or make the local route available",
                                    arguments={"route": skipped.route.id, "flag": "--max-cost", "max_cost_usd": policy.max_cost_usd,
                                               "estimate": skipped.route.cost.to_dict()}))
                if not problems:
                    problems.append(Problem.make(ErrorCode.ROUTE_EXHAUSTED, "No executable route remains"))
            if projection is None:
                projection = project(pending_rows, planned.plan, segmentation.speech_map, job_id=job_id,
                                     references=tuple(dict.fromkeys((*references, planned.record, segmentation.record))),
                                     language=languages[0] if languages else None)
                projection = replace(projection, header=replace(projection.header, options={**projection.header.options,
                    "source_plan_id": str(shared_planned.plan.id), "route": selection}))
                projection_ref = yield from _publish_projection(projection)
            if projection.header.options.get("route"):
                completed_routes.add(projection.header.options["route"])
            pass_refs = tuple(r for r in (projection_ref, inference_ref, planned.record, segmentation.record) if r)
            references.extend(pass_refs)
            if text_entry is not None:
                entry = text_entry
                entry.update(projection_id=str(projection.header.id), projection=projection_ref.to_dict())
                entry["references"].extend(r.to_dict() for r in pass_refs if r.to_dict() not in entry["references"])
            else:
                entry, pass_ref = yield from record_pass(observations, "transcribe", projection.header.options.get("route"), planned, segmentation,
                    status=status, inference=inference_ref, consumed=(prepared.record,), outputs=(projection_ref,))
                entry.update(projection_id=str(projection.header.id), projection=projection_ref.to_dict())
                passes.append(entry)
            if primary is None:
                primary = (planned, segmentation, projection, projection_ref, inference_ref, status)
            if decision:
                observations_by_reading[selection] = (planned, projection, projection_ref, inference_ref)
            if inference_ref and not (adapter or scripted) and inference_ref == result.evidence:
                cloud_outputs.append((entry, result, context, segmentation, projection, text_pass if text_entry else None,
                                      language_pass, window_languages))
        if any(result.status is Processing.CANCELLED for _, result, *_ in cloud_outputs):
            raise KeyboardInterrupt
        reconciliation_started = True
        deferred = _defer_generation(measurement, cloud_budget, policy)
        if not deferred:
            if cloud_budget.requests:
                progress("reconcile")
            yield from _reconcile_safely(cloud_budget, lookup_transport,
                max_seconds=policy.cloud_retry["generation_lookup_max_seconds"],
                scaled=policy.timing != "any" or bool(decision and
                    any(decision.layers.get(name, {}).get("decision") == "planned"
                        for name in ("segments", "words", "confidence", "speakers"))))
        for entry, result, context, segments, prior_projection, text_ref, language_ref, window_languages in (
                () if deferred else cloud_outputs):
            try:
                enriched = yield from enrich_result(result, context)
            except Exception as exc:
                yield from _generation_error(exc)
                enriched = result
            inference, rows = enriched.evidence, enriched.rows
            needs_alignment = (policy.timing == "word" and enriched.status is Processing.SUCCEEDED
                and not any(r["record"] == "truncation" for r in rows)
                and any(r["record"] == "segment" and r["native"]["text"] and not r["native"].get("words")
                        and not r["native"].get("audio_event")
                        for r in rows))
            if enriched.rows == result.rows and not needs_alignment:
                entry["inference"] = inference.to_dict()
                entry["references"].append(inference.to_dict())
                if primary and primary[2].header.id == prior_projection.header.id:
                    primary = (*primary[:4], inference, primary[5])
                if decision:
                    observations_by_reading[entry["route"]] = (enriched.planned, prior_projection,
                        Reference.from_dict(entry["projection"]), inference)
                continue
            if text_ref:
                text_entry, text_ref = yield from record_pass(observations, "transcribe", entry["route"], enriched.planned, segments,
                    status=Status.from_dict(entry["status"]), inference=inference,
                    consumed=(context.prepared.record,), chunk_routes=enriched.chunk_routes)
                timing_ref = None
                if needs_alignment:
                    if not languages and window_languages is None:
                        progress("identify-language")
                        window_languages, lid_entry, language_ref, lid_problems = yield from identify_language_stage(
                            observations, enriched.planned, segments, context.prepared, policy=context.policy,
                            work=work, worker=worker, infer_worker=_infer_stage)
                        lid_entry["source_plan_id"] = str(shared_planned.plan.id)
                        passes.append(lid_entry)
                        problems.extend(lid_problems)
                    progress("align")
                    rows, align_entry, timing_ref, align_problems = yield from align_stage(observations, enriched.planned, segments,
                        context.prepared, rows, policy=context.policy, work=work, worker=worker, infer_worker=_infer_stage,
                        text_ref=text_ref, language=languages, window_languages=window_languages)
                    align_entry["source_plan_id"] = str(shared_planned.plan.id)
                    passes.append(align_entry)
                    problems.extend(align_problems)
                updated = project(rows, enriched.planned.plan, segments.speech_map, job_id=job_id,
                    references=(inference, enriched.planned.record, segments.record),
                    language=languages[0] if languages else None)
                updated = yield from select_layers_stage(updated, text_ref=text_ref, timing_ref=timing_ref,
                    language_ref=language_ref or (text_ref if languages else None),
                    language_basis="identified" if language_ref else "supplier-hint" if languages else None)
                updated = replace(updated, header=replace(updated.header, options={**updated.header.options,
                    **{key: prior_projection.header.options[key] for key in
                       ("route", "source_plan_id", "chunk_routes") if key in prior_projection.header.options}}))
                if confidence_mode or (decision and decision.layers.get("confidence", {}).get("reading") == entry["route"]):
                    updated, confidence_chunks[updated.header.id] = yield from observe_words(
                        updated, inference=inference, requests=enriched.observation.data.get("requests", ())
                        if enriched.observation else (), catalog_view=context.policy.catalog_view if decision else None)
                updated_ref = yield from _publish_projection(updated)
                entry.update(text_entry)
                entry.update(projection=updated_ref.to_dict(), projection_id=str(updated.header.id))
                entry["references"].append(updated_ref.to_dict())
            else:
                updated, updated_ref = prior_projection, Reference.from_dict(entry["projection"])
            entry["inference"] = inference.to_dict()
            entry["references"].append(inference.to_dict())
            if primary and primary[2].header.id == prior_projection.header.id:
                primary = (enriched.planned, segments, updated, updated_ref, inference, primary[5])
            if decision:
                observations_by_reading[entry["route"]] = (enriched.planned, updated, updated_ref, inference)
        if primary:
            planned, segmentation, projection, projection_ref, inference_ref, status = primary
            inference_data = observations.records[inference_ref.path].data if inference_ref else {}
            speaker_requests = inference_data.get("speaker_observations", inference_data.get("requests", ()))
            speakers = speaker_layer("require" if policy.diarization else (policy.features or {}).get(
                "speakers", {}).get("mode"), speaker_requests, text_available=any(
                p["kind"] == "transcribe" and p["status"]["processing"] == "succeeded" for p in passes))
            confidence = word_confidence_layer(confidence_mode, confidence_chunks.get(projection.header.id),
                                               binding=projection.header.options.get("word_observations"))
            processing, result_kind = job_outcome(passes, nonempty=any(p["status"]["result_kind"] == "nonempty"
                                                for p in passes if p["kind"] == "transcribe") or bool(projection.utterances),
                                                partial=layer_incomplete(speakers) or layer_incomplete(confidence))
            planned_layers = None
            if decision:
                from .layer_evidence import observe_layers
                layer_ref, planned_layers = yield from observe_layers(decision, layer_plan_ref, prepared,
                    observations_by_reading, observations, passes, confidence_chunks)
                references.append(layer_ref)
                if request[RETENTION] != "evidence":
                    retained = observations.records[layer_ref.path].data
                    layer_observation = {**retained, "readings": []}
                    for item in retained["readings"]:
                        reading = dict(item)
                        _, observed, _, observed_inference = observations_by_reading[reading["route"]]
                        data = observations.records[observed_inference.path].data if observed_inference else {}
                        if data.get("route_kind") == "local":
                            model = observed_local_model(data)
                            reading["reported_models"] = [model] if model else []
                        else:
                            reading["reported_models"] = list(dict.fromkeys(
                                r["reported_model"] for r in data.get("requests", ())
                                if r.get("reported_model") and r.get("status") == "succeeded"))
                        reading["utterances"] = [u.to_dict() for u in observed.utterances]
                        binding = observed.header.options.get("word_observations")
                        if binding:
                            reading["word_observations"] = observations.records[binding["path"]].data
                        layer_observation["readings"].append(reading)
                for name, layer in planned_layers.items():
                    if layer_incomplete(layer):
                        problems.append(Problem.make(ErrorCode.ROUTE_EXHAUSTED,
                            f"Required layer {name} was not supplied", field=f"layers.{name}",
                            arguments={"reason": layer.get("reason"), "route": layer.get("reading")}))
                        if result_kind is not ResultKind.NONE:
                            result_kind = ResultKind.PARTIAL
            if inference_data.get("route_kind") == fixture.BACKEND and processing is Processing.FAILED and not projection.utterances:
                result_kind = ResultKind.NONE
            status = replace(status, processing=processing, result_kind=result_kind)
            passes_ref = yield from record_to(EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "transcription-passes", PRODUCER,
                {"primary_projection_id": str(projection.header.id) if projection else None}, status,
                tuple(dict.fromkeys(r for p in passes for r in (Reference.from_dict(ref) for ref in p["references"]))),
                {"passes": passes, "source_plan_id": str(shared_planned.plan.id)}))
            references.append(passes_ref)
            references.append((yield from layer_outcomes_stage(projection, timing=policy.timing, languages=languages,
                passes=passes, speakers=speakers, word_confidence=confidence, requested_layers=planned_layers)))
    except KeyboardInterrupt as exc:
        if not reconciliation_started:
            yield from _reconcile_safely(cloud_budget, lookup_transport, max_seconds=0)
        reconciliation_started = True
        if cloud_budget.requests:
            yield from _generation_error(exc)
        status = Status(Processing.CANCELLED, ResultKind.PARTIAL, context_currency=ContextCurrency.CURRENT)
        if cloud_outputs and primary:
            planned, segmentation, projection, projection_ref, inference_ref, _ = primary
            references.append((yield from record_to(EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "transcription-passes",
                PRODUCER, {"primary_projection_id": str(projection.header.id)}, status,
                tuple(dict.fromkeys(Reference.from_dict(ref) for p in passes for ref in p["references"])),
                {"passes": passes, "source_plan_id": str(shared_planned.plan.id)}))))
    except (ProviderFailure, OSError, ValueError, KeyError, TypeError) as exc:
        problem = exc.problem if isinstance(exc, ProviderFailure) else Problem.make(ErrorCode.INVALID_REQUEST,
            "Pipeline input or stage output is invalid", arguments={"operation": "submit"})
        problems.append(problem)
        if layer_decision and decision.problems:
            problems.extend(decision.problems[1:])
        # A refusal of the media before it is planned leaves no transcription to be partial.
        planning_failure = layer_decision is not None and bool(decision.problems)
        refused = problem.code is ErrorCode.INVALID_REQUEST and (
            planned is None or planning_failure or problem.field == "layers.regions")
        processing = Processing.UNAVAILABLE if planning_failure and not refused else Processing.FAILED
        partial = acquired and not refused and not planning_failure
        status = Status(processing, ResultKind.PARTIAL if partial else ResultKind.NONE, context_currency=ContextCurrency.CURRENT)
    finally:
        if prepared:
            prepared.close()
    if not reconciliation_started and not _defer_generation(measurement, cloud_budget, policy):
        if cloud_budget.requests:
            progress("reconcile")
        try:
            yield from _reconcile_safely(cloud_budget, lookup_transport,
                              max_seconds=policy.cloud_retry["generation_lookup_max_seconds"])
        except KeyboardInterrupt as exc:
            if cloud_budget.requests:
                yield from _generation_error(exc)
            status = replace(status, processing=Processing.CANCELLED)
    if measurement and projection:
        inference = observations.records.get(inference_ref.path) if inference_ref else None
        measurement.reading(projection.header.options.get("route"), inference.data if inference else {})
    progress("publish")
    status = yield Integrity(status, tuple(fallbacks))
    outcome_ref = yield from record_to(EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "provider-outcome", PRODUCER,
        policy.scope(), status, tuple(dict.fromkeys((*references, *cloud_budget.references, *((projection_ref,) if projection_ref else ()),
                                        *((inference_ref,) if inference_ref else ())))),
        {"status": status.to_dict(), "problems": [p.to_dict() for p in problems],
         "source_custody": source_custody,
         "source_recovery_directory": str(download_work) if download_work is not None
             and download_work != work and status.processing is not Processing.SUCCEEDED else None,
         "plan_sha256": str(plan_digest(plans, layer_decision)) if background is None and (plans or layer_decision) else None,
         "estimated_cost_usd": float(cloud_budget.committed_usd),
         **cost_report(cloud_budget),
         "reserved_unconfirmed_cost_usd": float(cloud_budget.unconfirmed_usd),
         "retry_wait_seconds": cloud_budget.retry_wait_seconds,
         "pacing_wait_seconds": cloud_budget.pacing_wait_seconds,
         "pacing_chunks": cloud_budget.pacing_chunks,
         "pacing_allowance_seconds": cloud_budget.pacing_chunks * policy.cloud_retry["pacing_wait_seconds_per_chunk"],
         "actual_cost_usd": cloud_budget.actual_cost_usd if cloud_budget.reported_costs else 0.0}, tuple(fallbacks)))
    if request[RETENTION] == "evidence":
        yield from summarize(observations, acquired=acquired, acquisition_ref=acquisition_ref, prepared=prepared,
                  segmentation=segmentation, planned=planned, projection=projection, projection_ref=projection_ref,
                  inference_ref=inference_ref, outcome_ref=outcome_ref, status=status)
    result_status = yield Finish()
    if request[RETENTION] == "evidence":
        return AttemptOutcome(result_status, tuple(r for r in (Reference("manifest.json"), custody_ref) if r), tuple(problems))
    layers = next((r.data["layers"] for r in observations.records.values() if r.kind == "evidence-layers"), {})
    inference = observations.records.get(inference_ref.path) if inference_ref else None
    language = reading_language(inference.data if inference else {}, projection.header if projection else None,
                                observations.records)
    correction_languages = None
    if request.dictionary_rules and projection and projection.header.options.get("layer_selection"):
        from .correct import utterance_languages
        binding = projection.header.options["layer_selection"]["path"]
        correction_languages = utterance_languages(observations.records.__getitem__,
            lambda record: {item["window"]: item["language"] for item in record.data.get("language_observations", ())},
            observations.records[binding].data["units"])
    report = None
    if background is None:
        from .everyday import run_report
        report = run_report(tuple(observations.records.values()))
    return RunValues(AttemptOutcome(result_status, problems=tuple(problems)), projection, inference,
        tuple(name for name, layer in layers.items() if layer.get("state") == "available"),
        tuple(plans), bool(original_formats), acquired.facts.duration if acquired else None, language,
        layer_plan=layer_decision, layer_observations=layer_observation, correction_languages=correction_languages,
        projection_sha256=observations.artifacts[projection_ref.path].sha256 if projection_ref else None, execution=report)


def _defer_generation(measurement, budget, policy):
    if not budget.defer_generation or budget.generation_required:
        return False
    prepare_reconciliation(budget)
    measurement.lookup_seconds = policy.cloud_retry["generation_lookup_max_seconds"]
    return True


def _reconcile_safely(budget, transport, *, max_seconds, scaled=False):
    try:
        yield from reconcile_stage(budget, transport, max_seconds=max_seconds, scaled=scaled)
    except Exception as exc:
        yield from _generation_error(exc)


def _generation_error(exc):
    try:
        yield from record_to(EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "cloud-generation-error", PRODUCER,
            {}, Status(Processing.CANCELLED if isinstance(exc, KeyboardInterrupt) else Processing.UNAVAILABLE),
            (), {"failure_type": type(exc).__name__, "user_cancel": isinstance(exc, KeyboardInterrupt)}))
    except Exception:
        return


def _infer_stage(route, policy, worker, work, planned, prepared, route_ref, price_ref, fallback_reason, *,
           compute_type=None, available_local_profiles=(), recovery_preset="balanced", languages=(), transcripts=None,
           recovery_route=None, window_languages=None, mode=None, language_ref=None, progress=None):
    compute_type = compute_type or compute_types(route.engine, route.profile)[0]
    worker_output = work / f"worker-{OpaqueId.mint(IdKind.RECORD)}.jsonl"
    request_path = work / "request.json"
    worker_request = planned.worker_request(prepared, language=languages[0] if languages else "auto")
    adapter = local_adapter(route.engine)
    request_record = adapter.request(planned.plan, worker_request, WorkerOptions(transcripts, window_languages, mode))
    decoding = request_record["decoding"]
    request_path.write_bytes(json_bytes(request_record))
    request_ref = (yield from publish_file(request_path, extension="json", role="worker-request", field="worker-request"))
    worker_log = work / f"worker-log-{OpaqueId.mint(IdKind.RECORD)}.txt"
    refs = [route_ref, price_ref, planned.record, request_ref]
    if language_ref is not None:
        refs.append(language_ref)
    started_at = time.time()
    failure = None
    rows = ()
    worker_status = Processing.FAILED
    code = None
    load_error = None
    reading = None
    admission = None
    model_acquisition = None
    model_verification, runtime_verification, storage_kind = None, None, None

    def observe_admission(value):
        nonlocal admission
        admission = value

    def load_failure(error):
        recovery = recovery_route or route
        cpu = "cpu" in available_local_profiles
        problem = load_problem(error, recovery, compute_type, policy, cpu_available=cpu, preset=recovery_preset)
        if problem.code is not ErrorCode.LOCAL_RESOURCES_UNAVAILABLE or recovery.profile == "cpu" or cpu:
            return problem
        # Check the alternate profile only when it can help recover a resource refusal.
        try:
            candidates, _, _ = _observe(policy, prepared.duration,
                                        local_target=LocalTarget(recovery.engine, recovery.model, "cpu"))
        except ProviderFailure:
            return problem
        if any(candidate.eligible and candidate.engine == recovery.engine and candidate.profile == "cpu"
               and candidate.model_digest == recovery.model_digest for candidate in candidates):
            return load_problem(error, recovery, compute_type, policy, cpu_available=True, preset=recovery_preset)
        return problem

    try:
        with ExitStack() as stack:
            owned = worker is local_launch.launch_worker or isinstance(worker, WarmWorker)
            lease = (stack.enter_context(local_launch.worker_runtime_lease(route.profile, policy.paths or LocalPaths(),
                                                                           route.engine)) if owned else None)
            assets = preflight(route.profile, route.model_digest, paths=policy.paths, engine=route.engine)
            if route.runtime_digest is not None and assets.runtime["record"]["identity_digest"] != route.runtime_digest:
                raise LocalError("engine-not-installed", "runtime identity differs from the retained route observation",
                                 "Verify the runtime and submit a fresh job.")
            model_acquisition = assets.model["acquisition"]
            storage_kind = assets.model.get("storage_kind", "owned")
            model_verification = assets.model.get("verification")
            runtime_verification = assets.runtime.get("verification")
            for role, value in (("model-manifest", assets.model["manifest"]), ("runtime-identity", assets.runtime["record"])):
                refs.append((yield from publish_bytes(canonical_bytes(value), extension="json", role=role)))
            licensing = assets.model["manifest"].get("licensing", {})
            if licensing.get("text_artifact") is not None:
                refs.append((yield from publish_file(apache_text()[1], extension="txt", role="licence-text", field="licence-text")))
            if model_acquisition is not None:
                refs.append((yield from publish_bytes(canonical_bytes(model_acquisition), extension="json",
                                                       role="model-acquisition", field="model-acquisition")))
            if worker is launch_worker or isinstance(worker, WarmWorker):
                options = {"log_path": worker_log, "model_name": route.model,
                           "gpu_memory_margin_mb": policy.gpu_memory_margin_mb,
                           "admission_observer": observe_admission}
            else:
                model, duration = adapter.admission(route.model, planned.plan.chunks, planned.plan.sample_rate)
                admit_gpu(route.profile, model, compute_type, policy.gpu_memory_margin_mb,
                          observer=observe_admission, **duration)
                options = {}
            if lease is not None:
                options["verified"] = (assets, lease)
            options.update(adapter.worker_options())
            from contextlib import nullcontext
            from .engines import quiet
            from .local.launch import following
            positions = {chunk.id: index for index, chunk in enumerate(planned.plan.chunks, 1)}

            def started(row):
                if row["record"] == "chunk-start" and row["chunk"]["id"] in positions:
                    progress("chunk", route=route.id, chunk=positions[row["chunk"]["id"]], chunks=len(positions))
            with nullcontext() if progress in (None, quiet) else following(worker_output, started):
                code = worker(request_path, worker_output, profile=route.profile, model_digest=route.model_digest,
                              compute_type=compute_type, paths=policy.paths, **options)
    except LocalError as exc:
        if isinstance(worker, WarmWorker) and exc.code in ("model-not-verified", "engine-not-installed"):
            worker.close()
        reason = exc.code if cloud_fallback_allowed(exc.code) else "worker-start-failed"
        if exc.detail.startswith("worker cannot start"):
            reason = "worker-start-failed"
        if reason == "local-resources-unavailable":
            load_error = {"code": reason, "message": exc.detail, "gpu_admission": admission}
            failure = load_failure(load_error)
        else:
            failure = _unavailable(reason, exc.detail, route.id)
    except OSError:
        if not worker_output.exists():
            failure = _unavailable("worker-start-failed", "Local worker could not start", route.id)
    except KeyboardInterrupt:
        worker_status = Processing.CANCELLED
    if worker_output.exists():
        refs.append((yield from publish_file(worker_output, extension="jsonl", role="worker-output", field="worker-output")))
        reading = adapter.read(route.id, worker_output)
        rows = reading.stream
        worker_rows(rows)
    if worker_log.exists():
        refs.append((yield from publish_file(worker_log, extension="txt", role="worker-log", field="worker-log")))
    terminal = next((row for row in reversed(rows) if row["record"] == "terminal"), None)
    if code == 130 or terminal and terminal["status"] == "interrupted":
        worker_status = Processing.CANCELLED
    elif code == 0 and terminal and terminal["status"] == "complete":
        complete = {row["chunk"]["id"] for row in rows if row["record"] == "chunk-end" and row["status"] == "complete"}
        if complete == {chunk.id for chunk in planned.plan.chunks}:
            worker_status = Processing.SUCCEEDED
    elif code == 3 and terminal and terminal["status"] == "partial" and (terminal.get("error") or {}).get("code") in (
            "generation-truncated", "language-unsupported") and controlled_partial(rows) and {
            r["chunk"]["id"] for r in rows if r["record"] == "chunk-end"} == {c.id for c in planned.plan.chunks}:
        worker_status = Processing.SUCCEEDED
    elif terminal and terminal["stage"] in ("preflight", "load"):
        load_failed = next((row for row in reversed(rows) if row["record"] == "load-failed"), {})
        terminal_error = terminal.get("error") or {}
        load_error = terminal_error if terminal_error.get("code") in ("model-not-verified", "engine-not-installed") else (
            load_failed.get("error") or terminal_error)
        failure = load_failure(load_error)
    elif not rows and worker_status is not Processing.CANCELLED and failure is None:
        failure = _unavailable("worker-start-failed", "Local worker produced no start evidence", route.id)
    if any(row["record"] == "chunk-start" for row in rows):
        failure = None
    loaded = reading.evidence["loaded"] if reading else {}
    language = reading.language if reading else None
    observed_languages = None
    if (("language" in dict(policy.request["layers"]) or policy.request.dictionary_rules)
            and adapter.native_language and not languages
            and mode is None):
        native = {row["chunk"]["id"]: row["native"].get("language") for row in rows
                  if row["record"] == "chunk-info"}
        observed_languages = [{"window": chunk.id, "language": native[chunk.id],
                               "sample_start": round(chunk.core_start * planned.plan.sample_rate),
                               "sample_end": round(chunk.core_end * planned.plan.sample_rate)}
                              for chunk in planned.plan.chunks if isinstance(native.get(chunk.id), str)
                              and native[chunk.id].strip()]
        refs.append(prepared.record)
    verified_row = next((row for row in rows if row["record"] == "model-verified"), {})
    model_verification = verified_row.get("verification", model_verification)
    evidence = yield from record_to(EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "inference", PRODUCER,
        {"requested_device": route.profile, "requested_compute_type": compute_type},
        Status(Processing.UNAVAILABLE if failure else worker_status,
               ResultKind.PARTIAL if partial_windows(rows) else ResultKind.NONE), tuple(refs),
        {"engine": route.engine, "engine_version": loaded.get("versions", {}).get(route.engine),
         "model": route.model, "model_repo": route.model_repo, "model_revision": route.model_revision,
         "model_acquisition": model_acquisition,
         "model_storage_kind": storage_kind, "model_verification": model_verification,
         "runtime_verification": runtime_verification,
         "model_manifest_digest": route.model_digest, "loaded_model_manifest_digest": loaded.get("model_manifest_digest"),
         "device": loaded.get("device"),
         "compute_type": loaded.get("compute_type"), "decoding": decoding,
         "gpu_admission": admission, "load_error": load_error, "problem": failure.to_dict() if failure else None,
         "language": language, "route_kind": "local", "fallback_reason": fallback_reason.code.value if fallback_reason else None,
         **({"language_observations": observed_languages} if observed_languages is not None else {}),
         "estimated_cost_usd": route.cost.estimated_usd, "actual_cost_usd": 0.0,
         "started_at": started_at, "finished_at": time.time()},
        ()))
    return failure, evidence, rows, worker_status


def _publish_projection(projection):
    from .attribution import publish_attribution

    header, rows = yield from publish_attribution(projection.header, projection.records,
                                                  catalogue=projection.label_catalogue)
    return (yield Projection(header, rows))
