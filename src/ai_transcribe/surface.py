"""Durable provider operations over the transcription evidence pipeline."""
from __future__ import annotations

import tempfile
import time
from dataclasses import replace
from pathlib import Path
from urllib.parse import urlparse

from ._archive import read_bytes
from . import catalog
from .catalog.openrouter import exact_id
from .acquire import SuppliedProvenance, acquire_local, acquire_url
from .domain import (ContextCurrency, ErrorCode, EvidenceRecord, Fallback,
    IdKind, OpaqueId, Problem, Processing, Producer, ProviderEnvelope, ProviderFailure, Reference,
    ReferenceIntegrity, ResultKind, Selection, Sha256, Status, json_bytes, EngineLimits)
from .evidence import EvidenceWriter, _verified_bundle
from . import keys
from .cloud import HTTPTransport, OpenAIEngine, OpenRouterEngine, continue_rate_limited, inference_transport
from .cloud_generation import reconcile, enrich_result, cost_report
from .engines import CloudBudget, EngineContext, LocalEngine, reporting
from .jobs import AttemptOutcome, JobStore
from .local.admission import admit_gpu
from .local.assets import LocalError, LocalPaths, canonical_bytes
from .local.launch import launch_worker
from .local.failures import COMPUTE_TYPES, load_problem
from .local.families import compute_types
from .local.transformer_worker import COHERE_DECODING, ALIGN_DECODING
from .local.licensing import apache_text
from .local.models import resolve_model
from .local.preflight import preflight
from .prepare import prepare_audio
from .project import project, read_worker_output
from .provider import ProviderPolicy, _observe, native_timing, unverifiable_price
from .feature_requests import required as required_features, supports as feature_supported
from .request import SCHEMA, TABLE, Request, refusal
from .resolution import RoutePlan, cloud_fallback_allowed, resolve_pass, first_refusal, with_routing_recovery
from .segment import FixedSegmenter, plan_chunks, segment_audio
from .stage_tools import invalid, json_object, published, record, subprocess_runner
from .region_policy import policy_values
from .regions import RegionSegmenter
from .region_pass import classify_regions
from .summary import PRODUCER, write_summary
from .passes import (align, identify_language, pass_record, select_layers, layer_outcomes, partial_windows,
                     controlled_partial, job_outcome, speaker_layer, word_confidence_layer, layer_incomplete)
from .word_observations import publish as publish_word_observations


def route_selector(spec):
    """Resolve a catalog model or explicit route without inspecting credentials."""
    if spec == "local:cohere-transcribe":
        engine = spec.split(":", 1)[1]
        return engine, engine, None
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
            "openrouter" if "/" in model else "openai")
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
        if request["source.location"] is None:
            raise ValueError("source.location: a URL or local media is required")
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
            if request["routing.compute_type"] is not None and request["routing.compute_type"] not in compute_types(engine, profile):
                raise ValueError("routing.compute_type is unsupported for the selected profile")
        policy = ProviderPolicy(request)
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
        for spec in request["routing.also"]:
            _validate_hints(policy, *route_selector(spec)[:2])
    except ProviderFailure:
        raise
    except (ValueError, TypeError) as exc:
        raise invalid("request", str(exc)) from exc
    paths = {"routing.for": use_case}
    for key in ("source.location", "source.info_json", "output.dir", "output.bundle_dir"):
        value = request[key]
        if value is not None and not (key == "source.location" and urlparse(value).scheme in ("http", "https")):
            paths[key] = str(Path(value).expanduser().absolute())
    return request.with_values(paths)


def _validate_hints(policy, engine, model):
    request = policy.request
    candidate = next((row for row in catalog.cloud_candidates() if row.backend == engine and row.model == model), None)
    if candidate is None and engine == "openrouter":
        return  # Exact-ID routes are admitted for plain text by the pass resolver.
    capabilities = candidate.capabilities if candidate else None
    local = next((row for row in catalog.LOCAL_CANDIDATES if row.engine == engine and row.model == model), None)
    languages = request["hints.languages"]
    unsupported = [key for key, enabled, supported in (
        ("hints.prompt", request["hints.prompt"] is not None, capabilities is not None and capabilities.prompt),
        ("hints.keywords", bool(request["hints.keywords"]), capabilities is not None and capabilities.keywords),
        ("hints.languages", bool(languages), (capabilities.language_hints is None or len(languages) <= capabilities.language_hints)
         if capabilities is not None else len(languages) <= 1),
        ("features.speakers", policy.diarization, capabilities is not None and capabilities.diarization),
        ("features.timestamps", policy.timing != "any", policy.timing != "segment" or engine == "faster-whisper" or candidate is not None
         and native_timing(candidate, policy.timing, policy)
         and (engine == "openrouter" or capabilities.timestamps or policy.diarization)),
    ) if enabled and not supported]
    unsupported += ["features.max_speakers" if name == "speakers" else f"features.{name}"
                    for name, spec in required_features(policy.features).items()
                    if not feature_supported(candidate or local, name, spec, timing=policy.timing)]
    if unsupported:
        raise ValueError(f"{engine}:{model} cannot honor {', '.join(TABLE[key].flag for key in unsupported)}")


def job_entry(request: Request, bundle_dir) -> dict:
    """What the job store keeps of a job: the whole request, and where its bundle is written."""
    return {**request.stored(), "bundle_dir": str(bundle_dir)}


def submit(request: Request, *, bundle_dir=None, operation_key=None, store: JobStore | None = None):
    """Record a job for the request. Its bundle goes to `bundle_dir`, or to the request's `output.bundle_dir`."""
    if not isinstance(request, Request):
        raise invalid("request", "A job takes a resolved request")
    request = admit(request)
    bundle_dir = bundle_dir or request["output.bundle_dir"]
    if bundle_dir is None:
        raise refusal("output.bundle_dir", "output.bundle_dir: a job needs a directory for its bundle")
    if store is None:
        with JobStore() as owned:
            return submit(request, bundle_dir=bundle_dir, operation_key=operation_key, store=owned)
    receipt = store.submit(job_entry(request, Path(bundle_dir).expanduser().absolute()),
                           operation_key=operation_key or request["output.operation_key"])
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


def job_status(job_id, *, store: JobStore | None = None):
    if store is None:
        with JobStore() as owned:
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


def job_result(job_id, *, store: JobStore | None = None):
    if store is None:
        with JobStore() as owned:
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


def run(job_id, *, store: JobStore | None = None, authority=None, policy: ProviderPolicy | None = None,
        runner=subprocess_runner, worker=launch_worker, http_transport=None, region_adapter=None, custodian_runner=None,
        progress=None):
    keys.adopt_environment()
    if store is None:
        with JobStore() as owned:
            return run(job_id, store=owned, authority=authority, policy=policy, runner=runner, worker=worker,
                       http_transport=http_transport, region_adapter=region_adapter, custodian_runner=custodian_runner,
                       progress=progress)
    identifier = _identifier(job_id)
    snapshot = store.job_status(identifier)
    if snapshot.attempts:
        return replace(job_result(identifier, store=store), operation="run")
    if snapshot.submission.request.get("operation") == "enrich":
        from .enrich import run_enrichment
        return run_enrichment(identifier, snapshot, store=store, policy=policy, runner=runner,
                              worker=worker, authority=authority)
    if snapshot.submission.request.get("operation") == "correct":
        from .correct import run_correction
        return run_correction(identifier, snapshot, store=store, authority=authority)
    request = job_request(snapshot.submission.request)
    bundle_dir = snapshot.submission.request["bundle_dir"]
    policy = replace(policy, request=request) if policy else ProviderPolicy(request)
    policy = replace(policy, as_of=policy.scope()["as_of"])
    try:
        store.dispatch(identifier, route="provider-pipeline", request=snapshot.submission.request, authority=authority,
                       require_unattempted=True,
                       executor=lambda attempt: _execute(request, bundle_dir, policy, store, attempt, runner, worker,
                                                         authority, http_transport, region_adapter, custodian_runner,
                                                         reporting(progress)))
    except ProviderFailure as exc:
        if exc.problem.code not in (ErrorCode.INVALID_REQUEST, ErrorCode.DISPATCH_INDETERMINATE) or not store.job_status(identifier).attempts:
            raise
    return replace(job_result(identifier, store=store), operation="run")


def provide(request: Request, *, wait=True, bundle_dir=None, operation_key=None, store: JobStore | None = None, **options):
    if store is None:
        with JobStore() as owned:
            return provide(request, wait=wait, bundle_dir=bundle_dir, operation_key=operation_key, store=owned, **options)
    submitted = submit(request, bundle_dir=bundle_dir, operation_key=operation_key, store=store)
    result = run(submitted.job_id, store=store, **options) if wait else submitted
    return replace(result, operation="provide", receipt=submitted.receipt)


def pass_selections(policy, duration_seconds):
    """The route and policy for each pass, starting with the primary.

    None stands for a pass whose route planning chooses.
    """
    request = policy.request
    primary = _route(policy, duration_seconds, request["routing.for"], *named_route(request))
    yield primary, policy
    if not request["routing.also"]:
        return
    seen = {primary}
    extra = policy.with_values({"routing.for": None, "routing.backend": "auto", "routing.model": None,
                                "routing.profile": None, "routing.compute_type": None})
    for spec in dict.fromkeys(request["routing.also"]):
        route = _route(extra, duration_seconds, None, *route_selector(spec))
        if route not in seen:
            seen.add(route)
            yield route, extra


def _route(policy, duration_seconds, use_case, engine, model, profile):
    if use_case:
        return catalog.use_case_route(use_case)
    if not engine:
        return None
    if engine not in {row.engine for row in catalog.LOCAL_CANDIDATES}:
        return f"{engine}:{model}"
    routes, _, _ = _observe(policy, duration_seconds)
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


def plan_digest(plans) -> Sha256:
    """One digest for the passes a request plans: each pass's routes, the routes it skips, and why.

    It covers what planning read and decided, so two requests that differ only in fields planning
    does not read share it.
    """
    passes = [plan if isinstance(plan, dict) else plan.to_dict() for plan in plans]
    return Sha256.of(json_bytes({"passes": [{key: value for key, value in entry.items() if key != "scope_sha256"}
                                            for entry in passes]}))


def _speaker_mode(policy, selected):
    """Speaker mode a planned route applies: required diarization, or a mode its decision applies."""
    if policy.diarization:
        return "require"
    decision = (selected.features or {}).get("speakers", {})
    return decision.get("mode") if decision.get("decision") == "apply" else None


def _unavailable(code, detail, route=None):
    return Problem.make(ErrorCode(code), detail, arguments={"route": route, "operation": "local status"})


def _recovery_directory(bundle_dir, attempt):
    return Path(bundle_dir).absolute().parent / "source-recovery" / str(attempt.job_id)


def _execute(request, bundle_dir, policy, store, attempt, runner, worker, authority, http_transport, region_adapter,
             custodian_runner, progress):
    try:
        with EvidenceWriter(Path(bundle_dir), job_id=attempt.job_id, producer=PRODUCER) as writer:
            with (tempfile.TemporaryDirectory(prefix=".provider-", dir=writer.directory.parent) as work,
                  inference_transport(http_transport, HTTPTransport) as transport):
                outcome = _pipeline(request, bundle_dir, policy, store, attempt, runner, worker, writer, Path(work), authority,
                                    transport, region_adapter, custodian_runner, progress)
                if outcome.status.processing is Processing.SUCCEEDED:
                    import shutil
                    shutil.rmtree(_recovery_directory(bundle_dir, attempt), ignore_errors=True)
                return outcome
    except ProviderFailure as exc:
        return AttemptOutcome(Status(Processing.FAILED), problems=(exc.problem,))
    except OSError:
        return AttemptOutcome(Status(Processing.FAILED), problems=(Problem.make(ErrorCode.STORAGE_FAILURE,
            "Pipeline requires writable bundle storage", arguments={"operation": "store open"}),))


def _pipeline(request, bundle_dir, policy, store, attempt, runner, worker, writer, work, authority, http_transport,
              region_adapter, custodian_runner, progress):
    acquired = prepared = segmentation = planned = projection = projection_ref = acquisition_ref = inference_ref = None
    fallbacks, problems = [], []
    status = Status(Processing.UNAVAILABLE, context_currency=ContextCurrency.CURRENT)
    languages, retain_source, hold_only = request["hints.languages"], request["custody.retain_source"], request["custody.hold_only"]
    plans = []
    references = []
    references.append(record(writer, EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "request", PRODUCER,
        {"schema": SCHEMA}, Status(Processing.SUCCEEDED), (), request.document())))
    references.append(record(writer, EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "request-retention",
        PRODUCER, {}, Status(Processing.SUCCEEDED), (),
        {"mode": request["evidence.requests"], "payload_storage": "bundle",
         "representation": "body" if request["evidence.requests"] == "full" else "audio-free-recipe",
         "job_store_payload_storage": "artifact-reference"})))
    cloud_budget = CloudBudget()
    lookup_transport = http_transport
    cloud_outputs = []
    source_custody = custody_ref = None
    download_work = None
    reconciliation_started = False
    pending_rows = ()
    try:
        from .custody import keeping_client, keep_acquired
        client, retention_reason = keeping_client(retain_source, hold_only, request.custody(), invoke=custodian_runner)
        retain_local = retain_source and client is None and not hold_only
        progress("acquire")
        if urlparse(request["source.location"]).scheme in ("http", "https"):
            preserve_download = retain_source or hold_only
            download_work = _recovery_directory(bundle_dir, attempt) if preserve_download else work
            download_work.mkdir(parents=True, exist_ok=True)
            acquired = acquire_url(request["source.location"], writer, work_directory=download_work, runner=runner,
                                   cookies_from_browser=request["source.cookies_from_browser"], retain_source=retain_local,
                                   preserve_on_failure=preserve_download)
        else:
            provenance = None
            if request["source.info_json"]:
                info_bytes = read_bytes(Path(request["source.info_json"]))
                info = json_object(info_bytes, "info_json")
                format_id = info.get("format_id")
                provenance = SuppliedProvenance(info_bytes, format_id=format_id if isinstance(format_id, str) else None)
            acquired = acquire_local(Path(request["source.location"]), writer, provenance=provenance, retain_source=retain_local, runner=runner)
        acquisition_record = EvidenceRecord.from_bytes(read_bytes(writer.directory / acquired.record.path))
        tool = acquisition_record.data.get("yt_dlp") or acquisition_record.producer.to_dict()
        acquisition_ref = record(writer, EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "provider-acquisition", PRODUCER,
            {}, Status(Processing.SUCCEEDED), (acquired.record,),
            {"acquired_at": time.time(), "tool": tool["package"], "tool_version": tool["version"],
             "format_id": acquired.format_id, "url": acquisition_record.options.get("url"),
             "supplier_asserted": bool(acquisition_record.data.get("provenance"))}))
        references.append(acquisition_ref)
        acquired, source_custody, custody_ref = keep_acquired(acquired, writer, client=client,
            keep=retain_source, only_hold=hold_only, reason=retention_reason)
        references.append(custody_ref)
        if source_custody["disposition"] == "not-kept":
            raise invalid("custody", "Source hold failed: " + source_custody["reason"]
                          + "; source remains at " + source_custody["recovery_source"])
        derived_audio = acquired.facts.codec != "opus" or any(s.get("codec_type") != "audio" for s in acquired.facts.streams)
        retain_audio = not hold_only and retain_source and (source_custody["disposition"] != "held" or derived_audio)
        progress("prepare")
        prepared = prepare_audio(acquired, writer, work_directory=work, runner=runner,
                                 retain_pcm=request["evidence.reference_pcm"], retain_audio=retain_audio)
        segmentation = segment_audio(prepared, writer, segmenter=FixedSegmenter(request["audio.chunk_seconds"]))
        planned = plan_chunks(prepared, segmentation, writer,
                              limits=EngineLimits(Producer("ai-transcribe.faster-whisper-worker", "1")))
        shared_planned = planned
        shared_segmentation = segmentation
        duration = acquired.facts.duration
        policy = replace(policy, catalog_view=policy.catalog_view or catalog.read_view())
        selections = list(pass_selections(policy, duration))
        passes = []
        region_results, region_maps, region_plans = {}, {}, {}
        primary = None
        confidence_mode = (policy.features or {}).get("word_confidence", {}).get("mode")
        confidence_chunks = {}
        completed_routes = set()
        for selection, pass_policy in selections:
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
            resolved, pass_policy = resolve_pass(pass_policy, duration, route=selection)
            if resolved.data is None:
                raise ProviderFailure(resolved.problems[0])
            plans.append(resolved.data)
            route_plan = RoutePlan.from_dict(resolved.data)
            execution_policy = pass_policy.with_values({"routing.prefer": route_plan.policy["prefer"],
                                                        "routing.fallback": route_plan.policy["fallback"]})
            snapshot = published(writer.add_bytes(json_bytes(pass_policy.catalog_view.snapshot), extension="json",
                                                  role="catalog-snapshot"), "catalog")
            route_ref = record(writer, EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "route-plan", PRODUCER,
                policy.scope(), resolved.status, (snapshot,), route_plan.to_dict()))
            references.append(route_ref)
            price_refs = {}
            for selected in route_plan.routes:
                route = selected.route
                price_refs[route.id] = record(writer, EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "price-evidence", PRODUCER,
                    policy.scope(), Status(Processing.SUCCEEDED), (snapshot, route_ref), route.price_evidence))
            failure = None
            previous = None
            if not any((entry.route.backend == "local") == (execution_policy.prefer == "local")
                       for entry in route_plan.routes):
                refusal = first_refusal(route_plan)
                if refusal:
                    previous, failure = refusal
            local_failure = failure if previous and previous.startswith("local:") else None
            for selected_index, selected in enumerate(route_plan.routes):
                route = selected.route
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
                    store.record_fallbacks(attempt.id, tuple(fallbacks))
                region_policy = policy_values(selected.region_policy)
                detected = None
                if region_policy.mode != "off":
                    if region_policy.provider not in region_results:
                        progress("regions", provider=region_policy.provider)
                        region_result = classify_regions(writer, prepared, shared_planned, shared_segmentation,
                            provider=region_policy.provider, paths=policy.paths, adapter=region_adapter, work_directory=work)
                        region_results[region_policy.provider] = region_result
                        passes.append(region_result.entry)
                        references.append(region_result.record)
                        if region_result.problem:
                            problems.append(region_result.problem)
                    region_result = region_results[region_policy.provider]
                    if region_result.integrity_failure:
                        raise ProviderFailure(region_result.problem)
                    if region_policy.requires_regions and region_result.problem is not None:
                        failure, previous = region_result.problem, route.id
                        continue
                    detected = region_result.detected
                if detected is None:
                    segmentation, execution_plan = shared_segmentation, shared_planned
                elif region_result.problem is not None:
                    segmentation = detected
                    execution_plan = plan_chunks(prepared, segmentation, writer,
                                                 limits=shared_planned.plan.engine_limits)
                else:
                    map_key = canonical_bytes({"policy": selected.region_policy, "detected": detected.record.to_dict()})
                    if map_key not in region_maps:
                        region_maps[map_key] = segment_audio(prepared, writer,
                            segmenter=RegionSegmenter(detected, region_policy, request["audio.chunk_seconds"]))
                    segmentation = region_maps[map_key]
                    skips_audio = any(r.selection is Selection.NOT_SELECTED for r in segmentation.speech_map.regions)
                    plan_key = (map_key, route.engine == "cohere-transcribe")
                    if plan_key not in region_plans:
                        region_plans[plan_key] = plan_chunks(prepared, segmentation, writer,
                            limits=EngineLimits(Producer("ai-transcribe.cohere-transcribe-worker" if plan_key[1] else
                                                         "ai-transcribe.faster-whisper-worker", "1"),
                                                max_input_seconds=35 if plan_key[1] else
                                                    60 if skips_audio else None),
                            padding_seconds=region_policy.padding_seconds if skips_audio else
                                            shared_planned.plan.options["padding_seconds"])
                    execution_plan = region_plans[plan_key]
                language_pass, window_languages = None, None
                transport = lookup_transport
                from .local.composition import TransformerEngine
                local_engine = LocalEngine(_infer, worker) if route.engine == "faster-whisper" else TransformerEngine(_infer, worker)
                engine = {"local": local_engine, "openai": OpenAIEngine(transport),
                          "openrouter": OpenRouterEngine(transport)}[route.backend]
                if execution_plan.plan.chunks and route.engine == "cohere-transcribe" and not languages:
                    from .segment import bound_plan
                    execution_plan = bound_plan(prepared, execution_plan, writer, max_input_seconds=35)
                    progress("identify-language")
                    window_languages, lid_entry, language_pass, lid_problems = identify_language(
                        writer, execution_plan, segmentation, prepared, policy=execution_policy, work=work,
                        worker=worker, infer_worker=_infer, profile=route.profile)
                    lid_entry["source_plan_id"] = str(shared_planned.plan.id)
                    passes.append(lid_entry)
                    problems.extend(lid_problems)
                context = EngineContext(execution_policy, store, attempt, authority, writer, work, execution_plan, prepared,
                                        route_ref, price_refs[route.id], runner, cloud_budget,
                                        local_compute_type=request["routing.compute_type"] if primary is None else None,
                                        available_local_profiles=tuple(dict.fromkeys(r.profile for r in
                                            (*[s.route for s in route_plan.routes], *[s.route for s in route_plan.skipped])
                                            if r.backend == "local" and r.eligible and r.model_digest == route.model_digest)),
                                        recovery_preset=request["routing.preset"], languages=languages, prompt=request["hints.prompt"],
                                        keywords=request["hints.keywords"], timing=policy.timing,
                                        speakers=_speaker_mode(policy, selected),
                                        request_retention=request["evidence.requests"],
                                        window_languages=window_languages, language_ref=language_pass,
                                        progress=progress)
                if not execution_plan.plan.chunks:
                    from .engines import EngineResult
                    abstention = record(writer, EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "transcription-abstention",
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
                    result = engine.infer(route, context, local_failure or failure)
                    if route.backend != "local":
                        following = route_plan.routes[selected_index + 1:]
                        candidates = [(s.route, price_refs[s.route.id]) for s in following
                                      if s.route.backend != "local" and s.region_policy == selected.region_policy]
                        def continued(previous_route, next_route, reason, price_ref):
                            fallbacks.append(Fallback(previous_route.id, next_route.id, reason,
                                replace(next_route.cost, price_evidence=price_ref)))
                            store.record_fallbacks(attempt.id, tuple(fallbacks))
                        result = continue_rate_limited(route, result, context, candidates, transport, continued)
                failure, inference_ref, rows, worker_status = result.unavailable, result.evidence, result.rows, result.status
                planned = result.planned
                pending_rows = rows
                if failure is not None:
                    if route.backend == "local":
                        local_failure = failure
                    previous = route.id
                    references.append(inference_ref)
                    continue
                problems.extend(result.problems)
                text_entry, text_pass = pass_record(writer, "transcribe", route.id, planned, segmentation,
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
                        window_languages, lid_entry, language_pass, lid_problems = identify_language(
                            writer, planned, segmentation, prepared, policy=execution_policy, work=work,
                            worker=worker, infer_worker=_infer)
                        lid_entry["source_plan_id"] = str(shared_planned.plan.id)
                        passes.append(lid_entry)
                        problems.extend(lid_problems)
                    progress("align")
                    rows, align_entry, timing_pass, align_problems = align(writer, planned, segmentation, prepared, rows,
                        policy=execution_policy, work=work, worker=worker, infer_worker=_infer, text_ref=text_pass,
                        language=languages, profile=route.profile if route.backend == "local" else None,
                        window_languages=window_languages)
                    align_entry["source_plan_id"] = str(shared_planned.plan.id)
                    passes.append(align_entry)
                    route_passes.append(align_entry)
                    problems.extend(align_problems)
                projection = project(rows, planned.plan, segmentation.speech_map, job_id=attempt.job_id,
                                     references=(inference_ref, planned.record, segmentation.record),
                                     language=languages[0] if languages else None)
                projection = select_layers(writer, projection, text_ref=text_pass, timing_ref=timing_pass, language_ref=language_pass or (text_pass if languages or route.engine == "faster-whisper" else None),
                    language_basis="identified" if language_pass else "supplier-hint" if languages
                                   else "native" if route.engine == "faster-whisper" else None)
                projection = replace(projection, header=replace(projection.header, options={**projection.header.options,
                    "route": route.id, "source_plan_id": str(shared_planned.plan.id),
                    **({"chunk_routes": result.chunk_routes} if result.chunk_routes else {})}))
                if confidence_mode:
                    projection, confidence_chunks[projection.header.id] = publish_word_observations(
                        writer, projection, inference=inference_ref, local_route=route if route.backend == "local" else None)
                projection_ref = published(writer.add_projection(projection.header, projection.records), "projection")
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
                projection = project(pending_rows, planned.plan, segmentation.speech_map, job_id=attempt.job_id,
                                     references=tuple(dict.fromkeys((*references, planned.record, segmentation.record))),
                                     language=languages[0] if languages else None)
                projection = replace(projection, header=replace(projection.header, options={**projection.header.options,
                    "source_plan_id": str(shared_planned.plan.id), "route": selection}))
                projection_ref = published(writer.add_projection(projection.header, projection.records), "projection")
            if projection.header.options.get("route"):
                completed_routes.add(projection.header.options["route"])
            pass_refs = tuple(r for r in (projection_ref, inference_ref, planned.record, segmentation.record) if r)
            references.extend(pass_refs)
            if text_entry is not None:
                entry = text_entry
                entry.update(projection_id=str(projection.header.id), projection=projection_ref.to_dict())
                entry["references"].extend(r.to_dict() for r in pass_refs if r.to_dict() not in entry["references"])
            else:
                entry, pass_ref = pass_record(writer, "transcribe", projection.header.options.get("route"), planned, segmentation,
                    status=status, inference=inference_ref, consumed=(prepared.record,), outputs=(projection_ref,))
                entry.update(projection_id=str(projection.header.id), projection=projection_ref.to_dict())
                passes.append(entry)
            if primary is None:
                primary = (planned, segmentation, projection, projection_ref, inference_ref, status)
            if inference_ref and route.backend != "local" and inference_ref == result.evidence:
                cloud_outputs.append((entry, result, context, segmentation, projection, text_pass if text_entry else None,
                                      language_pass, window_languages))
        if any(result.status is Processing.CANCELLED for _, result, *_ in cloud_outputs):
            raise KeyboardInterrupt
        reconciliation_started = True
        if cloud_budget.requests:
            progress("reconcile")
        _reconcile_safely(writer, cloud_budget, lookup_transport,
                          max_seconds=policy.cloud_retry["generation_lookup_max_seconds"], scaled=policy.timing != "any")
        for entry, result, context, segments, prior_projection, text_ref, language_ref, window_languages in cloud_outputs:
            try:
                enriched = enrich_result(result, context, lookup_transport)
            except Exception as exc:
                _generation_error(writer, exc)
                enriched = result
            inference, rows = enriched.evidence, enriched.rows
            needs_alignment = (policy.timing == "word" and enriched.status is Processing.SUCCEEDED
                and not any(r["record"] == "truncation" for r in rows)
                and any(r["record"] == "segment" and r["native"]["text"] and not r["native"].get("words")
                        for r in rows))
            if enriched.rows == result.rows and not needs_alignment:
                entry["inference"] = inference.to_dict()
                entry["references"].append(inference.to_dict())
                if primary and primary[2].header.id == prior_projection.header.id:
                    primary = (*primary[:4], inference, primary[5])
                continue
            if text_ref:
                text_entry, text_ref = pass_record(writer, "transcribe", entry["route"], enriched.planned, segments,
                    status=Status.from_dict(entry["status"]), inference=inference,
                    consumed=(context.prepared.record,), chunk_routes=enriched.chunk_routes)
                timing_ref = None
                if needs_alignment:
                    if not languages and window_languages is None:
                        progress("identify-language")
                        window_languages, lid_entry, language_ref, lid_problems = identify_language(
                            writer, enriched.planned, segments, context.prepared, policy=context.policy,
                            work=work, worker=worker, infer_worker=_infer)
                        lid_entry["source_plan_id"] = str(shared_planned.plan.id)
                        passes.append(lid_entry)
                        problems.extend(lid_problems)
                    progress("align")
                    rows, align_entry, timing_ref, align_problems = align(writer, enriched.planned, segments,
                        context.prepared, rows, policy=context.policy, work=work, worker=worker, infer_worker=_infer,
                        text_ref=text_ref, language=languages, window_languages=window_languages)
                    align_entry["source_plan_id"] = str(shared_planned.plan.id)
                    passes.append(align_entry)
                    problems.extend(align_problems)
                updated = project(rows, enriched.planned.plan, segments.speech_map, job_id=attempt.job_id,
                    references=(inference, enriched.planned.record, segments.record),
                    language=languages[0] if languages else None)
                updated = select_layers(writer, updated, text_ref=text_ref, timing_ref=timing_ref,
                    language_ref=language_ref or (text_ref if languages else None),
                    language_basis="identified" if language_ref else "supplier-hint" if languages else None)
                updated = replace(updated, header=replace(updated.header, options={**updated.header.options,
                    **{key: prior_projection.header.options[key] for key in
                       ("route", "source_plan_id", "chunk_routes") if key in prior_projection.header.options}}))
                if confidence_mode:
                    updated, confidence_chunks[updated.header.id] = publish_word_observations(
                        writer, updated, inference=inference)
                updated_ref = published(writer.add_projection(updated.header, updated.records), "projection")
                entry.update(text_entry)
                entry.update(projection=updated_ref.to_dict(), projection_id=str(updated.header.id))
                entry["references"].append(updated_ref.to_dict())
            else:
                updated, updated_ref = prior_projection, Reference.from_dict(entry["projection"])
            entry["inference"] = inference.to_dict()
            entry["references"].append(inference.to_dict())
            if primary and primary[2].header.id == prior_projection.header.id:
                primary = (enriched.planned, segments, updated, updated_ref, inference, primary[5])
        if primary:
            planned, segmentation, projection, projection_ref, inference_ref, status = primary
            speaker_requests = EvidenceRecord.from_bytes(read_bytes(writer.directory / inference_ref.path)).data.get(
                "requests", ()) if inference_ref else ()
            speakers = speaker_layer("require" if policy.diarization else (policy.features or {}).get(
                "speakers", {}).get("mode"), speaker_requests, text_available=any(
                p["kind"] == "transcribe" and p["status"]["processing"] == "succeeded" for p in passes))
            confidence = word_confidence_layer(confidence_mode, confidence_chunks.get(projection.header.id),
                                               binding=projection.header.options.get("word_observations"))
            processing, result_kind = job_outcome(passes, nonempty=any(p["status"]["result_kind"] == "nonempty"
                                                for p in passes if p["kind"] == "transcribe") or bool(projection.utterances),
                                                partial=layer_incomplete(speakers) or layer_incomplete(confidence))
            status = replace(status, processing=processing, result_kind=result_kind)
            passes_ref = record(writer, EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "transcription-passes", PRODUCER,
                {"primary_projection_id": str(projection.header.id) if projection else None}, status,
                tuple(dict.fromkeys(r for p in passes for r in (Reference.from_dict(ref) for ref in p["references"]))),
                {"passes": passes, "source_plan_id": str(shared_planned.plan.id)}))
            references.append(passes_ref)
            references.append(layer_outcomes(writer, projection, timing=policy.timing, languages=languages, passes=passes,
                                              speakers=speakers, word_confidence=confidence))
    except KeyboardInterrupt as exc:
        if not reconciliation_started:
            _reconcile_safely(writer, cloud_budget, lookup_transport, max_seconds=0)
        reconciliation_started = True
        if cloud_budget.requests:
            _generation_error(writer, exc)
        status = Status(Processing.CANCELLED, ResultKind.PARTIAL, context_currency=ContextCurrency.CURRENT)
        if cloud_outputs and primary:
            planned, segmentation, projection, projection_ref, inference_ref, _ = primary
            references.append(record(writer, EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "transcription-passes",
                PRODUCER, {"primary_projection_id": str(projection.header.id)}, status,
                tuple(dict.fromkeys(Reference.from_dict(ref) for p in passes for ref in p["references"])),
                {"passes": passes, "source_plan_id": str(shared_planned.plan.id)})))
    except (ProviderFailure, OSError, ValueError, KeyError, TypeError) as exc:
        problem = exc.problem if isinstance(exc, ProviderFailure) else Problem.make(ErrorCode.INVALID_REQUEST,
            "Pipeline input or stage output is invalid", arguments={"operation": "submit"})
        problems.append(problem)
        # A refusal of the media before it is planned leaves no transcription to be partial.
        refused = problem.code is ErrorCode.INVALID_REQUEST and planned is None
        status = Status(Processing.FAILED, ResultKind.PARTIAL if acquired and not refused else ResultKind.NONE,
                        context_currency=ContextCurrency.CURRENT)
    finally:
        if prepared:
            prepared.close()
    if not reconciliation_started:
        if cloud_budget.requests:
            progress("reconcile")
        try:
            _reconcile_safely(writer, cloud_budget, lookup_transport,
                              max_seconds=policy.cloud_retry["generation_lookup_max_seconds"])
        except KeyboardInterrupt as exc:
            if cloud_budget.requests:
                _generation_error(writer, exc)
            status = replace(status, processing=Processing.CANCELLED)
    progress("publish")
    status = replace(status, reference_integrity=ReferenceIntegrity.MISSING if writer.manifest.gaps else ReferenceIntegrity.INTACT)
    writer.manifest = replace(writer.manifest, status=status, fallbacks=tuple(fallbacks))
    outcome_ref = record(writer, EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "provider-outcome", PRODUCER,
        policy.scope(), status, tuple(dict.fromkeys((*references, *cloud_budget.references, *((projection_ref,) if projection_ref else ()),
                                        *((inference_ref,) if inference_ref else ())))),
        {"status": status.to_dict(), "problems": [p.to_dict() for p in problems],
         "source_custody": source_custody,
         "source_recovery_directory": str(download_work) if download_work is not None
             and download_work != work and status.processing is not Processing.SUCCEEDED else None,
         "plan_sha256": str(plan_digest(plans)) if plans else None,
         "estimated_cost_usd": float(cloud_budget.committed_usd),
         **cost_report(cloud_budget),
         "reserved_unconfirmed_cost_usd": float(cloud_budget.unconfirmed_usd),
         "retry_wait_seconds": cloud_budget.retry_wait_seconds,
         "pacing_wait_seconds": cloud_budget.pacing_wait_seconds,
         "pacing_chunks": cloud_budget.pacing_chunks,
         "pacing_allowance_seconds": cloud_budget.pacing_chunks * policy.cloud_retry["pacing_wait_seconds_per_chunk"],
         "actual_cost_usd": cloud_budget.actual_cost_usd if cloud_budget.reported_costs else 0.0}, tuple(fallbacks)))
    write_summary(writer, acquired=acquired, acquisition_ref=acquisition_ref, prepared=prepared,
                  segmentation=segmentation, planned=planned, projection=projection, projection_ref=projection_ref,
                  inference_ref=inference_ref, outcome_ref=outcome_ref)
    manifest = writer.finish()
    return AttemptOutcome(manifest.status, tuple(r for r in (Reference("manifest.json"), custody_ref) if r), tuple(problems))


def _reconcile_safely(writer, budget, transport, *, max_seconds, scaled=False):
    try:
        reconcile(writer, budget, transport, max_seconds=max_seconds, scaled=scaled)
    except Exception as exc:
        _generation_error(writer, exc)


def _generation_error(writer, exc):
    try:
        record(writer, EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "cloud-generation-error", PRODUCER,
            {}, Status(Processing.CANCELLED if isinstance(exc, KeyboardInterrupt) else Processing.UNAVAILABLE),
            (), {"failure_type": type(exc).__name__, "user_cancel": isinstance(exc, KeyboardInterrupt)}))
    except Exception:
        return


def _infer(route, policy, worker, writer, work, planned, prepared, route_ref, price_ref, fallback_reason, *,
           compute_type=None, available_local_profiles=(), recovery_preset="balanced", languages=(), transcripts=None,
           recovery_route=None, window_languages=None, mode=None, language_ref=None, progress=None):
    compute_type = compute_type or compute_types(route.engine, route.profile)[0]
    worker_output = work / f"worker-{OpaqueId.mint(IdKind.RECORD)}.jsonl"
    request_path = work / "request.json"
    worker_request = planned.worker_request(prepared, language=languages[0] if languages else "auto")
    from .local.worker import LID_DECODING
    decoding = (LID_DECODING if mode == "identify-language" else worker_request.decoding) if route.engine == "faster-whisper" else (
        COHERE_DECODING if route.engine == "cohere-transcribe" else ALIGN_DECODING)
    request_record = {"audio_path": str(worker_request.audio_path),
        "language": worker_request.language, "decoding": decoding,
        "chunks": [chunk.worker_chunk() for chunk in planned.plan.chunks]}
    if transcripts is not None:
        request_record["transcripts"] = transcripts
    if window_languages is not None:
        request_record["window_languages"] = window_languages
    if mode is not None:
        request_record["mode"] = mode
    request_path.write_bytes(json_bytes(request_record))
    request_ref = published(writer.add_file(request_path, extension="json", role="worker-request"), "worker-request")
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
    admission = None
    model_acquisition = None
    model_verification, runtime_verification, storage_kind = None, None, None

    def observe_admission(value):
        nonlocal admission
        admission = value

    try:
        assets = preflight(route.profile, route.model_digest, paths=policy.paths, engine=route.engine)
        if route.runtime_digest is not None and assets.runtime["record"]["identity_digest"] != route.runtime_digest:
            raise LocalError("engine-not-installed", "runtime identity differs from the retained route observation",
                             "Verify the runtime and submit a fresh job.")
        model_acquisition = assets.model["acquisition"]
        storage_kind = assets.model.get("storage_kind", "owned")
        model_verification = assets.model.get("verification")
        runtime_verification = assets.runtime.get("verification")
        for role, value in (("model-manifest", assets.model["manifest"]), ("runtime-identity", assets.runtime["record"])):
            refs.append(published(writer.add_bytes(canonical_bytes(value), extension="json", role=role), role))
        licensing = assets.model["manifest"].get("licensing", {})
        if licensing.get("text_artifact") is not None:
            refs.append(published(writer.add_file(apache_text()[1], extension="txt", role="licence-text"), "licence-text"))
        if model_acquisition is not None:
            refs.append(published(writer.add_bytes(canonical_bytes(model_acquisition), extension="json",
                                                   role="model-acquisition"), "model-acquisition"))
        if worker is launch_worker:
            options = {"log_path": worker_log, "model_name": route.model,
                       "gpu_memory_margin_mb": policy.gpu_memory_margin_mb,
                       "admission_observer": observe_admission}
        else:
            from .local.families import window_seconds
            duration = {"input_seconds": window_seconds(planned.plan.chunks, planned.plan.sample_rate)} if route.engine == "qwen3-align" else {}
            memory_model = route.model if route.engine == "faster-whisper" else route.engine
            admit_gpu(route.profile, memory_model, compute_type, policy.gpu_memory_margin_mb,
                      observer=observe_admission, **duration)
            options = {}
        if route.engine != "faster-whisper":
            options["engine"] = route.engine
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
        reason = exc.code if cloud_fallback_allowed(exc.code) else "worker-start-failed"
        if exc.detail.startswith("worker cannot start"):
            reason = "worker-start-failed"
        if reason == "local-resources-unavailable":
            load_error = {"code": reason, "message": exc.detail, "gpu_admission": admission}
            failure = load_problem(load_error, recovery_route or route, compute_type, policy,
                                   cpu_available="cpu" in available_local_profiles, preset=recovery_preset)
        else:
            failure = _unavailable(reason, exc.detail, route.id)
    except OSError:
        if not worker_output.exists():
            failure = _unavailable("worker-start-failed", "Local worker could not start", route.id)
    except KeyboardInterrupt:
        worker_status = Processing.CANCELLED
    if worker_output.exists():
        refs.append(published(writer.add_file(worker_output, extension="jsonl", role="worker-output"), "worker-output"))
        rows = read_worker_output(worker_output)
    if worker_log.exists():
        refs.append(published(writer.add_file(worker_log, extension="txt", role="worker-log"), "worker-log"))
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
        failure = load_problem(load_error, recovery_route or route, compute_type, policy,
                               cpu_available="cpu" in available_local_profiles, preset=recovery_preset)
    elif not rows and worker_status is not Processing.CANCELLED and failure is None:
        failure = _unavailable("worker-start-failed", "Local worker produced no start evidence", route.id)
    if any(row["record"] == "chunk-start" for row in rows):
        failure = None
    loaded = next((row for row in rows if row["record"] == "loaded"), {})
    language = next((row.get("language") for row in rows if row["record"] == "request"), None) or next(
        (row["native"].get("language") for row in rows if row["record"] == "chunk-info"), None)
    verified_row = next((row for row in rows if row["record"] == "model-verified"), {})
    model_verification = verified_row.get("verification", model_verification)
    evidence = record(writer, EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "inference", PRODUCER,
        {"requested_device": route.profile, "requested_compute_type": compute_type},
        Status(Processing.UNAVAILABLE if failure else worker_status,
               ResultKind.PARTIAL if partial_windows(rows) else ResultKind.NONE), tuple(refs),
        {"engine": route.engine, "engine_version": loaded.get("versions", {}).get("faster-whisper"),
         "model": route.model, "model_repo": route.model_repo, "model_revision": route.model_revision,
         "model_acquisition": model_acquisition,
         "model_storage_kind": storage_kind, "model_verification": model_verification,
         "runtime_verification": runtime_verification,
         "model_manifest_digest": route.model_digest, "device": loaded.get("device"),
         "compute_type": loaded.get("compute_type"), "decoding": decoding,
         "gpu_admission": admission, "load_error": load_error, "problem": failure.to_dict() if failure else None,
         "language": language, "route_kind": "local", "fallback_reason": fallback_reason.code.value if fallback_reason else None,
         "estimated_cost_usd": route.cost.estimated_usd, "actual_cost_usd": 0.0,
         "started_at": started_at, "finished_at": time.time()},
        ()))
    return failure, evidence, rows, worker_status
