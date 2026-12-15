"""Authorized cloud requests with retained wire bytes and explicit transport plans."""
from __future__ import annotations

import json
import math
import time
from collections import Counter
from contextlib import ExitStack, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from fractions import Fraction

import httpx

from .pipeline.effects import Dispatch, LatestDispatch, publish_bytes, record_to
from ._archive import read_bytes
from .adapters.cloud import CLOUD, cloud_adapter, generation_route
from .adapters.contract import AudioPayload, HTTPRequest as HTTPRequest
from .adapters.openai import OPENAI, multipart as _multipart, native as _native  # noqa: F401
from .adapters.openrouter import BACKEND as GENERATION_BACKEND, OPENROUTER
from .adapters.response import observations
from . import catalog
from .catalog.openrouter import corroborated_model
from .cloud_retry import TRANSIENT, attempt_limit, billing, edge_retryable, wait as retry_wait
from .cloud_attempts import measure_http, trace_event
from .cloud_pacing import PACER
from . import keys
from .domain import (EngineLimits, ErrorCode, EvidenceRecord, Gap, IdKind, OpaqueId,
                     PlanInterval, Problem, Processing, Producer, ProviderFailure,
                     Sha256, Status, cost_upper_bound, json_bytes)
from .engines import EngineResult, ResponseSource
from .jobs import AttemptOutcome
from .segment import MIN_REGION_SECONDS, PlannedAudio, _same_reference, minimum_samples, partition_samples
from .provider import Audio, cloud_price, estimate_usd, unverifiable_price, upload_reservation
from .stage_tools import identity, invalid, json_object, observe, run

PRODUCER = Producer("ai-transcribe.cloud-engine", "1")
RESPONSE_MAX_BYTES = 4 * 1024 * 1024


def _response_headers(headers):
    return {key.lower(): value for key, value in headers.items()
            if key.lower().startswith("x-ratelimit-") or key.lower() in {
                "retry-after", "x-generation-id", "x-request-id"}}


def route_suppliers(requests, routes):
    def observed(route, key):
        return list(dict.fromkeys(r[key] for r in requests
                                 if r.get("route") == route and isinstance(r.get(key), str) and r[key]))
    return [{"route": route, "backend": route.split(":", 1)[0], "model": route.split(":", 1)[1],
             "reported_models": observed(route, "reported_model"),
             "reported_providers": observed(route, "reported_provider")}
            for route in dict.fromkeys(routes) if route.startswith(tuple(f"{backend}:" for backend in CLOUD))]


@dataclass(frozen=True)
class HTTPResponse:
    status: int
    body: bytes = field(repr=False)
    truncated: bool = False
    interrupted: bool = False
    headers: dict[str, str] = field(default_factory=dict)
    # A transport sets this when the key it sent appears anywhere in what came over the wire.
    credential: bool = False
    request_body_sent: bool = True


CREDENTIAL_STATUSES = (401, 403)
WITHHELD = "HTTP response body was withheld because it could carry a credential"


def withheld(response: HTTPResponse) -> bool:
    """Whether the response's body must not be retained.

    The body of an authentication or authorization failure is never kept, since providers repeat part
    of the key there, and neither is a response that carried the key it was sent with. Withholding
    changes what is kept and nothing else: every decision is taken from the whole response first.
    """
    return response.credential or response.status in CREDENTIAL_STATUSES


def _members(pairs):
    """An object as the list of its members: both of two members with one name are kept."""
    return pairs


def _strings(value):
    """Every string of a parsed body: values, and member names, at any depth."""
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, str):
            yield item
        elif isinstance(item, (list, tuple)):
            pending.extend(item)


def carries(key: str, headers, body: bytes) -> bool:
    """Whether the key appears in what came over the wire.

    That is any header's name or value, the body's bytes, and every string of the body once its JSON
    escapes are decoded: names as well as values, and each of two members that share a name. A body
    that cannot be walked as JSON is screened as bytes.
    """
    if any(key.lower() in name.lower() or key in value for name, value in headers):  # header names lose their case
        return True
    if key.encode() in body:
        return True
    try:
        return any(key in text for text in _strings(json.loads(body, object_pairs_hook=_members)))
    except (ValueError, RecursionError):
        return False


@dataclass(frozen=True)
class Computed:
    """What the tool computed from a whole response. Nothing in it is a copy of what the provider sent."""
    billing: str  # the failed-request treatment, one of cloud_retry.billing's words
    reported_cost_usd: float | None
    retry_after_seconds: float | None

    def recorded(self, *, withheld_success: bool) -> dict:
        """The part of a withheld response's record that says what it decided, under the tool's own names."""
        billing_word = self.billing
        if withheld_success:  # a success whose bytes cannot be kept: charged when it said so, else unknown
            billing_word = "reported-charge" if self.billing == "reported-charge" else "indeterminate"
        return {"billing": billing_word, "provider_reported_cost_usd": self.reported_cost_usd,
                "retry_after_seconds": self.retry_after_seconds}


def parsed(response: HTTPResponse) -> dict | None:
    """The whole body as a JSON object, or None when it is cut short or is not one."""
    if response.truncated or response.interrupted or len(response.body) > RESPONSE_MAX_BYTES:
        return None
    try:
        return json_object(response.body, "response")
    except ProviderFailure:
        return None


def computed(response: HTTPResponse, backend: str, *, wall: float) -> Computed:
    return _response_costs(response, parsed(response), backend, wall=wall)


def _response_costs(response, whole, backend, *, wall):
    """Decide billing, the reported cost and the rate-limit wait from the whole response.

    The result is the same whether the response is then kept or withheld.
    """
    from .cloud_pacing import _seconds
    truncated = response.truncated or len(response.body) > RESPONSE_MAX_BYTES
    retry_after = response.headers.get("retry-after")
    return Computed(billing(replace(response, truncated=truncated), whole, backend),
                    _reported_cost(whole, backend) if whole is not None else None,
                    _seconds(retry_after, wall) if retry_after is not None else None)


def withheld_problem(response: HTTPResponse, **arguments) -> Problem:
    return Problem.make(ErrorCode.CREDENTIAL_UNAVAILABLE, WITHHELD,
                        arguments={**arguments, "http_status": response.status, "bytes": len(response.body)})


class TransportUnavailable(Exception):
    """Local authorization or connection setup prevented dispatch."""


class KeyRefused(TransportUnavailable):
    """The key resolver gave no key; `problem` says which backend and why."""

    def __init__(self, problem):
        super().__init__(problem.message)
        self.problem = problem


@dataclass
class _InferenceSession:
    stack: ExitStack
    keys: dict = field(default_factory=dict)
    client: httpx.Client | None = None


class HTTPTransport:
    """Sends requests under the backend's key. A backend's store is asked once; its key, or its refusal, is kept in memory."""

    def __init__(self, *, transport=None, trust_env=True):
        self.transport = transport
        self.trust_env = trust_env
        self._keys = {}
        self._session = ContextVar("inference_session", default=None)
        self._pool = ContextVar("relay_connection_pool", default=None)

    def key(self, backend):
        session = self._session.get()
        cache = session.keys if session is not None else self._keys
        if backend not in cache:
            try:
                cache[backend] = keys.resolve(backend).value
            except keys.KeyUnavailable as exc:
                cache[backend] = KeyRefused(exc.problem)
            except (ValueError, OSError):
                cache[backend] = TransportUnavailable()
        if isinstance(cache[backend], TransportUnavailable):
            raise cache[backend]
        return cache[backend]

    def client(self, timeout):
        options = {} if self.transport is None else {"transport": self.transport}
        return httpx.Client(timeout=timeout, follow_redirects=False, trust_env=self.trust_env, **options)

    @contextmanager
    def session(self):
        """Own one lazily opened client for this run."""
        with ExitStack() as stack:
            token = self._session.set(_InferenceSession(stack))
            try:
                yield self
            finally:
                self._session.reset(token)

    @contextmanager
    def connection_pool(self):
        """Reuse connections without extending the lifetime of a take's credentials."""
        with ExitStack() as stack:
            token = self._pool.set(_InferenceSession(stack))
            try:
                yield
            finally:
                self._pool.reset(token)

    @contextmanager
    def connection(self, timeout):
        session = self._pool.get() or self._session.get()
        if session is None:
            with self.client(timeout) as client:
                yield client
            return
        if session.client is None:
            session.client = session.stack.enter_context(self.client(timeout))
        try:
            yield session.client
        finally:
            session.client.cookies.clear()

    def _authorize(self, request: HTTPRequest) -> tuple[str, dict[str, str]]:
        authorization = getattr(cloud_adapter(request.backend), "authorization", None)
        secret = None

        def key():
            nonlocal secret
            secret = self.key(request.backend)
            return secret

        try:
            auth = authorization(request.url, key) if authorization else {"Authorization": f"Bearer {key()}"}
        except ValueError as exc:
            raise TransportUnavailable() from exc
        if secret is None:
            secret = self.key(request.backend)
        return secret, auth

    def prepare(self, request: HTTPRequest) -> None:
        """Resolve and validate request credentials before any dispatch reservation."""
        self._authorize(request)

    def __call__(self, request: HTTPRequest) -> HTTPResponse:
        secret, auth = self._authorize(request)
        headers = {"Content-Type": request.content_type, "Accept-Encoding": "identity", **auth}
        timeout = httpx.Timeout(120, connect=30)
        body_sent = self.transport is not None

        def trace(event, _info):
            nonlocal body_sent
            trace_event(event)
            if event.endswith(".send_request_body.complete"):
                body_sent = True

        with self.connection(timeout) as client:
            with client.stream("POST", request.url, headers=headers, content=request.body, timeout=timeout,
                               extensions={"trace": trace}) as response:
                body = bytearray()
                try:
                    for block in response.iter_raw():
                        remaining = RESPONSE_MAX_BYTES - len(body)
                        body.extend(block[:remaining])
                        if len(block) > remaining:
                            return self.received(secret, response, body, block[remaining:], truncated=True,
                                                 request_body_sent=body_sent)
                except httpx.TransportError:
                    return self.received(secret, response, body, interrupted=True, request_body_sent=body_sent)
                return self.received(secret, response, body, request_body_sent=body_sent)

    @staticmethod
    def received(secret, response, body, beyond=b"", **state):
        """The response as received, screened for the key before any header is dropped or byte cut off."""
        credential = carries(secret, response.headers.multi_items(), bytes(body) + beyond)
        headers = {name: value for name, value in _response_headers(response.headers).items()
                   if secret.lower() not in name and secret not in value}
        return HTTPResponse(response.status_code, bytes(body), headers=headers, credential=credential, **state)

    def generation(self, generation_id, *, timeout):
        from .cloud_generation import MAX_BYTES
        secret = self.key(GENERATION_BACKEND)
        headers = {"Accept-Encoding": "identity", "Authorization": f"Bearer {secret}"}
        deadline = time.monotonic() + timeout
        with self.connection(httpx.Timeout(timeout)) as client:
            with client.stream("GET", OPENROUTER.generation_url,
                               params={"id": generation_id}, headers=headers, timeout=timeout) as response:
                body = bytearray()
                for block in response.iter_raw():
                    remaining = MAX_BYTES - len(body)
                    body.extend(block[:remaining])
                    if len(block) > remaining or time.monotonic() >= deadline:
                        return self.received(secret, response, body, block[remaining:], truncated=True)
                return self.received(secret, response, body)


@contextmanager
def inference_transport(injected, factory):
    """Own the default client or a supplied HTTPTransport. Scripted callables are borrowed."""
    transport = injected if injected is not None else factory()
    if isinstance(transport, HTTPTransport):
        if transport._session.get() is not None:
            yield transport
        else:
            with transport.session():
                yield transport
    else:
        yield transport


def _candidate(route, context):
    view = context.policy.catalog_view or catalog.read_view()
    return view.candidate(route.backend, route.model)


def _current_catalog(context):
    fresh = catalog.read_view()
    planned = context.policy.catalog_view
    if (planned is not None and len(planned.rows) == len(fresh.rows)
            and all(old is new for old, new in zip(planned.rows, fresh.rows))):
        return planned
    return fresh


def _admit_price(route, context, chunk, refs, *, first_chunk, pinned_view, term_count, upload_seconds=None, remaining=()):
    view = pinned_view if pinned_view is not None else _current_catalog(context)
    snapshot = view.snapshot
    candidate = view.candidate(route.backend, route.model)
    if upload_seconds is None:
        upload_seconds = chunk.input_end - chunk.input_start
    price, cost, check = cloud_price(candidate, Audio(route.cost.duration_seconds), context.policy, snapshot,
                                   view.digest, upload_seconds=upload_seconds, uploads=remaining,
                                   term_count=term_count)
    tariff = price.get("tariff", {})
    billable = tariff.get("request_billable_seconds", upload_seconds)
    estimate = estimate_usd(billable, cost.usd_per_minute) if check.passed else None
    reservation = (upload_reservation(remaining, cost.usd_per_minute, tariff.get("minimum_billable_seconds", 0))
                   if remaining and check.passed else cost.estimated_usd)
    committed = float(context.budget.committed_usd)
    over_budget = check.passed and (context.budget.exceeds(estimate, context.policy.max_cost_usd)
        or (first_chunk or remaining) and context.budget.exceeds(reservation, context.policy.max_cost_usd))
    snapshot_ref = (yield from publish_bytes(view.snapshot_bytes, extension="json", role="catalog-snapshot", field="catalog"))
    price_data = {**price, "estimate": cost.to_dict(), "committed_usd": committed, "request_estimate_usd": estimate}
    price_ref = yield from record_to(EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "price-evidence", PRODUCER,
        context.policy.scope(), Status(Processing.SUCCEEDED if check.passed and not over_budget else Processing.UNAVAILABLE),
        (snapshot_ref,), price_data))
    refs.extend((snapshot_ref, price_ref))
    problem = None
    if not check.passed or over_budget:
        reason = check.reason if not check.passed else "cost-ceiling-exceeded"
        message = (unverifiable_price(route.id, price) if reason == "cost-unverifiable"
                   else "Cloud estimate exceeds --max-cost; raise --max-cost or make the local route available")
        problem = Problem.make(ErrorCode(reason), message,
            arguments={"route": route.id, "flag": "--max-cost", "max_cost_usd": context.policy.max_cost_usd,
                       "estimate": cost.to_dict(), "committed_usd": committed, "request_estimate_usd": estimate})
    retry_estimate = reservation if remaining else estimate
    return estimate, retry_estimate, price_ref, problem, corroborated_model(route.id, price) is not None


def guarded_estimate(route, context, upload_seconds, *, term_count=None):
    view = _current_catalog(context)
    row = view.candidate(route.backend, route.model)
    policy = replace(context.policy, as_of=datetime.now().date().isoformat())
    if row is None or policy.require_zdr and row.zdr is not True:
        raise ProviderFailure(Problem.make(ErrorCode.ROUTE_EXHAUSTED, "Cloud route no longer satisfies data policy"))
    price, cost, check = cloud_price(row, Audio(upload_seconds), policy, view.snapshot, view.digest,
                                     upload_seconds=upload_seconds, term_count=term_count)
    if not check.passed:
        raise ProviderFailure(Problem.make(ErrorCode(check.reason), "Cloud dispatch price is outside policy"))
    billable = price.get("tariff", {}).get("request_billable_seconds", upload_seconds)
    return estimate_usd(billable, cost.usd_per_minute)


def transport_plan(route, context):
    source = context.planned.plan
    media = cloud_adapter(route.backend).media(_candidate(route, context))
    min_seconds = source.options.get("min_region_seconds", MIN_REGION_SECONDS)
    minimum = minimum_samples(min_seconds, source.sample_rate)
    _same_reference(context.prepared, source.reference_sha256, source.samples, source.sample_rate)
    ffmpeg = identity(context.runner, "ffmpeg")
    chunks, parents, adaptations, references = [], list(source.parents), [], [context.planned.record]
    rejected = []

    def encode(chunk):
        path = context.work / f"transport-{OpaqueId.mint(IdKind.RECORD)}.{media.safe_extension}"
        start, end = round(chunk.input_start * source.sample_rate), round(chunk.input_end * source.sample_rate)
        filters = f"atrim=start_sample={start}:end_sample={end},asetpts=PTS-STARTPTS"
        argv = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-n", "-i",
                str(context.prepared.path), "-map", "0:a:0", "-vn", "-map_metadata", "-1",
                "-af", filters, "-bitexact", "-flags:a", "+bitexact", *media.safe_codec_args, str(path)]
        result = run(context.runner, argv)
        audio = read_bytes(path)
        log_ref = (yield from publish_bytes(result.stderr, extension="txt", role="transport-log", field="transport-log"))
        references.append(log_ref)
        adaptation = {"interval": chunk.to_dict(), "adaptation": "reference-pcm-reencode",
                      "filters": filters, "codec": media.safe_codec, "format": media.safe_extension,
                      "codec_args": list(media.safe_codec_args), "max_upload_bytes": media.max_chunk_bytes,
                      "bitexact": True, "audio_sha256": str(Sha256.of(audio)), "bytes": len(audio),
                      "log": log_ref.to_dict(), "min_region_seconds": min_seconds,
                      "min_region_samples": minimum}
        if len(audio) > media.max_chunk_bytes:
            rejected.append({**adaptation, "reason": "upload-cap-exceeded"})
            path.unlink()
            first, last = round(chunk.core_start * source.sample_rate), round(chunk.core_end * source.sample_rate)
            count = max(2, (len(audio) + media.max_chunk_bytes - 1) // media.max_chunk_bytes)
            width = (last - first + count - 1) // count
            try:
                bounds = tuple(partition_samples(first, last, width, minimum))
            except ProviderFailure as exc:
                raise invalid("transport", "Upload cap cannot partition the core without sub-minimum children") from exc
            root = chunk.parent_id or chunk.id
            if chunk.parent_id is None:
                parents.append(chunk)
            for index, (left, right) in enumerate(bounds, 1):
                child = PlanInterval(f"{chunk.id}.{index}", chunk.region_id, left / source.sample_rate,
                    right / source.sample_rate, left / source.sample_rate, right / source.sample_rate, root)
                yield from encode(child)
            return
        chunks.append(chunk)
        adaptations.append(adaptation)
        path.replace(context.work / f"transport-{adaptation['audio_sha256']}.{media.safe_extension}")

    try:
        for chunk in source.chunks:
            yield from encode(chunk)
    except ProviderFailure as exc:
        yield from record_to(EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "transport-refusal", ffmpeg,
            {"min_region_seconds": min_seconds, "min_region_samples": minimum,
             "max_upload_bytes": media.max_chunk_bytes, "format": media.safe_extension},
            Status(Processing.FAILED), tuple(dict.fromkeys(references)),
            {"route": route.id, "source_plan_id": str(source.id), "problem": exc.problem.to_dict(),
             "adaptations": adaptations, "rejected_adaptations": rejected}))
        raise
    plan = replace(source, id=OpaqueId.mint(IdKind.PLAN), producer=PRODUCER,
        references=tuple(dict.fromkeys(references)), chunks=tuple(chunks), parents=tuple(parents),
        engine_limits=EngineLimits(PRODUCER),
        options={**source.options, "transport": route.id, "source_plan_id": str(source.id),
                 "min_region_seconds": min_seconds, "min_region_samples": minimum,
                 "subdivision": "size-ratio-balanced-sample-cores-with-minimum-duration"})
    evidence = yield from record_to(EvidenceRecord(plan.id, "transport-plan", ffmpeg, plan.options,
        Status(Processing.SUCCEEDED), plan.references,
        {"plan": plan.to_dict(), "adaptations": adaptations, "rejected_adaptations": rejected, "route": route.id}))
    _same_reference(context.prepared, source.reference_sha256, source.samples, source.sample_rate)
    return PlannedAudio(plan, evidence), adaptations


def original_transport(route, context):
    """Use the original media, compacting it when the caller permits transcoding."""
    plan = context.planned
    source = context.prepared
    extension = context.original_format
    media = cloud_adapter(route.backend).media(_candidate(route, context))
    path = source.path
    if not context.keep_original and source.content.bytes > media.safe_bytes_per_second * source.duration + 1024:
        encoded = context.work / f"transport-{plan.plan.id}.{media.safe_extension}"
        argv = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-n", "-i", str(path),
                "-map", "0:a:0", "-vn", "-sn", "-dn", "-map_metadata", "-1", "-bitexact",
                "-flags:a", "+bitexact", *media.safe_codec_args, str(encoded)]
        try:
            run(context.runner, argv)
        except ProviderFailure:
            encoded.unlink(missing_ok=True)
        else:
            if 0 < encoded.stat().st_size < source.content.bytes:
                path, extension = encoded, media.safe_extension
    content = observe(path)
    original = content if path == source.path else observe(source.path)
    if original != source.content or content.bytes > media.max_chunk_bytes:
        raise invalid("transport", "Original upload changed or exceeds the upload cap")
    return plan, [{"audio_sha256": str(content.sha256), "bytes": content.bytes, "format": extension,
                   "path": path}]


def _reported_cost(raw, backend=None):
    observe_cost = getattr(CLOUD.get(backend), "reported_cost_usd", None)
    if observe_cost is not None:
        return observe_cost(raw)
    usage = raw.get("usage")
    value = usage.get("cost", usage.get("total_cost")) if isinstance(usage, dict) else None
    value = raw.get("cost") if value is None else value
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0 else None


class CloudEngine:
    def __init__(self, transport, *, sleep=None, adapter=None):
        if adapter is not None:
            self.adapter = adapter
        self.transport = transport
        self.sleep = sleep or time.sleep

    def paced_transport(self, route, request, context, request_data, refs, *, public_price, upload_seconds, term_count):
        options = context.policy.cloud_retry
        pace = PACER.route(route.id)
        with pace.lock:
            delay = pace.delay(time.monotonic(), options["pacing_max_interval_seconds"])
            allowance = context.budget.pacing_chunks * options["pacing_wait_seconds_per_chunk"]
            request_data["pacing"] = {"interval_seconds": min(pace.interval, options["pacing_max_interval_seconds"]),
                                      "learned_headers": pace.headers,
                                      "basis": pace.interval_basis, "wait_seconds": delay,
                                      "rate_limit_eligible": pace.rate_limit_eligible,
                                      "planned_chunks": context.budget.pacing_chunks, "allowance_seconds": allowance,
                                      "cumulative_wait_seconds": context.budget.pacing_wait_seconds}
            if delay > options["pacing_max_interval_seconds"]:
                raise TransportUnavailable("pacing-wait-exceeds-cap")
            if context.budget.pacing_wait_seconds + delay > allowance:
                raise TransportUnavailable("pacing-total-wait-limit")
            if delay > 0:
                data = {"route": route.id, "interval": request_data["interval"],
                        "attempt_number": request_data["attempt_number"], "wait_seconds": delay,
                        "wait_reason": "route-pacing", "wait_state": "scheduled"}
                scheduled = yield from record_to(EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "cloud-pacing-wait",
                    PRODUCER, options, Status(Processing.NOT_RUN), (), data))
                refs.append(scheduled)
                context.budget.pacing_wait_seconds += delay
                started = time.monotonic()
                state = Processing.SUCCEEDED
                try:
                    self.sleep(delay)
                    data = {**data, "wait_state": "completed"}
                except KeyboardInterrupt:
                    state = Processing.CANCELLED
                    data = {**data, "wait_state": "cancelled"}
                    raise
                finally:
                    data = {**data, "wait_elapsed_seconds": max(0.0, time.monotonic() - started)}
                    request_data["pacing_wait"] = data
                    refs.append((yield from record_to(EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "cloud-pacing-wait",
                        PRODUCER, options, Status(state), (scheduled,), data))))
            settle = None
            if guard := context.budget.dispatch_guard:
                try:
                    estimate = guarded_estimate(route, context, upload_seconds, term_count=term_count)
                    estimate = max(estimate, request_data["estimated_cost_usd"])
                    if context.budget.exceeds(estimate, context.policy.max_cost_usd):
                        raise ProviderFailure(Problem.make(ErrorCode.COST_CEILING_EXCEEDED,
                                                          "Cloud dispatch exceeds the request ceiling"))
                    # Resolve local credentials before marking durable exposure so a locked or missing
                    # store never flags an unsent recording as possibly charged.
                    if prepare := getattr(self.transport, "prepare", None):
                        prepare(request)
                    settle = guard(estimate)
                    request_data["estimated_cost_usd"] = estimate
                except OSError as exc:
                    raise ProviderFailure(Problem.make(ErrorCode.COST_UNVERIFIABLE,
                                                       "Daily exposure could not be recorded")) from exc
            dispatched = time.monotonic()
            dispatch_data = {"dispatch_job_offset_seconds": max(0.0, dispatched - context.budget.started_monotonic),
                             "dispatched_at_utc": datetime.fromtimestamp(time.time(), timezone.utc).isoformat()}
            def mark_dispatched():
                pace.last_dispatch = dispatched
                request_data.update(dispatch_data)
                context.budget.upload_count += 1
                context.budget.upload_routes.add(route.id)
                if public_price:
                    context.budget.public_upload_routes.add(route.id)
                context.budget.upload_estimate += Fraction(str(request_data["estimated_cost_usd"]))
            context.budget.commit(request_data["estimated_cost_usd"])
            try:
                with measure_http(request_data) if context.budget.attempts is not None else nullcontext():
                    response = self.transport(request)
            except (TransportUnavailable, httpx.ConnectError, httpx.ConnectTimeout):
                context.budget.refund(request_data["estimated_cost_usd"])
                if settle:
                    settle(0, unsent=True)
                raise
            except BaseException:
                mark_dispatched()
                context.budget.upload_size_unknown = True
                raise
            mark_dispatched()
            if response.request_body_sent:
                context.budget.upload_bytes += len(request.body)
            else:
                context.budget.upload_size_unknown = True
            learned = pace.observe(response.status, _response_headers(response.headers), options,
                                   monotonic=time.monotonic(), wall=time.time(), retained=not withheld(response))
            return response, learned, settle

    def native(self, candidate, raw, chunk, request_data, context=None):
        route = f"{candidate.backend}:{candidate.model}" if candidate is not None else self.adapter.backend
        reading = self.adapter.read(route, raw, candidate=candidate,
                                    interval=chunk, request_data=request_data, context=context)
        request_data.update(reading.evidence)
        return list(reading.segments)

    def infer(self, route, context, fallback_reason):
        from .dictionary import options as dictionary_options
        from .stage_tools import json_object

        if context.original_format is None:
            planned, adaptations = yield from transport_plan(route, context)
        else:
            planned, adaptations = original_transport(route, context)
        context.budget.pacing_chunks += len(planned.plan.chunks)
        rows = [{"record": "audio", "sample_rate": planned.plan.sample_rate}]
        refs = [context.route_ref, context.price_ref, planned.record]
        requests = []
        response_sources = {}
        status, unavailable, problems = Processing.SUCCEEDED, None, []
        started_at = time.time()
        candidate = _candidate(route, context)
        wire_options = dictionary_options(candidate, context)
        pinned_view = context.policy.catalog_view if candidate.explicit_only and self.adapter.backend == GENERATION_BACKEND else None
        durations = ()
        if len(planned.plan.chunks) > 1 and (getattr(self.adapter, "always_reserve_uploads", False)
                or wire_options.keywords and getattr(self.adapter, "tariff", None)):
            rate = planned.plan.sample_rate
            durations = tuple((round(chunk.input_end * rate) - round(chunk.input_start * rate)) / rate
                              for chunk in planned.plan.chunks)
        remaining = Counter(durations)
        for index, (chunk, adaptation) in enumerate(zip(planned.plan.chunks, adaptations)):
            context.progress("chunk", route=route.id, chunk=index + 1, chunks=len(planned.plan.chunks))
            upload_seconds = durations[index] if durations else None
            admission = {"upload_seconds": upload_seconds, "remaining": tuple(remaining.items()),
                         "term_count": len(wire_options.keywords)}
            request_estimate, retry_estimate, price_ref, problem, public_price = yield from _admit_price(
                route, context, chunk, refs, first_chunk=index == 0, pinned_view=pinned_view, **admission)
            if problem is not None:
                status = Processing.UNAVAILABLE
                if not any(row.get("status") == "complete" for row in rows):
                    unavailable = problem
                else:
                    problems.append(problem)
                break
            audio = read_bytes(adaptation.get("path") or
                               context.work / f"transport-{adaptation['audio_sha256']}.{adaptation['format']}")
            if str(Sha256.of(audio)) != adaptation["audio_sha256"] or len(audio) != adaptation["bytes"]:
                raise invalid("transport", "Upload bytes differ from the transport plan")
            request = self.adapter.request(candidate, AudioPayload(audio, adaptation["format"]), wire_options)
            if context.request_retention == "full":
                request_ref = (yield from publish_bytes(request.body, extension="bin",
                                                                role="http-request-body", field="http-request"))
            else:
                from .request_payload import recipe
                request_recipe = recipe(request.body, request.content_type, plan=planned.record.path,
                                        chunk_id=chunk.id, audio=audio)
                request_ref = (yield from publish_bytes(json_bytes(request_recipe), extension="json",
                                                                role="http-request-recipe", field="http-request"))
            refs.append(request_ref)
            retryable = False
            headers, withheld_cost = {}, None
            options = context.policy.cloud_retry
            def refuse(problem):
                nonlocal unavailable
                if not any(row.get("status") == "complete" for row in rows):
                    unavailable = problem
                return AttemptOutcome(Status(Processing.UNAVAILABLE if unavailable else Processing.FAILED),
                                      problems=(problem,))

            def execute(attempt):
                nonlocal reading, raw, response_ref, response_body, unavailable, sent, retryable, headers, withheld_cost, settle
                sent = False
                try:
                    response, learned, settle = yield from self.paced_transport(
                        route, request, context, request_data, refs, public_price=public_price,
                        upload_seconds=upload_seconds if upload_seconds is not None else chunk.input_end - chunk.input_start,
                        term_count=len(wire_options.keywords))
                    sent = True
                    # Decisions read the headers in memory; a withheld response records none of them.
                    headers = _response_headers(response.headers)
                    request_data["response_headers"] = {} if withheld(response) else headers
                except ProviderFailure as exc:
                    return refuse(exc.problem)
                except TransportUnavailable as exc:
                    sent = False
                    if str(exc) in ("pacing-wait-exceeds-cap", "pacing-total-wait-limit"):
                        request_data.update(billing="not-dispatched", pacing_refusal=str(exc))
                        return refuse(Problem.make(ErrorCode.CLOUD_UNAVAILABLE, "Cloud pacing wait cannot fit",
                            arguments={"route": route.id, "reason": str(exc)}))
                    refused = exc.problem if isinstance(exc, KeyRefused) else None
                    return refuse(Problem.make(ErrorCode.CREDENTIAL_UNAVAILABLE,
                        refused.message if refused else "Cloud credentials are unavailable",
                        arguments={**(refused.recovery[0].arguments if refused else {}), "route": route.id},
                        remaining_capabilities=(route.id,)))
                except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                    sent = False
                    retryable = True
                    request_data.update(failure_type=type(exc).__name__, billing="not-dispatched")
                    return refuse(Problem.make(ErrorCode.CLOUD_UNAVAILABLE, "Cloud connection is unavailable",
                        arguments={"route": route.id, "failure_type": type(exc).__name__}))
                except KeyboardInterrupt:
                    sent = request_data["dispatched_at_utc"] is not None
                    raise
                except httpx.TransportError as exc:
                    sent = True
                    request_data.update(failure_type=type(exc).__name__, billing="indeterminate")
                    raise
                truncated = response.truncated or len(response.body) > RESPONSE_MAX_BYTES
                body = response.body[:RESPONSE_MAX_BYTES]
                held = withheld(response)
                if held:
                    request_data.update(http_status=response.status, response=None, response_withheld="credential",
                                        response_bytes=len(body), response_truncated=truncated,
                                        response_interrupted=response.interrupted)
                    yield Gap(f"files/response-withheld-{attempt.id}.bin",
                            withheld_problem(response, attempt_id=str(attempt.id), route=route.id))
                else:
                    response_ref = (yield from publish_bytes(body, extension="bin", role="http-response-body", field="http-response"))
                    refs.append(response_ref)
                    request_data.update(http_status=response.status, response=response_ref.to_dict(),
                                        response_bytes=len(body), response_truncated=truncated,
                                        response_interrupted=response.interrupted)
                kept = (response_ref,) if response_ref else ()
                if truncated or response.interrupted:
                    gap = f"files/response-tail-{attempt.id}.bin"
                    yield Gap(gap, Problem.make(ErrorCode.INVALID_REQUEST, "HTTP response body is incomplete",
                            arguments={"attempt_id": str(attempt.id), "operation": "job status"}))
                if response.interrupted:
                    request_data["billing"] = "indeterminate"
                    raise httpx.ReadError("HTTP response interrupted")
                # Every decision is taken from the whole response, withheld or not.
                whole = parsed(response)
                decided = _response_costs(response, whole, route.backend, wall=time.time())
                if settle:
                    settle(decided.reported_cost_usd)
                if held:
                    # A withheld response leaves what the tool computed, and no copy of what was sent.
                    request_data.update(decided.recorded(withheld_success=200 <= response.status < 300))
                    withheld_cost = decided.reported_cost_usd
                else:
                    raw = whole
                if not 200 <= response.status < 300:
                    treatment = decided.billing
                    request_data["billing"] = treatment
                    if response.status == 429 and treatment == "documented-unbilled":
                        pace = PACER.route(route.id)
                        with pace.lock:
                            if pace.interval > 0 and pace.learned == learned:
                                pace.rate_limit_eligible = True
                    retryable = (response.status in TRANSIENT and treatment == "documented-unbilled"
                                 or edge_retryable(response.status, treatment, route.backend)
                                 or treatment == "unverified" and getattr(
                                     self.adapter, "retry_unverified", lambda _: False)(response.status))
                    if context.budget.dispatch_guard and treatment != "documented-unbilled":
                        retryable = False
                        if response.status in (401, 403):
                            return AttemptOutcome(Status(Processing.FAILED), kept, (
                                Problem.make(ErrorCode.CREDENTIAL_UNAVAILABLE,
                                             f"Cloud transcription returned HTTP {response.status}",
                                             arguments={"route": route.id, "http_status": response.status},
                                             remaining_capabilities=(route.id,)),))
                        if response.status in TRANSIENT or response.status == 404:
                            return AttemptOutcome(Status(Processing.FAILED), kept, (
                                Problem.make(ErrorCode.CLOUD_UNAVAILABLE, "Cloud dispatch outcome is uncertain",
                                             arguments={"http_status": response.status}),))
                    request_data.update(self.adapter.refusal(candidate, response.status, request.provider_options))
                    problem = Problem.make(ErrorCode.ROUTE_EXHAUSTED, f"Cloud transcription returned HTTP {response.status}",
                        arguments={"route": route.id, "http_status": response.status}, remaining_capabilities=(route.id,))
                    if (response.status in (401, 403, 404) or response.status in TRANSIENT) and treatment not in (
                            "reported-charge", "output-present", "indeterminate") and not any(
                            row.get("status") == "complete" for row in rows):
                        code = ErrorCode.CREDENTIAL_UNAVAILABLE if response.status in (401, 403) else ErrorCode.CLOUD_UNAVAILABLE
                        unavailable = replace(problem, code=code)
                    return AttemptOutcome(Status(Processing.UNAVAILABLE if unavailable else Processing.FAILED),
                                          kept, (unavailable or problem,))
                if held:
                    # A success whose bytes cannot be kept is no evidence; its charge still counts.
                    return AttemptOutcome(Status(Processing.FAILED), (),
                                          (withheld_problem(response, attempt_id=str(attempt.id), route=route.id),))
                if truncated:
                    return AttemptOutcome(Status(Processing.FAILED), kept,
                        (Problem.make(ErrorCode.INVALID_REQUEST, "Cloud response exceeds retained byte limit",
                                      arguments={"route": route.id, "operation": "job status"}),))
                try:
                    raw = raw if raw is not None else json_object(body, "response")
                    reading = self.adapter.read(route.id, raw, candidate=candidate, interval=chunk,
                                                request_data=request_data, context=context)
                except (ProviderFailure, TypeError, ValueError, KeyError) as exc:
                    problem = exc.problem if isinstance(exc, ProviderFailure) else Problem.make(
                        ErrorCode.INVALID_REQUEST, "Cloud response is invalid", arguments={"route": route.id})
                    return AttemptOutcome(Status(Processing.FAILED), (response_ref,), (problem,))
                rows.extend(reading.segment_rows(chunk))
                if generation_route(route.id) and headers.get("x-generation-id"):
                    required = not context.budget.defer_generation or self.adapter.generation_can_change_reading(
                        candidate, raw, request_data, reading, chunk, planned.plan)
                    if required:
                        context.budget.generation_required = True
                        response_body = body
                    else:
                        request_data["generation_reading_independent"] = True
                return AttemptOutcome(Status(Processing.SUCCEEDED), (response_ref,))

            request_data = {"requested_model": route.model,
                            "provider_options": request.provider_options,
                            "interval": chunk.to_dict(),
                            "payload_sha256": str(Sha256.of(request.body)), "request": request_ref.to_dict(),
                            "request_retention": context.request_retention}
            if request.transcription_controls is not None:
                request_data["transcription_controls"] = request.transcription_controls
            rows.append({"record": "chunk-start", "chunk": {"id": chunk.id}, "bounds": chunk.worker_chunk(),
                "sample_start": round(chunk.input_start * planned.plan.sample_rate),
                "sample_end": round(chunk.input_end * planned.plan.sample_rate)})
            base_request_data = dict(request_data)
            waited = 0.0
            for number in range(1, max(options["retry_max_attempts"], options["retry_rate_limit_max_attempts"]) + 1):
                if number > 1 and pinned_view is None:
                    request_estimate, retry_estimate, price_ref, problem, public_price = yield from _admit_price(
                        route, context, chunk, refs, first_chunk=False, pinned_view=None, **admission)
                    if problem is not None:
                        status = Processing.UNAVAILABLE
                        if not any(row.get("status") == "complete" for row in rows):
                            unavailable = problem
                        else:
                            problems.append(problem)
                        break
                reading = response_body = None
                raw, response_ref, child, sent, retryable = None, None, None, False, False
                headers, withheld_cost = {}, None
                attempt_problems = ()
                cost_index, settle = None, None
                request_data = {**base_request_data, "route": route.id, "attempt_number": number,
                                "estimated_cost_usd": request_estimate,
                                "retry_policy": options, "dispatch_job_offset_seconds": None, "dispatched_at_utc": None}
                try:
                    child = yield Dispatch(route.id,
                        {**request.snapshot(request_ref), "attempt_number": number, "plan_id": str(planned.plan.id),
                         "chunk": chunk.to_dict()}, execute)
                    status = child.outcome.status.processing
                    attempt_problems = child.outcome.problems
                except KeyboardInterrupt:
                    status = Processing.CANCELLED
                except ProviderFailure as exc:
                    status = Processing.UNAVAILABLE if exc.problem.code is ErrorCode.AUTHORITY_MISSING else Processing.FAILED
                    attempt_problems = (exc.problem,)
                if raw is not None:
                    request_data.update((reading or observations(route.id, raw)).observations(),
                                        provider_reported_cost_usd=_reported_cost(raw, route.backend))
                if sent:
                    actual = _reported_cost(raw, route.backend) if raw is not None else withheld_cost
                    cost_index = len(context.budget.reported_costs)
                    context.budget.reported_costs.append(actual)
                    context.budget.observe(request_data["estimated_cost_usd"], actual)
                    if settle:
                        context.budget.dispatch_costs[cost_index] = settle
                        if context.budget.defer_generation:
                            settle(actual)
                raw = reading = None
                if child:
                    request_data.update(attempt_id=str(child.id), attempt_state=child.state.value,
                                        request_sha256=str(child.request_sha256),
                                        authority=child.grant.authority if child.grant else None)
                else:
                    latest = yield LatestDispatch(request_data["payload_sha256"])
                    request_data.update(attempt_id=str(latest.id) if latest else None,
                        attempt_state=latest.state.value if latest else None,
                        request_sha256=str(latest.request_sha256) if latest else None,
                        authority=latest.grant.authority if latest and latest.grant else None)
                if response_body is not None and child and status is Processing.SUCCEEDED:
                    path = (context.response_work or context.work) / f"response-{child.id}.json"
                    try:
                        with path.open("xb") as stream:
                            stream.write(response_body)
                    except OSError:
                        # A missing source is a reconciliation error if the lookup qualifies it.
                        pass
                    else:
                        response_sources[str(child.id)] = ResponseSource(path, response_ref, Sha256.of(response_body))
                response_body = None
                request_data["status"] = status.value
                request_data["problems"] = [p.to_dict() for p in attempt_problems]
                chosen_wait, wait_reason = 0.0, ("success" if status is Processing.SUCCEEDED else
                    "billing-" + request_data["billing"] if "billing" in request_data and not retryable else
                    "nontransient")
                limit = attempt_limit(request_data.get("http_status"), headers, options)
                request_data["attempt_limit"] = limit
                if retryable and status not in (Processing.SUCCEEDED, Processing.CANCELLED):
                    if number >= limit:
                        wait_reason = "attempt-limit"
                    elif context.budget.exceeds(retry_estimate, context.policy.max_cost_usd):
                        wait_reason = "cost-ceiling-exceeded"
                        problem = Problem.make(ErrorCode.COST_CEILING_EXCEEDED, "Another cloud attempt exceeds --max-cost",
                            arguments={"route": route.id, "flag": "--max-cost",
                                       "committed_usd": float(context.budget.committed_usd),
                                       "request_estimate_usd": request_estimate, "max_cost_usd": context.policy.max_cost_usd})
                        if not any(row.get("status") == "complete" for row in rows):
                            unavailable = problem
                        attempt_problems = (problem,)
                    else:
                        chosen_wait, wait_reason = retry_wait(headers, number, options)
                        if wait_reason != "retry-after-exceeds-cap" and (
                                context.budget.retry_wait_seconds + chosen_wait > options.get("retry_job_max_wait_seconds", 60.0)):
                            chosen_wait, wait_reason = 0.0, "job-wait-limit"
                        if waited + chosen_wait > options["retry_max_wait_seconds"]:
                            chosen_wait, wait_reason = 0.0, "total-wait-limit"
                again = retryable and number < limit and wait_reason not in (
                    "attempt-limit", "total-wait-limit", "cost-ceiling-exceeded", "retry-after-exceeds-cap", "job-wait-limit") and status is not Processing.CANCELLED
                request_data["problems"] = [p.to_dict() for p in attempt_problems]
                request_data.update(wait_seconds=chosen_wait, wait_reason=wait_reason, retry_scheduled=again,
                                    retried=number > 1, cumulative_wait_seconds=waited + chosen_wait,
                                    cumulative_job_wait_seconds=context.budget.retry_wait_seconds + chosen_wait,
                                    wait_state="not-scheduled")
                wait_ref = None
                if again:
                    wait_ref = yield from record_to(EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "cloud-retry-wait",
                        PRODUCER, options, Status(Processing.NOT_RUN),
                        tuple(r for r in (planned.record, price_ref, request_ref, response_ref) if r),
                        {**request_data, "wait_state": "scheduled"}))
                    refs.append(wait_ref)
                    context.budget.retry_wait_seconds += chosen_wait
                    wait_started = time.monotonic()
                    try:
                        self.sleep(chosen_wait)
                        request_data["wait_state"] = "completed"
                    except KeyboardInterrupt:
                        request_data["dispatch_failure"] = {"status": status.value,
                                                            "problems": request_data["problems"]}
                        status, unavailable, again = Processing.CANCELLED, None, False
                        attempt_problems = ()
                        request_data.update(status=status.value, retry_scheduled=False,
                                            wait_state="cancelled", problems=[])
                    request_data["wait_elapsed_seconds"] = max(0.0, time.monotonic() - wait_started)
                if context.budget.attempts is not None:
                    context.budget.attempts.record(request_data)
                request_evidence = yield from record_to(EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "cloud-request", PRODUCER,
                    {}, Status(status), tuple(r for r in (planned.record, price_ref, request_ref, response_ref, wait_ref) if r), request_data))
                refs.append(request_evidence)
                requests.append(request_data)
                if cost_index is not None:
                    context.budget.requests.append((cost_index, request_data, request_evidence))
                if sent or request_data.get("billing") == "documented-unbilled":
                    context.budget.references.extend(r for r in
                        (request_evidence, planned.record, price_ref, request_ref, response_ref) if r)
                if not again:
                    problems.extend(attempt_problems)
                    break
                waited += chosen_wait
                unavailable = None
            rows.append({"record": "chunk-end", "chunk": {"id": chunk.id},
                         "status": "complete" if status is Processing.SUCCEEDED else "partial"})
            if status is not Processing.SUCCEEDED:
                break
            if durations:
                remaining[upload_seconds] -= 1
                if not remaining[upload_seconds]:
                    del remaining[upload_seconds]
        native_ref = (yield from publish_bytes(b"".join(json_bytes(row) for row in rows),
            extension="jsonl", role="engine-output", field="engine-output"))
        refs.append(native_ref)
        data = {"engine": route.engine, "backend": route.backend, "model": route.model, "route_kind": "cloud",
                "speaker_scope": "chunk-local" if context.speakers else None,
                "route_suppliers": route_suppliers(requests, (route.id,)),
                "fallback_reason": fallback_reason.code.value if fallback_reason else None,
                "estimated_cost_usd": route.cost.estimated_usd,
                "actual_cost_usd": context.budget.actual_cost_usd,
                "committed_cost_usd": float(context.budget.committed_usd),
                "reserved_unconfirmed_cost_usd": float(context.budget.unconfirmed_usd),
                "retry_wait_seconds": context.budget.retry_wait_seconds,
                "pacing_wait_seconds": context.budget.pacing_wait_seconds,
                "pacing_chunks": context.budget.pacing_chunks,
                "pacing_allowance_seconds": context.budget.pacing_chunks * context.policy.cloud_retry["pacing_wait_seconds_per_chunk"],
                "started_at": started_at, "finished_at": time.time(),
                "problem": unavailable.to_dict() if unavailable else None,
                "requested_model": route.model, "reported_models": [r.get("reported_model") for r in requests],
                "provider_options": [r.get("provider_options") for r in requests],
                "reported_providers": [r.get("reported_provider") for r in requests],
                "timing_observations": [r["timing"] for r in requests if "timing" in r],
                "requests": requests, "retry_policy": context.policy.cloud_retry,
                "usage": [r.get("usage") for r in requests], "language": next((r.get("language") for r in requests if r.get("language")), None)}
        observation = EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "inference", PRODUCER,
            {}, Status(status), tuple(dict.fromkeys((*refs, *context.budget.references))), data)
        evidence = yield from record_to(observation)
        return EngineResult(planned, evidence, tuple(rows), status, unavailable, tuple(problems),
                            observation=observation, response_sources=response_sources)


class OpenAIEngine(CloudEngine):
    adapter = OPENAI


class OpenRouterEngine(CloudEngine):
    adapter = OPENROUTER


def cloud_engine(backend, transport):
    return CloudEngine(transport, adapter=cloud_adapter(backend))


def continue_rate_limited(route, result, context, candidates, transport, on_fallback):
    """Retain completed chunks and retry only remaining cores on eligible cloud routes."""
    def inference_data(current):
        return current.observation.data if current.observation else {}

    def exhausted(current):
        data = inference_data(current)
        requests = data.get("requests", ())
        last = requests[-1] if requests else {}
        dispatched = requests[-2] if last.get("pacing_refusal") and len(requests) > 1 else last
        eligible_pacing = last.get("pacing_refusal") and last.get("pacing", {}).get("rate_limit_eligible", False)
        eligible_dispatch = (dispatched.get("http_status") == 429 and dispatched.get("billing") == "documented-unbilled"
                             or not context.budget.dispatch_guard and
                             edge_retryable(dispatched.get("http_status"), dispatched.get("billing"), data.get("backend")))
        return (current.status in (Processing.FAILED, Processing.UNAVAILABLE)
                and (eligible_dispatch or eligible_pacing) and not last.get("retry_scheduled")
                and (not context.policy.cloud_route_order or last.get("wait_reason") != "cost-ceiling-exceeded"))

    def completed(current):
        return {r["chunk"]["id"] for r in current.rows if r["record"] == "chunk-end" and r["status"] == "complete"}

    if not context.policy.cloud_retry["rate_limit_chunk_fallback"] or not completed(result) or not exhausted(result):
        return result
    if not candidates:
        return result
    history = [(route, result)]
    completed_chunks, completed_rows, chunk_routes = [], [], {}
    for next_route, price_ref in candidates:
        done = completed(result)
        completed_chunks.extend(replace(c, parent_id=None) for c in result.planned.plan.chunks if c.id in done)
        completed_rows.extend(r for r in result.rows if r.get("chunk", {}).get("id") in done)
        chunk_routes.update({identifier: route.id for identifier in done})
        remaining = tuple(replace(c, parent_id=None) for c in result.planned.plan.chunks if c.id not in done)
        source = result.planned.plan
        plan = replace(source, id=OpaqueId.mint(IdKind.PLAN), producer=PRODUCER,
            chunks=remaining, parents=(), references=(result.planned.record, result.evidence),
            options={**source.options, "continuation_from_route": route.id})
        plan_ref = yield from record_to(EvidenceRecord(plan.id, "cloud-continuation-plan", PRODUCER,
            plan.options, Status(Processing.SUCCEEDED), plan.references, {"plan": plan.to_dict()}))
        seconds = sum(c.input_end - c.input_start for c in remaining)
        rate = next_route.cost.usd_per_minute
        tariff = next_route.price_evidence.get("tariff")
        if tariff:
            uploads = Counter(c.input_end - c.input_start for c in remaining)
            estimate = cost_upper_bound(upload_reservation(uploads.items(), rate, tariff["minimum_billable_seconds"]))
        else:
            estimate = estimate_usd(seconds, rate)
        next_route = replace(next_route, cost=replace(next_route.cost, duration_seconds=seconds, estimated_usd=estimate))
        failure = result.problems[-1] if result.problems else result.unavailable
        yield from on_fallback(route, next_route, failure, price_ref)
        next_context = replace(context, planned=PlannedAudio(plan, plan_ref), price_ref=price_ref)
        engine = cloud_engine(next_route.backend, transport)
        try:
            result = yield from engine.infer(next_route, next_context, failure)
        except ProviderFailure as exc:
            refusal = yield from record_to(EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "cloud-continuation-refusal",
                PRODUCER, {"route": next_route.id}, Status(Processing.FAILED), (plan_ref, price_ref),
                {"problem": exc.problem.to_dict()}))
            result = EngineResult(next_context.planned, refusal, ({"record": "audio", "sample_rate": plan.sample_rate},),
                                  Processing.FAILED, problems=(exc.problem,))
        route = next_route
        history.append((route, result))
        price_refusal = (result.unavailable is not None and result.unavailable.code in
                         (ErrorCode.COST_CEILING_EXCEEDED, ErrorCode.COST_UNVERIFIABLE)
                         and not inference_data(result).get("requests"))
        if not exhausted(result) and (not price_refusal or context.policy.cloud_route_order):
            break
    chunk_routes.update({r["chunk"]["id"]: route.id for r in result.rows if r.get("chunk")})
    chunks = (*completed_chunks, *(replace(c, parent_id=None) for c in result.planned.plan.chunks))
    references = tuple(dict.fromkeys(ref for _, item in history for ref in (item.planned.record, item.evidence)))
    plan = replace(result.planned.plan, id=OpaqueId.mint(IdKind.PLAN), producer=PRODUCER,
        chunks=chunks, parents=(), references=references,
        options={**context.planned.plan.options, "chunk_routes": chunk_routes,
                 "source_plan_id": str(context.planned.plan.id)})
    plan_ref = yield from record_to(EvidenceRecord(plan.id, "cloud-continuation-plan", PRODUCER,
        plan.options, Status(Processing.SUCCEEDED), references, {"plan": plan.to_dict()}))
    rows = (result.rows[0], *completed_rows, *result.rows[1:])
    state = Processing.FAILED if result.status is Processing.UNAVAILABLE else result.status
    problems = result.problems or ((result.unavailable,) if result.unavailable else ())
    data = [inference_data(item) for _, item in history]
    first_data, last_data = data[0], data[-1]
    requests = [req for item in data for req in item.get("requests", ())]
    suppliers = route_suppliers(requests, chunk_routes.values())
    backends = list(dict.fromkeys(s["backend"] for s in suppliers))
    model = suppliers[0]["model"] if len(suppliers) == 1 else "mixed"
    observation = EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "cloud-continuation", PRODUCER,
        {}, Status(state), (*references, plan_ref),
        {**first_data, "chunk_routes": chunk_routes,
         "engine": first_data["engine"] if len(suppliers) == 1 else "mixed",
         "backend": backends[0] if len(backends) == 1 else "mixed",
         "model": model, "requested_model": model, "route_suppliers": suppliers,
         "reported_models": [r.get("reported_model") for r in requests],
         "reported_providers": [r.get("reported_provider") for r in requests],
         "provider_options": [r.get("provider_options") for r in requests],
         "route_inferences": [{"route": r.id, "inference": item.evidence.to_dict(), "status": item.status.value}
                              for r, item in history],
         "requests": requests,
         "usage": [usage for item in data for usage in item.get("usage", ())],
         "finished_at": last_data.get("finished_at"), "actual_cost_usd": context.budget.actual_cost_usd,
         "committed_cost_usd": float(context.budget.committed_usd),
         "reserved_unconfirmed_cost_usd": float(context.budget.unconfirmed_usd),
         "retry_wait_seconds": context.budget.retry_wait_seconds,
                "pacing_wait_seconds": context.budget.pacing_wait_seconds,
                "pacing_chunks": context.budget.pacing_chunks,
                "pacing_allowance_seconds": context.budget.pacing_chunks * context.policy.cloud_retry["pacing_wait_seconds_per_chunk"],
                      "problems": [p.to_dict() for p in problems]})
    evidence = yield from record_to(observation)
    response_sources = {key: source for _, item in history for key, source in item.response_sources.items()}
    return EngineResult(PlannedAudio(plan, plan_ref), evidence, rows, state, problems=problems,
                        chunk_routes=chunk_routes, observation=observation, response_sources=response_sources)
