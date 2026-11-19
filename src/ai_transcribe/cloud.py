"""Authorized cloud requests with retained wire bytes and explicit transport plans."""
from __future__ import annotations

import base64
import json
import math
import time
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone

import httpx

from ._archive import read_bytes
from . import catalog
from .cloud_retry import TRANSIENT, attempt_limit, billing, edge_retryable, wait as retry_wait
from .cloud_pacing import PACER
from .cloud_turns import assemble, default_options, speaker_label
from .cloud_text import WordAssignmentError, assign_words, text_key, text_segments
from .cloud_features import speakers
from .cloud_timing import normalize, observation, structured_request
from . import keys
from .domain import (EngineLimits, ErrorCode, EvidenceRecord, Gap, IdKind, OpaqueId,
                     PlanInterval, Problem, Processing, Producer, ProviderFailure,
                     Sha256, Status, json_bytes)
from .engines import EngineResult
from .jobs import AttemptOutcome
from .providers import OPENAI_ENDPOINT, OPENROUTER_ENDPOINT, _openai_form_data
from .segment import MIN_REGION_SECONDS, PlannedAudio, _same_reference, minimum_samples, partition_samples
from .provider import Audio, cloud_price, estimate_usd, unverifiable_price
from .stage_tools import identity, invalid, json_object, published, record, run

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
            for route in dict.fromkeys(routes) if route.startswith(("openai:", "openrouter:"))]


@dataclass(frozen=True)
class HTTPRequest:
    backend: str
    url: str
    content_type: str
    body: bytes

    def snapshot(self, payload_artifact):
        return {"backend": self.backend, "method": "POST", "url": self.url,
                "headers": {"Content-Type": self.content_type, "Accept-Encoding": "identity"},
                "payload_artifact": payload_artifact.to_dict(), "payload_bytes": len(self.body),
                "payload_sha256": str(Sha256.of(self.body))}


@dataclass(frozen=True)
class HTTPResponse:
    status: int
    body: bytes = field(repr=False)
    truncated: bool = False
    interrupted: bool = False
    headers: dict[str, str] = field(default_factory=dict)
    # A transport sets this when the key it sent appears anywhere in what came over the wire.
    credential: bool = False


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
    """Decide billing, the reported cost and the rate-limit wait from the whole response.

    The result is the same whether the response is then kept or withheld.
    """
    from .cloud_pacing import _seconds
    whole = parsed(response)
    truncated = response.truncated or len(response.body) > RESPONSE_MAX_BYTES
    retry_after = response.headers.get("retry-after")
    return Computed(billing(replace(response, truncated=truncated), whole, backend),
                    _reported_cost(whole) if whole is not None else None,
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

    def __init__(self, *, transport=None):
        self.transport = transport
        self._keys = {}
        self._session = ContextVar("inference_session", default=None)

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
        return httpx.Client(timeout=timeout, follow_redirects=False, **options)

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
    def connection(self, timeout):
        session = self._session.get()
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

    def __call__(self, request: HTTPRequest) -> HTTPResponse:
        secret = self.key(request.backend)
        headers = {"Content-Type": request.content_type, "Accept-Encoding": "identity",
                   "Authorization": f"Bearer {secret}"}
        timeout = httpx.Timeout(120, connect=30)
        with self.connection(timeout) as client:
            with client.stream("POST", request.url, headers=headers, content=request.body, timeout=timeout) as response:
                body = bytearray()
                try:
                    for block in response.iter_raw():
                        remaining = RESPONSE_MAX_BYTES - len(body)
                        body.extend(block[:remaining])
                        if len(block) > remaining:
                            return self.received(secret, response, body, block[remaining:], truncated=True)
                except httpx.TransportError:
                    return self.received(secret, response, body, interrupted=True)
                return self.received(secret, response, body)

    @staticmethod
    def received(secret, response, body, beyond=b"", **state):
        """The response as received, screened for the key before any header is dropped or byte cut off."""
        credential = carries(secret, response.headers.multi_items(), bytes(body) + beyond)
        headers = {name: value for name, value in _response_headers(response.headers).items()
                   if secret.lower() not in name and secret not in value}
        return HTTPResponse(response.status_code, bytes(body), headers=headers, credential=credential, **state)

    def generation(self, generation_id, *, timeout):
        from .cloud_generation import MAX_BYTES
        secret = self.key("openrouter")
        headers = {"Accept-Encoding": "identity", "Authorization": f"Bearer {secret}"}
        deadline = time.monotonic() + timeout
        with self.connection(httpx.Timeout(timeout)) as client:
            with client.stream("GET", "https://openrouter.ai/api/v1/generation",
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
        with transport.session():
            yield transport
    else:
        yield transport


def _candidate(route, context):
    view = context.policy.catalog_view or catalog.read_view()
    return view.candidate(route.backend, route.model)


def _admit_price(route, context, chunk, refs, *, first_chunk, pinned_view):
    view = pinned_view if pinned_view is not None else catalog.read_view()
    snapshot = view.snapshot
    candidate = view.candidate(route.backend, route.model)
    price, cost, check = cloud_price(candidate, Audio(route.cost.duration_seconds), context.policy, snapshot, view.digest)
    estimate = estimate_usd(chunk.input_end - chunk.input_start, cost.usd_per_minute) if check.passed else None
    committed = float(context.budget.committed_usd)
    over_budget = check.passed and (context.budget.exceeds(estimate, context.policy.max_cost_usd)
        or first_chunk and context.budget.exceeds(cost.estimated_usd, context.policy.max_cost_usd))
    snapshot_ref = published(context.writer.add_bytes(json_bytes(snapshot), extension="json", role="catalog-snapshot"), "catalog")
    price_data = {**price, "estimate": cost.to_dict(), "committed_usd": committed, "request_estimate_usd": estimate}
    price_ref = record(context.writer, EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "price-evidence", PRODUCER,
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
    return estimate, price_ref, problem


def _multipart(model, response_kind, audio, extension, *, languages=(), prompt=None, keywords=()):
    fields = _openai_form_data(model=model, response_kind=response_kind, language=languages, prompt=prompt, keywords=keywords)
    boundary = "ai-transcribe-" + str(Sha256.of(json_bytes(fields) + audio))
    parts = []
    for name, value in fields.items():
        for item in value if isinstance(value, list) else (value,):
            parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{item}\r\n'.encode())
    mime = {"m4a": "audio/mp4", "ogg": "audio/ogg", "wav": "audio/wav"}[extension]
    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="audio.{extension}"\r\nContent-Type: {mime}\r\n\r\n'.encode() + audio + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    return HTTPRequest("openai", OPENAI_ENDPOINT, f"multipart/form-data; boundary={boundary}", b"".join(parts))


def transport_plan(route, context):
    source = context.planned.plan
    media = _candidate(route, context).media_policy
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
        log_ref = published(context.writer.add_bytes(result.stderr, extension="txt", role="transport-log"), "transport-log")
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
                encode(child)
            return
        chunks.append(chunk)
        adaptations.append(adaptation)
        path.replace(context.work / f"transport-{adaptation['audio_sha256']}.{media.safe_extension}")

    try:
        for chunk in source.chunks:
            encode(chunk)
    except ProviderFailure as exc:
        record(context.writer, EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "transport-refusal", ffmpeg,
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
    evidence = record(context.writer, EvidenceRecord(plan.id, "transport-plan", ffmpeg, plan.options,
        Status(Processing.SUCCEEDED), plan.references,
        {"plan": plan.to_dict(), "adaptations": adaptations, "rejected_adaptations": rejected, "route": route.id}))
    _same_reference(context.prepared, source.reference_sha256, source.samples, source.sample_rate)
    return PlannedAudio(plan, evidence), adaptations


def _native(raw, chunk, request_data=None):
    def timed(item):
        return (isinstance(item, dict) and type(item.get("start")) in (int, float)
                and type(item.get("end")) in (int, float) and 0 <= item["start"] <= item["end"]
                <= chunk.input_end - chunk.input_start + .1)
    def words(values):
        return [{"word": w.get("word", w.get("text", "")), "start": w["start"], "end": w["end"]}
                for w in values or [] if timed(w) and isinstance(w.get("word", w.get("text")), str)]
    segments = text_segments(raw)
    flat = words(raw.get("words"))
    output = [{"text": s["text"], "speaker": s.get("speaker"), "words": [], "word_joiner": " ",
               **({"start": s["start"], "end": s["end"]} if timed(s) else {})} for s in segments]
    reason = None
    try:
        if raw.get("segments") and (flat or any(s.get("words") for s in segments)):
            if not all(timed(s) for s in segments):
                raise WordAssignmentError("missing-segment-timing")
            segments = [{**s, **({"words": words(s["words"])} if s.get("words") else {})} for s in segments]
            groups = assign_words(segments, flat)
            for native, owned in zip(output, groups):
                native["words"] = owned
        elif flat:
            if len(output) != 1 or text_key(" ".join(w["word"] for w in flat)) != text_key(output[0]["text"]):
                raise WordAssignmentError("inconsistent-words-text")
            output[0]["words"] = flat
    except WordAssignmentError as exc:
        reason = str(exc)
    if request_data is not None:
        rule = ("explicit-segment-words-and-containment/1" if any(s.get("words") for s in segments)
                else "segment-text-order-and-midpoint/1")
        request_data["word_assignment"] = {"rule": rule, "reason": reason}
    return output


def _reported_cost(raw):
    usage = raw.get("usage")
    value = usage.get("cost", usage.get("total_cost")) if isinstance(usage, dict) else None
    value = raw.get("cost") if value is None else value
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0 else None


class CloudEngine:
    def __init__(self, transport, *, sleep=None):
        self.transport = transport
        self.sleep = sleep or time.sleep

    def paced_transport(self, route, request, context, request_data, refs):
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
                scheduled = record(context.writer, EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "cloud-pacing-wait",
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
                    refs.append(record(context.writer, EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "cloud-pacing-wait",
                        PRODUCER, options, Status(state), (scheduled,), data)))
            dispatched = time.monotonic()
            dispatch_data = {"dispatch_job_offset_seconds": max(0.0, dispatched - context.budget.started_monotonic),
                             "dispatched_at_utc": datetime.fromtimestamp(time.time(), timezone.utc).isoformat()}
            def mark_dispatched():
                pace.last_dispatch = dispatched
                request_data.update(dispatch_data)
            context.budget.commit(request_data["estimated_cost_usd"])
            try:
                response = self.transport(request)
            except (TransportUnavailable, httpx.ConnectError, httpx.ConnectTimeout):
                context.budget.refund(request_data["estimated_cost_usd"])
                raise
            except BaseException:
                mark_dispatched()
                raise
            mark_dispatched()
            learned = pace.observe(response.status, _response_headers(response.headers), options,
                                   monotonic=time.monotonic(), wall=time.time(), retained=not withheld(response))
            return response, learned

    def request(self, route, audio, extension, context):
        raise NotImplementedError

    def native(self, candidate, raw, chunk, request_data, context=None):
        native = _native(raw, chunk, request_data)
        mode = context.speakers if context else None
        observed = speakers(candidate, raw, request_data, mode=mode, identity={})
        if observed:
            request_data["speakers"] = observed
        for item in native:
            speaker_label(item, item.get("speaker"), chunk, enabled=observed["exposed"] if observed else bool(mode))
        return native

    def infer(self, route, context, fallback_reason):
        from .stage_tools import json_object

        planned, adaptations = transport_plan(route, context)
        context.budget.pacing_chunks += len(planned.plan.chunks)
        rows = [{"record": "audio", "sample_rate": planned.plan.sample_rate}]
        refs = [context.route_ref, context.price_ref, planned.record]
        requests = []
        status, unavailable, problems = Processing.SUCCEEDED, None, []
        started_at = time.time()
        candidate = _candidate(route, context)
        pinned_view = context.policy.catalog_view if candidate.explicit_only else None
        for index, (chunk, adaptation) in enumerate(zip(planned.plan.chunks, adaptations)):
            context.progress("chunk", route=route.id, chunk=index + 1, chunks=len(planned.plan.chunks))
            request_estimate, price_ref, problem = _admit_price(
                route, context, chunk, refs, first_chunk=index == 0, pinned_view=pinned_view)
            if problem is not None:
                status = Processing.UNAVAILABLE
                if not any(row.get("status") == "complete" for row in rows):
                    unavailable = problem
                else:
                    problems.append(problem)
                break
            audio = read_bytes(context.work / f"transport-{adaptation['audio_sha256']}.{adaptation['format']}")
            if str(Sha256.of(audio)) != adaptation["audio_sha256"] or len(audio) != adaptation["bytes"]:
                raise invalid("transport", "Upload bytes differ from the transport plan")
            request = self.request(route, audio, adaptation["format"], context)
            if context.request_retention == "full":
                request_ref = published(context.writer.add_bytes(request.body, extension="bin",
                                                                role="http-request-body"), "http-request")
            else:
                from .request_payload import recipe
                request_recipe = recipe(request.body, request.content_type, plan=planned.record.path,
                                        chunk_id=chunk.id, audio=audio)
                request_ref = published(context.writer.add_bytes(json_bytes(request_recipe), extension="json",
                                                                role="http-request-recipe"), "http-request")
            refs.append(request_ref)
            raw, response_ref, child, sent = None, None, None, False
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
                nonlocal raw, response_ref, unavailable, sent, retryable, headers, withheld_cost
                sent = False
                try:
                    response, learned = self.paced_transport(route, request, context, request_data, refs)
                    sent = True
                    # Decisions read the headers in memory; a withheld response records none of them.
                    headers = _response_headers(response.headers)
                    request_data["response_headers"] = {} if withheld(response) else headers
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
                    context.writer.manifest = replace(context.writer.manifest, gaps=(*context.writer.manifest.gaps,
                        Gap(f"files/response-withheld-{attempt.id}.bin",
                            withheld_problem(response, attempt_id=str(attempt.id), route=route.id))))
                else:
                    response_ref = published(context.writer.add_bytes(body, extension="bin", role="http-response-body"), "http-response")
                    refs.append(response_ref)
                    request_data.update(http_status=response.status, response=response_ref.to_dict(),
                                        response_bytes=len(body), response_truncated=truncated,
                                        response_interrupted=response.interrupted)
                kept = (response_ref,) if response_ref else ()
                if truncated or response.interrupted:
                    gap = f"files/response-tail-{attempt.id}.bin"
                    context.writer.manifest = replace(context.writer.manifest, gaps=(*context.writer.manifest.gaps,
                        Gap(gap, Problem.make(ErrorCode.INVALID_REQUEST, "HTTP response body is incomplete",
                            arguments={"attempt_id": str(attempt.id), "operation": "job status"}))))
                if response.interrupted:
                    request_data["billing"] = "indeterminate"
                    raise httpx.ReadError("HTTP response interrupted")
                # Every decision is taken from the whole response, withheld or not.
                whole = parsed(response)
                decided = computed(response, route.backend, wall=time.time())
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
                                 or edge_retryable(response.status, treatment, route.backend))
                    if route.backend == "openrouter":
                        request_data["timing"] = observation(candidate, {}, identity={}, reason=f"http-{response.status}",
                                                             options=request_data["provider_options"]).to_dict()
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
                    native = self.native(candidate, raw, chunk, request_data, context)
                except (ProviderFailure, TypeError, ValueError, KeyError) as exc:
                    problem = exc.problem if isinstance(exc, ProviderFailure) else Problem.make(
                        ErrorCode.INVALID_REQUEST, "Cloud response is invalid", arguments={"route": route.id})
                    return AttemptOutcome(Status(Processing.FAILED), (response_ref,), (problem,))
                rows.extend({"record": "segment", "chunk": {"id": chunk.id}, "native": n} for n in native)
                return AttemptOutcome(Status(Processing.SUCCEEDED), (response_ref,))

            request_data = {"requested_model": route.model,
                            "provider_options": (json_object(request.body, "request").get("provider", {}).get("options", {})
                                                 if route.backend == "openrouter" else {}),
                            "interval": chunk.to_dict(),
                            "payload_sha256": str(Sha256.of(request.body)), "request": request_ref.to_dict(),
                            "request_retention": context.request_retention}
            rows.append({"record": "chunk-start", "chunk": {"id": chunk.id}, "bounds": chunk.worker_chunk(),
                "sample_start": round(chunk.input_start * planned.plan.sample_rate),
                "sample_end": round(chunk.input_end * planned.plan.sample_rate)})
            base_request_data = dict(request_data)
            waited = 0.0
            for number in range(1, max(options["retry_max_attempts"], options["retry_rate_limit_max_attempts"]) + 1):
                if number > 1 and pinned_view is None:
                    request_estimate, price_ref, problem = _admit_price(
                        route, context, chunk, refs, first_chunk=False, pinned_view=None)
                    if problem is not None:
                        status = Processing.UNAVAILABLE
                        if not any(row.get("status") == "complete" for row in rows):
                            unavailable = problem
                        else:
                            problems.append(problem)
                        break
                raw, response_ref, child, sent, retryable = None, None, None, False, False
                headers, withheld_cost = {}, None
                attempt_problems = ()
                cost_index = None
                request_data = {**base_request_data, "route": route.id, "attempt_number": number,
                                "estimated_cost_usd": request_estimate,
                                "retry_policy": options, "dispatch_job_offset_seconds": None, "dispatched_at_utc": None}
                try:
                    child = context.store.dispatch(context.attempt.job_id, route=route.id,
                        request={**request.snapshot(request_ref), "attempt_number": number, "plan_id": str(planned.plan.id), "chunk": chunk.to_dict()},
                        parent_id=context.attempt.id, authority=context.authority, executor=execute)
                    status = child.outcome.status.processing
                    attempt_problems = child.outcome.problems
                except KeyboardInterrupt:
                    status = Processing.CANCELLED
                except ProviderFailure as exc:
                    status = Processing.UNAVAILABLE if exc.problem.code is ErrorCode.AUTHORITY_MISSING else Processing.FAILED
                    attempt_problems = (exc.problem,)
                if raw is not None:
                    request_data.update(reported_model=raw.get("model"), reported_provider=raw.get("provider"), usage=raw.get("usage"),
                                        provider_reported_cost_usd=_reported_cost(raw), language=raw.get("language"))
                if sent:
                    actual = _reported_cost(raw) if raw is not None else withheld_cost
                    cost_index = len(context.budget.reported_costs)
                    context.budget.reported_costs.append(actual)
                    context.budget.observe(request_estimate, actual)
                if child:
                    request_data.update(attempt_id=str(child.id), attempt_state=child.state.value,
                                        request_sha256=str(child.request_sha256),
                                        authority=child.grant.authority if child.grant else None)
                else:
                    matches = [a for a in context.store.job_status(context.attempt.job_id).attempts
                               if a.parent_id == context.attempt.id and a.request.get("payload_sha256") == request_data["payload_sha256"]]
                    request_data.update(attempt_id=str(matches[-1].id) if matches else None,
                        attempt_state=matches[-1].state.value if matches else None,
                        request_sha256=str(matches[-1].request_sha256) if matches else None,
                        authority=matches[-1].grant.authority if matches and matches[-1].grant else None)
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
                    elif context.budget.exceeds(request_estimate, context.policy.max_cost_usd):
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
                    wait_ref = record(context.writer, EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "cloud-retry-wait",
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
                request_evidence = record(context.writer, EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "cloud-request", PRODUCER,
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
        native_ref = published(context.writer.add_bytes(b"".join(json_bytes(row) for row in rows),
            extension="jsonl", role="engine-output"), "engine-output")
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
        evidence = record(context.writer, EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "inference", PRODUCER,
            {}, Status(status), tuple(dict.fromkeys((*refs, *context.budget.references))), data))
        return EngineResult(planned, evidence, tuple(rows), status, unavailable, tuple(problems))


class OpenAIEngine(CloudEngine):
    def request(self, route, audio, extension, context):
        capabilities = _candidate(route, context).capabilities
        kind = "diarized" if context.speakers and capabilities.diarization else (
            "verbose_segment" if context.timing == "segment" else "verbose_word"
        ) if capabilities.timestamps else "json"
        return _multipart(route.model, kind, audio, extension, languages=context.languages,
                          prompt=context.prompt, keywords=context.keywords)


class OpenRouterEngine(CloudEngine):
    def native(self, candidate, raw, chunk, request_data, context=None):
        identity = ({"model": request_data.get("reported_model"), "provider": request_data.get("reported_provider")}
                    if request_data.get("identity_source") == "generation-lookup" else {})
        native, timing = normalize(candidate, raw, chunk, identity=identity, options=request_data.get("provider_options"))
        observed = speakers(candidate, raw, request_data, mode=context.speakers if context else None, identity=identity)
        options = context.policy.cloud_text if context else default_options()
        native, assembly = assemble(raw, chunk, native, timing, options,
                                    diarization=bool(observed and observed["exposed"]))
        request_data["text_assembly"] = assembly
        request_data["timing"] = timing.to_dict()
        if observed:
            request_data["speakers"] = observed
        return native

    def request(self, route, audio, extension, context):
        payload = {"model": route.model, "input_audio": {
            "data": base64.b64encode(audio).decode("ascii"), "format": extension}, "temperature": 0}
        if context.languages:
            payload["language"] = context.languages[0]
        payload.update(structured_request(_candidate(route, context), speakers=context.speakers,
                                          mai_diarization=context.policy.mai_diarization))
        return HTTPRequest("openrouter", OPENROUTER_ENDPOINT, "application/json", json_bytes(payload))


def continue_rate_limited(route, result, context, candidates, transport, on_fallback):
    """Retain completed chunks and retry only remaining cores on eligible cloud routes."""
    def inference_data(current):
        return EvidenceRecord.from_bytes(read_bytes(context.writer.directory / current.evidence.path)).data

    def exhausted(current):
        data = inference_data(current)
        requests = data.get("requests", ())
        last = requests[-1] if requests else {}
        dispatched = requests[-2] if last.get("pacing_refusal") and len(requests) > 1 else last
        eligible_pacing = last.get("pacing_refusal") and last.get("pacing", {}).get("rate_limit_eligible", False)
        eligible_dispatch = (dispatched.get("http_status") == 429 and dispatched.get("billing") == "documented-unbilled"
                             or edge_retryable(dispatched.get("http_status"), dispatched.get("billing"), data.get("backend")))
        return (current.status in (Processing.FAILED, Processing.UNAVAILABLE)
                and (eligible_dispatch or eligible_pacing) and not last.get("retry_scheduled"))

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
        plan_ref = record(context.writer, EvidenceRecord(plan.id, "cloud-continuation-plan", PRODUCER,
            plan.options, Status(Processing.SUCCEEDED), plan.references, {"plan": plan.to_dict()}))
        seconds = sum(c.input_end - c.input_start for c in remaining)
        next_route = replace(next_route, cost=replace(next_route.cost, duration_seconds=seconds,
            estimated_usd=estimate_usd(seconds, next_route.cost.usd_per_minute)))
        failure = result.problems[-1] if result.problems else result.unavailable
        on_fallback(route, next_route, failure, price_ref)
        next_context = replace(context, planned=PlannedAudio(plan, plan_ref), price_ref=price_ref)
        engine = (OpenAIEngine if next_route.backend == "openai" else OpenRouterEngine)(transport)
        try:
            result = engine.infer(next_route, next_context, failure)
        except ProviderFailure as exc:
            refusal = record(context.writer, EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "cloud-continuation-refusal",
                PRODUCER, {"route": next_route.id}, Status(Processing.FAILED), (plan_ref, price_ref),
                {"problem": exc.problem.to_dict()}))
            result = EngineResult(next_context.planned, refusal, ({"record": "audio", "sample_rate": plan.sample_rate},),
                                  Processing.FAILED, problems=(exc.problem,))
        route = next_route
        history.append((route, result))
        price_refusal = (result.unavailable is not None and result.unavailable.code in
                         (ErrorCode.COST_CEILING_EXCEEDED, ErrorCode.COST_UNVERIFIABLE)
                         and not inference_data(result).get("requests"))
        if not exhausted(result) and not price_refusal:
            break
    chunk_routes.update({r["chunk"]["id"]: route.id for r in result.rows if r.get("chunk")})
    chunks = (*completed_chunks, *(replace(c, parent_id=None) for c in result.planned.plan.chunks))
    references = tuple(dict.fromkeys(ref for _, item in history for ref in (item.planned.record, item.evidence)))
    plan = replace(result.planned.plan, id=OpaqueId.mint(IdKind.PLAN), producer=PRODUCER,
        chunks=chunks, parents=(), references=references,
        options={**context.planned.plan.options, "chunk_routes": chunk_routes,
                 "source_plan_id": str(context.planned.plan.id)})
    plan_ref = record(context.writer, EvidenceRecord(plan.id, "cloud-continuation-plan", PRODUCER,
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
    evidence = record(context.writer, EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "cloud-continuation", PRODUCER,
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
         "problems": [p.to_dict() for p in problems]}))
    return EngineResult(PlannedAudio(plan, plan_ref), evidence, rows, state, problems=problems, chunk_routes=chunk_routes)
