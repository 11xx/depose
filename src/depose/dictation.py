"""Socket-activated dictation and explicit replay through the transcription engine."""
from __future__ import annotations

import io
import ipaddress
import os
import re
import select
import signal
import socket
import sys
from contextlib import ExitStack, nullcontext
from http.server import HTTPServer
from pathlib import Path

from . import _durability, catalog, engine, settings, setups
from .adapters.cloud import CLOUD
from .catalog.presets import DICTATION_ROUTES
from .cloud import HTTPTransport, inference_transport
from .dictation_http import Handler
from .dictation_metadata import MetadataWorker
from .dictation_state import DailyExposure, Recovery, _private
from .native_timing import measuring
from .domain import ErrorCode, Problem, ProviderFailure
from .local.launch import WarmWorker
from .provider import ProviderPolicy
from .request import EVIDENCE_OPTIONS, RETENTION, refusal
from .surface import route_selector

_TOKEN = re.compile(rb"[A-Za-z0-9._~+/=-]{32,256}")


def resolve(form, ceiling, *, source="-", configured=None, resolve_dictionary=True, live=False):
    configured = settings.read() if configured is None else configured
    model = form.get("model", "dictation")
    setup = model if model in setups.names(configured) else "dictation"
    fields = configured.values | setups.BUILT_IN.get(setup, {}) | configured.setups.get(setup, {})
    setup_fields = setups.BUILT_IN.get(setup, {}) | configured.setups.get(setup, {})
    retention = form.get("retention", fields.get(RETENTION))
    pinned = model if model != setup else fields.get("routing.model")
    if live:
        from .live import MODELS

        if pinned not in {f"openrouter:{m}" for m in MODELS} or setup_fields.get("routing.model") != pinned:
            raise refusal("model", "Live dictation needs an explicit live setup")
        if not configured.live_zdr_workspace and configured.live_zdr_endpoint != pinned:
            raise refusal("model", "Live dictation requires a matching ZDR endpoint or workspace policy")
    elif pinned:
        backend, name, _ = route_selector(pinned)
        if backend in CLOUD:
            row = catalog.read_view().candidate(backend, name)
            if row is None or row.zdr is not True:
                raise refusal("model", "Cloud dictation requires a ZDR-qualified route")
    caps = [limit for limit in (ceiling, setup_fields.get("cloud.max_cost_usd")) if limit is not None]
    if live and configured.values.get("cloud.max_cost_usd") is not None:
        caps.append(configured.values["cloud.max_cost_usd"])
    max_cost = min(caps) if caps else None
    backend = fields.get("routing.backend", "auto") if model == setup else "auto"
    overrides = {
        **EVIDENCE_OPTIONS,
        "source.location": source, "source.info_json": None, "source.observations": None,
        "source.cookies_from_browser": None, "source.observations_sha256": None,
        "routing.model": pinned, "routing.also": (), "routing.for": None,
        "routing.prefer": "local" if backend == "local" else fields.get("routing.prefer", "cloud"),
        "routing.fallback": False, "routing.zdr": True,
        "routing.backend": backend,
        "routing.profile": fields.get("routing.profile") if model == setup else None,
        "routing.compute_type": fields.get("routing.compute_type") if model == setup else None,
        "layers": (), "readings": None, "custody.retain_source": False, "custody.hold_only": False,
        "cloud.max_cost_usd": max_cost, "cloud.mai_diarization": False,
        RETENTION: "none" if retention == "none" else "receipt",
    }
    if "prompt" in form:
        overrides["hints.prompt"] = form["prompt"]
    if "language" in form:
        overrides["hints.languages"] = (form["language"],) if form["language"] else ()
    if setup != "notes":
        overrides["regions.mode"] = "off"
        overrides["regions.requires_regions"] = False
    request = setups.resolve(setup=setup, call=overrides, settings=configured, resolve_dictionary=resolve_dictionary)
    order = DICTATION_ROUTES if not pinned and request["routing.setup_order"] == "protected" else ()
    return request, ProviderPolicy(request, cloud_route_order=order), configured.warm_seconds.get(setup, 0)


def _failure(code):
    if code in (ErrorCode.COST_UNVERIFIABLE, ErrorCode.COST_CEILING_EXCEEDED):
        return 402
    if code in (ErrorCode.INVALID_REQUEST, ErrorCode.ROUTE_EXHAUSTED):
        return 422
    if code is ErrorCode.STORAGE_FAILURE:
        return 503
    return 502


class DictationEngine:
    """Shared execution policy for dictation surfaces."""

    def __init__(self, *, request_usd=None, daily_usd=None, transport):
        self.request_usd = request_usd
        self.exposure = DailyExposure(daily_usd)
        self.transport = transport
        self.metadata = MetadataWorker(transport)
        self.warm = None
        self.warm_setup = None

    def close(self):
        self.metadata.close()
        self.close_warm()

    def close_warm(self):
        if self.warm is not None:
            self.warm.close()
        self.warm = self.warm_setup = None

    def warm_worker(self, request, seconds):
        setup = (request.setup, request["routing.model"], seconds)
        if self.warm_setup != setup:
            self.close_warm()
        if seconds == 0 or request[RETENTION] == "none" or not request["routing.model"]:
            self.close_warm()
            return None
        if self.warm is None:
            self.warm, self.warm_setup = WarmWorker(seconds), setup
        return self.warm

    def run(self, request, policy, *, surface, mark_exposed=None, **seams):
        def guard(estimate):
            if request[RETENTION] == "none":
                if self.exposure.ceiling is not None:
                    # A cloud response can report a charge despite a zero quote. A write-free request
                    # cannot reserve or record that possible exposure.
                    raise ProviderFailure(Problem.make(ErrorCode.COST_UNVERIFIABLE,
                                                       "Cloud dispatch cannot be accounted for with retention none"))
                settle = None
            else:
                with measuring("reserve_ms"):
                    settle = self.exposure.reserve(estimate)
            if mark_exposed is not None:
                try:
                    mark_exposed()
                except Exception:
                    if settle is not None:
                        settle(0, unsent=True)
                    raise ProviderFailure(Problem.make(ErrorCode.COST_UNVERIFIABLE,
                        "Possible cloud exposure could not be recorded", field="source.exposure")) from None
            return settle

        outcome = engine.execute(request, policy=policy, surface=surface, http_transport=self.transport,
                                 dispatch_guard=guard, background=None if surface == "replay" else self.metadata,
                                 **seams)
        result = engine.result(surface, outcome)
        if self.warm is not None and any(problem.code in (ErrorCode.MODEL_NOT_VERIFIED, ErrorCode.ENGINE_NOT_INSTALLED)
                                      for problem in result.problems):
            self.close_warm()
        return result


class Dictation(DictationEngine):
    def __init__(self, *, request_usd=None, daily_usd=None, transport, recovery=None):
        super().__init__(request_usd=request_usd, daily_usd=daily_usd, transport=transport)
        self.recovery = recovery or Recovery()

    def execute(self, request, policy, audio, recording, *, surface, worker=None, pcm_facts=None):
        return self.run(request, policy, surface=surface, mark_exposed=recording.mark_exposed if recording else None,
                        audio=io.BytesIO(audio), worker=worker, pcm_facts=pcm_facts)

    def transcribe(self, form, audio, reply, *, secret, pcm_facts=None):
        try:
            if any(secret in field for field in form.values()):
                raise ValueError("Local bearer in request fields")
            request, policy, warm_seconds = resolve(form, self.request_usd)
        except (ValueError, ProviderFailure, TypeError):
            reply(422, {"error": "Invalid dictation options"})
            return
        retained = self.recovery.publish(form, audio) if request[RETENTION] == "receipt" else nullcontext()
        with ExitStack() as stack:
            try:
                recording = stack.enter_context(retained)
            except (OSError, ValueError):
                reply(503, {"error": "Recovery storage is unavailable"})
                return
            try:
                worker = self.warm_worker(request, warm_seconds)
                result = self.execute(request, policy, audio, recording, surface="serve", worker=worker,
                                      pcm_facts=pcm_facts)
                code = result.problems[0].code if result.problems else ErrorCode.ROUTE_EXHAUSTED
                if result.status == "succeeded":
                    text = result.text or ""
                    if secret not in text:
                        reply(200, {"text": text})
                        if recording:
                            recording.delivered()
                        return
                    code = ErrorCode.ROUTE_EXHAUSTED
            except (ValueError, TypeError, ProviderFailure):
                code = ErrorCode.STORAGE_FAILURE
            error = {"error": code.value}
            if recording:
                error["recovery_id"] = recording.identifier
            reply(_failure(code), error)


class Server(HTTPServer):
    def __init__(self, listener, token, service):
        super().__init__(listener.getsockname(), Handler, bind_and_activate=False)
        self.socket.close()
        self.socket = listener
        self.token = token
        self.service = service

    def transcribe(self, form, audio, reply, pcm_facts):
        self.service.transcribe(form, audio, reply, secret=self.token.decode("ascii"), pcm_facts=pcm_facts)

    def handle_error(self, request, client_address):
        # Tracebacks and upstream errors may contain media, request fields or credentials.
        pass


def listen_fd(fd):
    listener = socket.socket(fileno=fd)
    try:
        if (listener.family not in (socket.AF_INET, socket.AF_INET6)
                or listener.type != socket.SOCK_STREAM
                or not listener.getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN)
                or not ipaddress.ip_address(listener.getsockname()[0]).is_loopback):
            raise ValueError("Expected a loopback TCP listening socket")
        os.set_inheritable(fd, False)
        listener.setblocking(True)
        return listener
    except BaseException:
        listener.close()
        raise


def activated_listener():
    pid, count = os.environ.pop("LISTEN_PID", ""), os.environ.pop("LISTEN_FDS", "")
    os.environ.pop("LISTEN_FDNAMES", None)
    if pid != str(os.getpid()) or count != "1":
        raise ValueError("Expected one systemd listening descriptor")
    return listen_fd(3)


def serve(listener, token, service, *, idle_seconds, stopping):
    try:
        with Server(listener, token, service) as server, inference_transport(service.transport, HTTPTransport):
            while not stopping():
                if select.select([server], [], [], idle_seconds)[0]:
                    server.handle_request()
                elif not service.metadata.pending:
                    break
    finally:
        service.close()


def _token_path():
    if directory := os.environ.get("CREDENTIALS_DIRECTORY"):
        return Path(directory) / "dictation-token"
    from .xdg import root

    return root("DATA") / "dictation-token"


def _read_token():
    path = _token_path()
    directory = _durability.open_directory(path.parent)
    try:
        with os.fdopen(_durability.open_regular(directory, path.name), "rb") as stream:
            _private(stream.fileno())
            token = stream.read(258).removesuffix(b"\n")
    finally:
        os.close(directory)
    if not _TOKEN.fullmatch(token):
        raise ValueError("Invalid local bearer")
    return token


def _service(recovery=None):
    return Dictation(**service_options(settings.read()), recovery=recovery)


def service_options(configured):
    limits = configured.service_limits
    return {"request_usd": limits.get("request_usd"), "daily_usd": limits.get("daily_usd"),
            "transport": HTTPTransport(trust_env=False)}


def serve_main(argv):
    from .commands import Parser, emit, respond
    from .result import Result

    parser = Parser(prog="depose serve", description="Socket-activated dictation")
    parser.add_argument("--idle-seconds", type=float, help="Exit after this many seconds without a request")
    parser.add_argument("--units", action="store_true", help="Print the directory containing the packaged user units")
    def arguments():
        args = parser.parse_args(argv)
        if args.units and args.idle_seconds is not None:
            parser.error("--idle-seconds applies only when serving")
        return args

    args = respond("serve", arguments)
    if not hasattr(args, "units"):
        return emit(args, False)
    if args.units:
        print(Path(__file__).with_name("systemd"))
        return 0

    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True
        raise KeyboardInterrupt

    try:
        idle_seconds = 30 if args.idle_seconds is None else args.idle_seconds
        if not 0 < idle_seconds <= 3600:
            raise ValueError("Invalid service limits")
        token = _read_token()
        service = respond("serve", _service)
        if isinstance(service, Result):
            return emit(service, False)
        previous = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
        try:
            serve(activated_listener(), token, service, idle_seconds=idle_seconds, stopping=lambda: stopping)
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
    except KeyboardInterrupt:
        return 0
    except (OSError, ValueError, ProviderFailure):
        print("depose serve: check socket activation, local bearer and service limits", file=sys.stderr)
        return 1
    return 0


def replay_main(argv):
    from .commands import Parser, emit, respond
    from .result import Result

    parser = Parser(prog="depose replay", description="List or replay undelivered dictation")
    parser.add_argument("id", nargs="?", help="Recovery identifier; omit to list recordings")
    parser.add_argument("--accept-possible-charge", action="store_true",
                        help="Replay even if an earlier attempt may already have incurred a charge")
    def arguments():
        args = parser.parse_args(argv)
        if args.id is None and args.accept_possible_charge:
            parser.error("--accept-possible-charge requires a recovery identifier")
        return args

    args = respond("replay", arguments)
    if not hasattr(args, "id"):
        return emit(args, False)
    recovery = Recovery()
    try:
        if args.id is None:
            for identifier in recovery.list():
                print(identifier)
            return 0
        service = respond("replay", lambda: _service(recovery))
        if isinstance(service, Result):
            return emit(service, False)
        with recovery.open(args.id) as recording:
            form, audio, exposed = recording.read()
            if exposed and not args.accept_possible_charge:
                print("depose replay: prior cloud exposure is possible; use --accept-possible-charge",
                      file=sys.stderr)
                return 1
            request, policy, _ = resolve(form, service.request_usd)
            result = service.execute(request, policy, audio, recording, surface="replay")
            if result.status != "succeeded":
                print("depose replay: transcription failed; recording retained", file=sys.stderr)
                return 1
            print(result.text or "", flush=True)
            recording.delivered()
    except (OSError, ValueError, TypeError, KeyError, ProviderFailure):
        print("depose replay: recovery could not complete", file=sys.stderr)
        return 1
    return 0
