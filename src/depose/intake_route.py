"""Desktop dictation route selection and the routing constraint carried by a take."""
from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from dataclasses import asdict, dataclass
from pathlib import Path

from . import _durability, settings, xdg
from .adapters.local import supports_model_residency
from .domain import ProviderFailure, json_bytes
from .intake_client import IntakeError
from .private_state import private_directory
from .request import RETENTION

_OVERRIDE = "dictation-route.json"
_CONFIG_ERRORS = (ProviderFailure, OSError, ValueError, TypeError)
_CLOUD_CREDENTIAL_ISSUES = frozenset({"credential-unavailable", "credential-rejected", "credential-store-locked"})


@dataclass(frozen=True)
class RouteSnapshot:
    setup: str
    route_kind: str
    network_eligible: bool
    pinned_route: str | None
    profile: str | None
    compute_type: str | None
    zdr: bool
    policy_sha256: str
    version: int = 1
    model_override: bool = False

    @property
    def selector(self):
        return self.pinned_route if self.model_override else self.setup

    def wire(self):
        data = asdict(self)
        if not self.model_override:
            del data["model_override"]
        return data

    @classmethod
    def parse(cls, data):
        if not isinstance(data, dict):
            raise ValueError("invalid dictation route")
        snapshot = cls(**data)
        if (type(snapshot.version) is not int or snapshot.version != 1
                or type(snapshot.model_override) is not bool
                or (snapshot.model_override and (snapshot.setup != "dictation" or not snapshot.pinned_route))
                or not _setup_name(snapshot.setup)
                or snapshot.route_kind not in ("local", "cloud")
                or type(snapshot.network_eligible) is not bool
                or snapshot.network_eligible != (snapshot.route_kind == "cloud")
                or snapshot.zdr is not True
                or snapshot.profile not in (None, "cpu", "cuda")
                or not _optional_token(snapshot.compute_type) or not _optional_token(snapshot.pinned_route)
                or not isinstance(snapshot.policy_sha256, str)
                or not re.fullmatch("[0-9a-f]{64}", snapshot.policy_sha256)):
            raise ValueError("invalid dictation route")
        return snapshot


def _optional_token(value):
    return value is None or (isinstance(value, str) and 0 < len(value) <= 256
                             and all(char.isascii() and char.isprintable() for char in value))


def _setup_name(value):
    return isinstance(value, str) and bool(value) and settings.shown_name(value) == value


def file_models():
    """Published file routes eligible for explicit native selection, before machine checks."""
    from . import catalog
    from .local.families import profiles

    choices = {f"{row.backend}:{row.model}": row.label for row in catalog.cloud_candidates()
               if row.zdr is True and not row.shutdown}
    for row in catalog.LOCAL_CANDIDATES:
        for profile in profiles(row.engine):
            choices[f"local:{row.engine}:{profile}:{row.model}"] = f"{row.label} · {profile.upper()}"
    return choices


def _resolved(configured, name, source, *, dictionary):
    from . import setups
    from .adapters.cloud import CLOUD
    from .adapters.local import LOCAL
    from .dictation import resolve
    from .surface import named_route
    from .live import MODELS

    explicit = isinstance(name, str) and ":" in name and name in file_models()
    if not explicit and (not _setup_name(name) or name not in setups.names(configured)):
        raise IntakeError("The selected dictation setup is missing")
    live = not explicit and configured.setups.get(name, {}).get("routing.model") in {f"openrouter:{m}" for m in MODELS}
    cap = configured.service_limits.get("request_usd")
    request, policy, _ = resolve({"model": name}, cap, source=source, configured=configured,
                                 resolve_dictionary=dictionary, live=live)
    if request[RETENTION] == "none":
        raise IntakeError("Native capture requires a recoverable recording")
    engine, _, profile = named_route(request)
    backend = request["routing.backend"]
    if engine not in (None, *LOCAL, *CLOUD) or backend not in ("auto", "local", *CLOUD):
        raise IntakeError("The selected setup is not a native dictation route")
    if live:
        from .request import TABLE
        languages = request["hints.languages"]
        if (backend not in ("auto", "openrouter") or request["hints.prompt"] or request["hints.keywords"]
                or request["hints.dictionary_terms"] or len(languages) > 1
                or any(not re.fullmatch("[a-z]{2,3}", lang) for lang in languages)
                or any(request[key] != field.default for key, field in TABLE.items() if key.startswith("features."))):
            raise IntakeError("Live Scribe accepts only plain text and one optional language code")
    disabled = request["routing.offline"] or not request["routing.cloud"]
    local = engine in LOCAL or engine is None and (
        backend == "local" or disabled or backend == "auto" and policy.prefer == "local")
    if local:
        policy = policy.with_values({"routing.offline": True, "routing.cloud": False, "routing.fallback": False,
                                     "routing.backend": "local", "routing.prefer": "local"})
        request = policy.request
    elif disabled:
        raise IntakeError("The selected setup forbids its network route")
    routing = request.document()["routing"]
    # Routing values and ceilings determine which models can receive the recording.
    # Prompts, dictionary terms, credentials and paths never enter the snapshot.
    digest = hashlib.sha256(json_bytes({
        "routing": {key: value for key, value in routing.items() if key != "fixture_sha256"},
        "cloud_routes": list(policy.cloud_route_order), "request_limit": policy.max_cost_usd,
        "price_max_age": policy.price_max_age_days,
    })).hexdigest()
    if explicit:
        if request["routing.model"] != name:
            raise IntakeError("The selected model could not be pinned")
        name = "dictation"
    snapshot = RouteSnapshot(name, "local" if local else "cloud", not local,
                             request["routing.model"], profile, request["routing.compute_type"],
                             policy.require_zdr, digest, model_override=explicit)
    seconds = configured.warm_seconds.get(name) if local and supports_model_residency(engine) else 0
    return snapshot, request, policy, seconds


def resolve_snapshot(snapshot, source):
    try:
        actual, request, policy, seconds = _resolved(settings.read(), snapshot.selector, source, dictionary=True)
    except _CONFIG_ERRORS as exc:
        raise IntakeError("The take's dictation setup cannot be resolved") from exc
    if actual != snapshot:
        raise IntakeError("The take's dictation route changed before transcription")
    return request, policy, seconds


class Routes:
    def __init__(self, root=None, *, config=None):
        self.root = Path(root) if root is not None else xdg.root("STATE")
        self.config = config

    def _override(self):
        try:
            with private_directory(self.root) as directory:
                with os.fdopen(_durability.open_regular(directory, _OVERRIDE), "rb") as stream:
                    info = os.fstat(stream.fileno())
                    if stat.S_IMODE(info.st_mode) != 0o600 or info.st_uid != os.getuid() or info.st_size > 1024:
                        raise ValueError("invalid dictation route file")
                    data = json.load(stream)
        except FileNotFoundError:
            return None
        except _CONFIG_ERRORS as exc:
            raise IntakeError("The native dictation override is unreadable or invalid") from exc
        if (isinstance(data, dict) and data.keys() == {"model"} and isinstance(data["model"], str)
                and data["model"] in file_models()):
            return data["model"]
        if not isinstance(data, dict) or data.keys() != {"setup"} or not _setup_name(data["setup"]):
            raise IntakeError("The native dictation override is unreadable or invalid")
        return data["setup"]

    def _resolve(self, setup):
        try:
            configured = settings.read(self.config)
            snapshot, *_ = _resolved(configured, setup, "-", dictionary=False)
        except _CONFIG_ERRORS as exc:
            raise IntakeError("Check the selected dictation setup") from exc
        return snapshot, configured.keep_dictation_history

    def live_policy(self, snapshot):
        from .live import LiveError, live_model

        try:
            configured = settings.read(self.config)
            actual, request, policy, _ = _resolved(configured, snapshot.setup, "-", dictionary=True)
        except (*_CONFIG_ERRORS, IntakeError) as exc:
            raise LiveError("settings") from exc
        if actual != snapshot or not live_model(actual) or not actual.zdr:
            raise LiveError("settings")
        return request, policy.max_cost_usd, configured.service_limits.get("daily_usd")

    def current(self):
        return self._resolve(self._override() or "dictation")

    def fast(self):
        """Resolve a single local take without modifying the persistent override."""
        snapshot, keep = self._resolve("fast")
        if snapshot.network_eligible or snapshot.pinned_route is None:
            raise IntakeError("Fast dictation requires a pinned local setup")
        return snapshot, keep

    def model_choices(self, take=None):
        """Observe native file routes through the same eligibility checks as model list."""
        from .provider import ProviderBounds, provider_list

        configured = settings.read(self.config)
        _, _, policy, _ = _resolved(configured, "dictation", "-", dictionary=False)
        labels = file_models()
        choices = []
        cursor = None
        while True:
            result = provider_list(policy, bounds=ProviderBounds(100, cursor))
            if not result.data:
                raise IntakeError("Unable to check the model inventory.")
            for row in result.data["routes"]:
                name = row["id"]
                if not row["eligible"] or name not in labels:
                    continue
                try:
                    if take:
                        route = self.retry(take, name, accept_network=True)
                    else:
                        route, *_ = _resolved(configured, name, "-", dictionary=False)
                except (*_CONFIG_ERRORS, IntakeError):
                    continue
                choices.append((route, labels[name]))
            cursor = result.data["next_cursor"]
            if cursor is None:
                return choices

    def auto_preload(self, snapshot):
        from .surface import route_selector

        if snapshot.network_eligible or snapshot.pinned_route is None:
            return False
        try:
            engine, _, _ = route_selector(snapshot.pinned_route)
            configured = settings.read(self.config)
        except _CONFIG_ERRORS:
            return False
        return (supports_model_residency(engine)
                and configured.preload_on_start.get(snapshot.setup, True)
                and configured.warm_seconds.get(snapshot.setup) != 0)

    def show(self):
        setup = None
        try:
            setup = self._override()
            snapshot, _ = self._resolve(setup or "dictation")
        except IntakeError as exc:
            return {"setup": setup, "route_kind": None, "network_eligible": None, "source": "override"
                    if setup is not None else None, "drift": True, "issue": str(exc)}
        return {"setup": snapshot.setup, "route_kind": snapshot.route_kind,
                "network_eligible": snapshot.network_eligible, "pinned_route": snapshot.pinned_route,
                "source": "override" if setup is not None else "config", "drift": False}

    def set(self, setup, *, expected=None):
        snapshot, _ = self._resolve(setup)
        if expected is not None and snapshot != expected:
            raise IntakeError("Settings changed. Choose the model again.")
        key = "model" if snapshot.model_override else "setup"
        with private_directory(self.root, create=True) as directory:
            _durability.replace_bytes_at(directory, _OVERRIDE, json_bytes({key: setup}))
        return self.show()

    def reset(self):
        try:
            with private_directory(self.root) as directory:
                os.unlink(_OVERRIDE, dir_fd=directory)
                os.fsync(directory)
        except FileNotFoundError:
            pass
        return self.show()

    def retry(self, take, setup=None, *, accept_network=False):
        prior = take.routing
        selected = setup if setup is not None else (prior.selector if prior else self._override() or "dictation")
        snapshot, _ = self._resolve(selected)
        from .live import live_model
        if live_model(snapshot):
            raise IntakeError("A saved recording needs a file transcription setup. Use retry --setup NAME")
        if prior is not None and snapshot.network_eligible != prior.network_eligible:
            raise IntakeError("Retry requires the take's original local or network route class")
        known_network = take.exposed and take.issue != "metadata-unavailable" or take.issue in _CLOUD_CREDENTIAL_ISSUES
        if prior is None and snapshot.network_eligible and not (known_network or accept_network):
            raise IntakeError("Confirm a network retry for this older take with --accept-network-upload")
        return snapshot
