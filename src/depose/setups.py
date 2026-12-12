"""Named setups: request fields under a name, built in or written in the settings file."""
from __future__ import annotations

from collections.abc import Mapping

from . import settings as settings_file
from .domain import Sha256, json_bytes
from .local.families import FAST_ROUTE
from .request import DICTIONARY_TERMS, EVIDENCE_OPTIONS, REGION_ENGINES, RETENTION, Request, TABLE, refusal

POLICY_SCHEMA = "depose-policy/1"

# A setup is request fields and nothing else. The settings file's `[setups.NAME]` is laid over
# the built-in setup of the same name, and may define a setup of its own.
BUILT_IN: dict[str, dict] = {
    "cli": {"routing.setup_order": "evidence"},
    "fast": {"routing.model": FAST_ROUTE, "routing.backend": "local", "routing.prefer": "local",
             "routing.offline": True, "routing.cloud": False, "routing.fallback": False,
             "routing.for": None, "routing.also": (), "routing.profile": "cuda", "routing.compute_type": "float16",
             RETENTION: "receipt", "audio.chunk_seconds": 28, "regions.mode": "off", "regions.requires_regions": False},
    "evidence": {"routing.setup_order": "evidence"},
    "notes": {"routing.setup_order": "protected", RETENTION: "receipt", "routing.zdr": True, "regions.mode": "observe"},
    "dictation": {"routing.setup_order": "protected", RETENTION: "receipt", "routing.prefer": "cloud", "routing.zdr": True, "routing.fallback": False,
                  "cloud.max_cost_usd": None, "regions.mode": "off", "regions.requires_regions": False},
}
SUMMARIES = {
    "cli": "What the bare command uses.",
    "fast": "Quick offline transcription with Parakeet v3 on CUDA, with a usage receipt.",
    "evidence": "A bundle for a program that reads evidence.",
    "notes": "The user's own speech, kept as notes.",
    "dictation": "The user's own speech, typed where the cursor is.",
}
DEFAULT = "cli"


def resolve(*, setup: str | None = None, call: Mapping | None = None, settings=None,
            resolve_dictionary: bool = True) -> Request:
    """The whole request: each layer of fields laid over the one before.

    The table's defaults, the settings file's top level, the built-in setup named, the settings
    file's `[setups.NAME]`, then the call.
    """
    settings = settings_file.read() if settings is None else settings
    layers = [settings.values]
    if setup is not None:
        if setup not in BUILT_IN and setup not in settings.setups:
            raise refusal("setup", f"setup: unknown setup {settings_file.shown_name(setup)}; "
                                   "`depose setup list` names them")
        layers += [BUILT_IN.get(setup, {}), settings.setups.get(setup, {})]
    layers.append(call or {})
    if setup == "fast":
        effective = {key: value for layer in layers for key, value in layer.items()}
        for key in ("routing.model", "routing.backend", "routing.offline", "routing.cloud", "routing.fallback"):
            if effective[key] != BUILT_IN["fast"][key]:
                raise refusal(key, "The fast setup requires its pinned offline local route")
    if any("routing.preset" in layer for layer in layers) or next(
            (layer["routing.sort"] for layer in reversed(layers) if "routing.sort" in layer), None) == "speed":
        layers.append({"routing.setup_order": None})
    retention = next((layer[RETENTION] for layer in reversed(layers) if RETENTION in layer), "evidence")
    if retention in ("none", "receipt"):
        layers[0] = {key: value for key, value in settings.values.items() if key not in EVIDENCE_OPTIONS}
    if any(layer.get(DICTIONARY_TERMS) for layer in layers):
        raise refusal(DICTIONARY_TERMS, "Personal terms are resolved from the dictionary and the named setup")
    allowed = settings.dictionary_recipients.get(setup, ()) if setup is not None else ()
    request = Request.over(*layers, setup=setup, dictionary_recipients=allowed)
    if resolve_dictionary and (request["source.location"] is not None or request["source.hold"] is not None):
        from .dictionary import resolve as personal_dictionary
        return personal_dictionary(request, allowed)
    return request


def policy_document(request: Request) -> dict:
    """Canonical source- and path-independent effective policy hashed into `policy_sha256`.

    Includes effective routing (with canonical use-case designation and `routing.setup_order`),
    offline/cloud/ZDR controls, spending and pricing ceilings, requested features, layers,
    readings, per-engine region policies, chunk width, caller hints, and a content-free
    digest of applicable dictionary rules and upload terms (or an explicit disabled marker).
    Excludes `source.*`, `output.*`, `state.*`, `evidence.*`, `custody.*`,
    `routing.fixture_sha256`, and realized runtime or route availability.
    """
    from . import catalog
    from .adapters import fixture
    from .dictionary import policy_fingerprint

    document = request.document()
    routing = {key: value for key, value in document["routing"].items() if key != "fixture_sha256"}
    if routing["for"] is not None:
        routing["for"] = catalog.presets.canonical_use_case(routing["for"])
    if routing["model"] == fixture.ROUTE:
        routing["backend"] = fixture.BACKEND
    hints = {
        "languages": document["hints"]["languages"],
        "keywords": document["hints"]["keywords"],
        "prompt": document["hints"]["prompt"],
    }
    return {
        "schema": POLICY_SCHEMA,
        "routing": routing,
        "layers": document["layers"],
        "readings": document["readings"],
        "features": document["features"],
        "regions": {engine: request.region_policy(engine) for engine in REGION_ENGINES},
        "audio": document["audio"],
        "cloud": document["cloud"],
        "local": document["local"],
        "hints": hints,
        "dictionary": policy_fingerprint(request),
    }


def policy_digest(request: Request) -> Sha256:
    """Deterministic versioned SHA-256 digest of the effective transcription policy."""
    return Sha256.of(json_bytes(policy_document(request)))


def names(settings=None) -> tuple[str, ...]:
    """Every setup a call can name: the built-in ones, then the settings file's own."""
    settings = settings_file.read() if settings is None else settings
    return (*BUILT_IN, *(name for name in settings.setups if name not in BUILT_IN))


def reference() -> str:
    """The built-in setups as the reference documentation prints them."""
    lines = ["| Setup | For | Sets |", "|---|---|---|"]
    for name, fields in BUILT_IN.items():
        sets = ", ".join(
            f"`{key} = {'unset' if value is None else str(value).lower() if TABLE[key].kind == 'boolean' else value}`"
            for key, value in fields.items()) or "nothing"
        lines.append(f"| `{name}` | {SUMMARIES[name]} | {sets} |")
    return "\n".join(lines) + "\n"
