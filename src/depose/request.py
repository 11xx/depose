"""The request: one table of fields, and everything that is read from it.

A request is every field of the table with a value. The table is the only declaration of a
field: a request document, the command-line flags, `--set KEY=VALUE`, the settings file, the
reference documentation and the request's digest are all derived from it.
"""
from __future__ import annotations

import argparse
import json
import sys
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from urllib.parse import urlparse

from .domain import ErrorCode, Problem, ProviderFailure, Sha256, json_bytes

SCHEMA = "ai-transcribe-request/1"
MODES = ("off", "optional", "prefer", "require")
REGION_ENGINES = ("faster-whisper", "cohere-transcribe", "cloud")
LAYERS = ("text", "segments", "words", "speakers", "confidence", "events", "language", "regions")
DICTIONARY_TERMS = "hints.dictionary_terms"
PLANNING_FIELDS = {"layers": (), "readings": None,
                   "source.hold": None,
                   "source.observations": None, "source.observations_sha256": None,
                   "routing.fixture_sha256": None, "routing.setup_order": None,
                   "state.jobs_dir": None, "hints.dictionary": True, DICTIONARY_TERMS: (),
                   "evidence.retained_audio": False}


def hold_spec(value):
    """Canonical immutable mediahold input `(root, subject, archive_id)`."""
    from .mediahold import parse_subject

    if isinstance(value, Mapping):
        if not {"root", "subject"} <= value.keys() <= {"root", "subject", "archive_id"}:
            raise ValueError("expected an object with root and subject (and optional archive_id)")
        root, subject_text, archive_id = value["root"], value["subject"], value.get("archive_id")
    elif isinstance(value, tuple) and len(value) in (2, 3):
        root, subject_text = value[0], value[1]
        archive_id = value[2] if len(value) == 3 else None
    else:
        raise ValueError("expected an object with root and subject (and optional archive_id)")
    if not isinstance(root, str) or not root.strip() or "\x00" in root:
        raise ValueError("hold root must be a nonempty path")
    parse_subject(subject_text)
    if archive_id is not None:
        if not isinstance(archive_id, str):
            raise ValueError("hold archive_id must be a canonical archive UUID")
        try:
            canonical = str(uuid.UUID(archive_id))
        except ValueError:
            canonical = None
        if canonical != archive_id:
            raise ValueError("hold archive_id must be a canonical archive UUID")
    return (root, subject_text, archive_id)


def layer_specs(value):
    """Canonical immutable layer specifications, shared by settings, documents and flags."""
    if isinstance(value, Mapping):
        items = value.items()
    elif isinstance(value, (tuple, list)):
        items = (item.partition("=")[::2] if isinstance(item, str) else item for item in value)
    else:
        raise ValueError("expected a layer table")
    specs = {}
    for name, spec in items:
        if name not in LAYERS or name in specs:
            raise ValueError("unknown or duplicate layer")
        if isinstance(spec, str):
            mode, separator, pin = spec.partition("@")
            if separator and not pin:
                raise ValueError("empty layer route pin")
            spec = (mode, pin or None)
        elif isinstance(spec, Mapping) and spec.keys() <= {"mode", "route"}:
            spec = (spec.get("mode", "require"), spec.get("route"))
        if not isinstance(spec, tuple) or len(spec) != 2:
            raise ValueError("expected a mode or an object with mode and route")
        mode, pin = spec
        if mode not in MODES[1:] or (pin is not None and not (isinstance(pin, str) and pin.strip())):
            raise ValueError("invalid layer mode or route")
        specs[name] = (mode, pin)
    return tuple(sorted(specs.items()))


@dataclass(frozen=True)
class Field:
    """One field of the request.

    `kind` is boolean, integer, number, text, choice or list (of text). A field whose default is
    None may be left unset. `flag` is the option that sets the field from a command line; a name
    without dashes is a positional argument, a boolean flag also has its `--no-` form, a list flag
    repeats, and `bare` is the value the flag means when it is given without one.
    """
    key: str
    kind: str
    default: object
    help: str
    choices: tuple[str, ...] = ()
    minimum: float | None = None
    maximum: float | None = None
    above: float | None = None
    flag: str | None = None
    bare: str | None = None

    @property
    def group(self) -> str:
        return self.key.split(".", 1)[0]

    @property
    def accepts(self) -> str:
        """The values the field takes, as the reference and a refusal state them."""
        if self.kind == "choice":
            return " or ".join((", ".join(self.choices[:-1]), self.choices[-1])) if len(self.choices) > 1 else self.choices[0]
        if self.kind == "list":
            return "a list of text"
        if self.kind == "route-terms":
            return "an object mapping exact routes to lists of terms"
        if self.kind == "layers":
            return "a table of layer modes and route pins"
        if self.kind == "readings":
            return "a nonnegative count or a list of routes"
        if self.kind == "hold":
            return "an object with root and subject (and optional archive_id)"
        if self.kind == "boolean":
            return "true or false"
        if self.kind == "text":
            return "text"
        bounds = []
        if self.above is not None:
            bounds.append(f"above {self.above:g}")
        if self.minimum is not None and self.maximum is not None:
            bounds.append(f"from {self.minimum:g} to {self.maximum:g}")
        elif self.minimum is not None:
            bounds.append(f"at least {self.minimum:g}")
        elif self.maximum is not None:
            bounds.append(f"at most {self.maximum:g}")
        return ("a whole number" if self.kind == "integer" else "a number") + ("".join(" " + bound for bound in bounds))

    def accept(self, value, where: str | None = None):
        """The value as the request holds it; refuses one the field does not take, naming `where` it was written."""
        expected = f"{where}: {self.key}: expected {self.accepts}" if where else f"{self.key}: expected {self.accepts}"
        if value is None:
            if self.default is not None:
                raise refusal(self.key, expected)
            return None
        if self.kind == "route-terms":
            if value == ():
                return ()
            from .dictionary import route_terms
            try:
                return route_terms(value)
            except (ValueError, TypeError):
                raise refusal(self.key, expected) from None
        if self.kind == "layers":
            try:
                return layer_specs(value)
            except (TypeError, ValueError) as exc:
                raise refusal(self.key, f"{self.key}: {exc}") from exc
        if self.kind == "readings":
            if type(value) is int and value >= 0:
                return value
            if isinstance(value, (tuple, list)) and all(isinstance(route, str) and route.strip() for route in value):
                if len(value) == len(set(value)):
                    return tuple(value)
            raise refusal(self.key, expected)
        if self.kind == "hold":
            try:
                return hold_spec(value)
            except (TypeError, ValueError) as exc:
                prefix = f"{where}: {self.key}" if where else self.key
                raise refusal(self.key, f"{prefix}: {exc}") from exc
        valid = {
            "boolean": lambda: type(value) is bool,
            "integer": lambda: type(value) is int and self._bounded(value),
            "number": lambda: type(value) in (int, float) and abs(value) <= sys.float_info.max and self._bounded(value),
            "text": lambda: isinstance(value, str) and bool(value),
            "choice": lambda: isinstance(value, str) and value in self.choices,
            "list": lambda: isinstance(value, (list, tuple)) and all(isinstance(item, str) and item for item in value),
        }[self.kind]()
        if not valid:
            raise refusal(self.key, expected)
        if self.kind == "number":
            return float(value)
        return tuple(value) if self.kind == "list" else value

    def _bounded(self, value):
        return ((self.minimum is None or value >= self.minimum) and (self.maximum is None or value <= self.maximum)
                and (self.above is None or value > self.above))

    def parse(self, text: str):
        """The value a command line's text names; empty text unsets a field that may be unset."""
        if text == "" and self.default is None:
            return None
        try:
            if self.kind == "boolean":
                return {"true": True, "false": False}[text]
            if self.kind == "integer":
                return self.accept(int(text))
            if self.kind == "number":
                return self.accept(float(text))
        except (KeyError, ValueError):
            raise refusal(self.key, f"{self.key}: expected {self.accepts}") from None
        if self.kind == "list":
            return self.accept([item for item in text.split(",") if item])
        if self.kind == "layers":
            return self.accept(text.split(",") if text else [])
        if self.kind == "readings":
            try:
                value = int(text)
            except ValueError:
                value = text.split(",")
            return self.accept(value)
        if self.kind == "hold":
            try:
                value = json.loads(text)
            except ValueError:
                raise refusal(self.key, f"{self.key}: expected {self.accepts}") from None
            return self.accept(value)
        return self.accept(text)


def refusal(key, message, *, code=ErrorCode.INVALID_REQUEST):
    return ProviderFailure(Problem.make(code, message, field=key, arguments={"field": key}))


def _retry(name, default, maximum, help, *, integer=False):
    return Field(f"cloud.{name}", "integer" if integer else "number", default, help,
                 minimum=1 if integer else 0, maximum=maximum)


_REGIONS = (
    Field("regions.mode", "choice", "auto", "What region classification does: `gate` skips audio classified as not vocal, "
          "`observe` records the classification and transcribes everything, `off` classifies nothing, and `auto` "
          "observes when the region provider is registered", choices=("auto", "off", "observe", "gate"), flag="--regions"),
    Field("regions.requires_regions", "boolean", False, "Refuse a route whose regions cannot be classified",
          flag="--requires-regions"),
    Field("regions.provider", "text", "phonotope", "Registered executable that classifies regions", flag="--region-provider"),
    Field("regions.vocal_threshold", "number", 0.20, "Frame score at or above which audio counts as vocal",
          minimum=0, maximum=1, flag="--region-vocal-threshold"),
    Field("regions.min_skip_seconds", "number", 30.0, "Shortest non-vocal stretch that is skipped", above=0,
          flag="--region-min-skip-seconds"),
    Field("regions.bridge_seconds", "number", 2.0, "Longest non-vocal gap kept inside vocal audio", minimum=0,
          flag="--region-bridge-seconds"),
    Field("regions.padding_seconds", "number", 1.0, "Audio kept on each side of a skipped stretch", minimum=0,
          flag="--region-padding-seconds"),
)

RETENTION = "output.retention"
CALLER_TAG = "output.caller_tag"
EVIDENCE_OPTIONS = {
    "output.dir": None, "output.bundle_dir": None, "output.force": False, "output.primary": False,
    "output.operation_key": None, "state.jobs_dir": None,
    "evidence.requests": "digest", "evidence.reference_pcm": False,
    "evidence.retained_audio": False,
    "custody.retain_source": False, "custody.hold_only": False,
    "custody.custodian": None, "custody.root": None, "custody.archive_id": None,
}

FIELDS: tuple[Field, ...] = (
    Field("source.location", "text", None, "URL, local media or local .info.json to transcribe; `-` reads audio from "
          "standard input", flag="SOURCE"),
    Field("source.hold", "hold", None, "Mediahold archive root and subject (`platform/kind/native_id`) to transcribe "
          "offline", flag="--hold"),
    Field("source.info_json", "text", None, "Supplier metadata for local media, as a yt-dlp info JSON file", flag="--info-json"),
    Field("source.cookies_from_browser", "text", None, "Browser whose cookies yt-dlp reads to fetch a URL",
          flag="--cookies-from-browser"),
    Field("source.observations", "text", None, "Prior evidence bundle supplying optional observed content",
          flag="--observations"),
    Field("source.observations_sha256", "text", None, "Logical manifest SHA-256 of the observations bundle",
          flag="--observations-sha256"),

    Field("layers", "layers", (), "Requested output layers, each require, prefer or optional; "
          "repeat NAME=MODE or NAME=MODE@ROUTE", flag="--layer"),
    Field("readings", "readings", None, "Extra independent text readings by count or comma-separated exact routes",
          flag="--readings"),

    Field(CALLER_TAG, "text", None, "Short application label for usage accounting, such as tray", flag="--caller-tag"),
    Field(RETENTION, "choice", "evidence", "Keep a bundle and job, a usage receipt, or nothing after the call",
          choices=("none", "receipt", "evidence"), flag="--retention"),
    Field("output.dir", "text", None, "Directory that holds one transcript directory per source, with its runs and "
          "readable exports; unset, the transcripts folder of the data directory", flag="--output-dir"),
    Field("output.bundle_dir", "text", None, "Write the evidence bundle exactly here and render no exports",
          flag="--bundle-dir"),
    Field("output.force", "boolean", False, "Start a separate job in the transcript directory and keep prior evidence "
          "and exports", flag="--force"),
    Field("output.primary", "boolean", False, "Make this run's primary pass the transcript directory's transcript.md, "
          "segments.jsonl and reports", flag="--primary"),
    Field("output.operation_key", "text", None, "Name under which a bundle written to output.bundle_dir is submitted "
          "once; the same name with the same request returns the same job", flag="--operation-key"),

    Field("state.jobs_dir", "text", None, "Directory that holds the durable job store; unset, the jobs folder of the "
          "state directory", flag="--jobs-dir"),

    Field("evidence.requests", "choice", "digest", "What a bundle keeps of each cloud request: its digest and recipe, "
          "or the full body with the uploaded audio", choices=("digest", "full"), flag="--request-retention"),
    Field("evidence.reference_pcm", "boolean", False, "Keep the reference PCM beside the evidence", flag="--keep-temp-media"),
    Field("evidence.retained_audio", "boolean", False, "Keep the prepared Opus audio in the evidence bundle, "
          "independently of source custody", flag="--keep-prepared-audio"),

    Field("custody.retain_source", "boolean", False, "Keep the source: in the hold when one is configured, in the "
          "bundle otherwise", flag="--keep-source"),
    Field("custody.hold_only", "boolean", False, "Keep the source only in the hold, and refuse before acquisition "
          "when the hold is unavailable", flag="--keep-source-in-hold"),
    Field("custody.custodian", "choice", None, "Program that holds kept sources", choices=("mediahold",)),
    Field("custody.root", "text", None, "Absolute path of the custodian's archive"),
    Field("custody.archive_id", "text", None, "UUID of the custodian's archive"),

    Field("routing.prefer", "choice", "local", "Kind of route tried first when the route is chosen automatically",
          choices=("local", "cloud"), flag="--prefer"),
    Field("routing.fallback", "boolean", True, "Try the other kind of route after the preferred kind is refused",
          flag="--fallback"),
    Field("routing.cloud", "boolean", True, "Allow routes that send audio off the machine", flag="--cloud"),
    Field("routing.zdr", "boolean", False,
          "Require catalog ZDR eligibility and send `provider.zdr: true` on OpenRouter uploads",
          flag="--zdr"),
    Field("routing.offline", "boolean", False, "Local source and local engines only, with no model download",
          flag="--offline"),
    Field("routing.backend", "choice", "auto", "Restrict automatic selection to one backend; `auto` follows "
          "routing.prefer", choices=("auto", "local", "openai", "openrouter", "elevenlabs", "fixture"), flag="--backend"),
    Field("routing.preset", "text", "balanced", "Catalog preset whose candidates automatic selection tries",
          flag="--preset"),
    Field("routing.setup_order", "choice", None, "Cloud order selected by a built-in setup",
          choices=("protected", "evidence")),
    Field("routing.sort", "choice", "preset", "Order of a preset's cloud candidates: as the preset lists them, or "
          "fastest first", choices=("preset", "speed"), flag="--sort"),
    Field("routing.for", "text", None, "Use case whose designated catalog model is the route", flag="--for"),
    Field("routing.model", "text", None, "The route: a catalog model, BACKEND:MODEL, or "
          "local:ENGINE:PROFILE:MODEL", flag="--model"),
    Field("routing.fixture_sha256", "text", None, "SHA-256 of the script selected by the fixture route"),
    Field("routing.also", "list", (), "Further routes, each transcribing the same audio as a pass of its own",
          flag="--also"),
    Field("routing.profile", "choice", None, "Device of an explicit local route", choices=("cpu", "cuda"),
          flag="--profile"),
    Field("routing.compute_type", "choice", None, "Numeric precision of an explicit local route",
          choices=("float16", "int8_float16", "int8", "bfloat16", "float32"), flag="--compute-type"),

    Field("hints.languages", "list", (), "Languages spoken in the audio, as codes a route accepts", flag="--language"),
    Field("hints.keywords", "list", (), "Terms the audio is expected to contain", flag="--keyword"),
    Field("hints.dictionary", "boolean", True, "Apply personal dictionary vocabulary hints and local corrections",
          flag="--dictionary"),
    Field(DICTIONARY_TERMS, "route-terms", (), "Personal terms resolved for exact recipients by the setup"),
    Field("hints.prompt", "text", None, "Free text describing the audio to a route that takes a prompt", flag="--prompt"),

    Field("audio.chunk_seconds", "number", 60.0, "Width of the fixed regions the audio is cut into", minimum=2,
          flag="--chunk-seconds"),

    Field("cloud.max_cost_usd", "number", None, "Optional ceiling in US dollars shared by every cloud pass of a run", minimum=0,
          flag="--max-cost"),
    Field("cloud.price_max_age_days", "integer", 90, "Age in days past which an observed price no longer verifies a "
          "cost", minimum=0, flag="--price-max-age-days"),
    Field("cloud.mai_diarization", "boolean", True, "Ask MAI routes for chunk-local speakers, which regroup their "
          "text into turns", flag="--mai-diarization"),
    Field("cloud.regroup_max_gap_seconds", "number", 2.0, "Longest silence between fragments regrouped into one turn",
          minimum=0, maximum=10),
    Field("cloud.regroup_max_fragment_seconds", "number", 0.8, "Longest fragment regrouped into a neighbouring turn",
          minimum=0, maximum=10),
    _retry("retry_max_attempts", 3, 10, "Attempts per chunk", integer=True),
    _retry("retry_max_wait_seconds", 30.0, 60, "Total retry wait per chunk, in seconds"),
    _retry("retry_wait_cap_seconds", 10.0, 60, "Longest single retry wait, in seconds"),
    _retry("retry_base_seconds", 1.0, 60, "First exponential retry wait, in seconds"),
    _retry("retry_job_max_wait_seconds", 60.0, 3600, "Total retry wait across every cloud route and chunk of a run, "
           "in seconds"),
    _retry("retry_rate_limit_max_attempts", 8, 20, "Attempts per chunk after a rate limit that names a short wait",
           integer=True),
    _retry("pacing_max_interval_seconds", 10.0, 60, "Longest learned spacing between requests to one route, in "
           "seconds; zero disables pacing"),
    _retry("pacing_wait_seconds_per_chunk", 10.0, 60, "Pacing wait allowed per planned chunk, in seconds"),
    Field("cloud.rate_limit_chunk_fallback", "boolean", True, "Continue the remaining chunks on another eligible "
          "cloud route after a route exhausts its rate-limit retries"),
    _retry("generation_lookup_max_seconds", 20.0, 20, "Longest wait for a provider's cost report after a run, in "
           "seconds"),

    Field("local.gpu_memory_margin_mb", "integer", 512, "Free GPU memory kept beyond what a local model needs, in "
          "mebibytes", minimum=0, flag="--gpu-memory-margin-mb"),

    *_REGIONS,
    *(replace(common, key=f"regions.{engine}.{common.key.split('.', 1)[1]}", default=None, flag=None,
              help=f"`{common.key}` for {engine} routes; unset, the common value")
      for engine in REGION_ENGINES for common in _REGIONS),

    Field("features.timestamps", "choice", "chunk", "Finest timing the transcript must carry", choices=("chunk", "segment", "word"),
          flag="--timestamps"),
    Field("features.speakers", "choice", "off", "Chunk-local speaker labels", choices=MODES, flag="--speakers",
          bare="require"),
    Field("features.max_speakers", "integer", None, "Upper bound on speakers per chunk", minimum=1, flag="--max-speakers"),
    Field("features.sound_events", "choice", "off", "Provider-tagged non-speech events", choices=MODES,
          flag="--sound-events", bare="require"),
    Field("features.word_confidence", "choice", "off", "Producer-native, uncalibrated word confidence", choices=MODES,
          flag="--word-confidence", bare="require"),
    Field("features.text_policy", "choice", None, "Transcription style asked of the provider", choices=("verbatim", "clean"),
          flag="--text-policy"),
    Field("features.text_policy_mode", "choice", "require", "How strongly features.text_policy is asked for",
          choices=MODES[1:]),
    Field("features.seed", "integer", None, "Reproducibility hint passed to the provider", minimum=0, flag="--seed"),
    Field("features.seed_mode", "choice", "require", "How strongly features.seed is asked for", choices=MODES[1:]),
)
TABLE: dict[str, Field] = {field.key: field for field in FIELDS}
_PREFIXES = frozenset(key[:index] for key in TABLE for index, letter in enumerate(key) if letter == ".")
_REGION_NAMES = tuple(field.key.split(".", 1)[1] for field in _REGIONS)


def flatten(document, where: str) -> dict:
    """The fields a nested document sets, each accepted by the table; a key the table lacks is refused by name."""
    if not isinstance(document, Mapping):
        raise refusal(where, f"{where}: expected a table of request keys")
    from .settings import shown_name
    values = {}

    def walk(table, prefix):
        for name, value in table.items():
            path = f"{prefix}{name}"
            if path in TABLE:
                values[path] = TABLE[path].accept(value, where)
            elif isinstance(name, str) and path in _PREFIXES:
                if not isinstance(value, Mapping):
                    raise refusal(path, f"{where}: {path}: expected a table of request keys")
                walk(value, path + ".")
            else:
                raise unknown_key(f"{prefix}{shown_name(name)}", where)

    walk(document, "")
    return values


def unknown_key(shown, where):
    return refusal(shown, f"{where}: unknown key {shown}", code=ErrorCode.UNKNOWN_KEY)


def _shown(key):
    """A dotted key as a diagnostic may repeat it: whole when every part of it is a plain name, and withheld otherwise."""
    from .settings import shown_name
    plain = isinstance(key, str) and shown_name(key.replace(".", "-")) != "(name withheld)" and all(
        shown_name(part) == part for part in key.split("."))
    return key if plain else "(name withheld)"


def assignments(items, where="--set") -> dict:
    """The fields `KEY=VALUE` items set."""
    values = {}
    for item in items:
        key, equals, text = item.partition("=")
        if not equals:
            raise refusal(where, f"{where}: expected KEY=VALUE")
        if key not in TABLE:
            raise unknown_key(_shown(key), where)
        values[key] = TABLE[key].parse(text)
    return values


class Request(Mapping):
    """Every field of the table with its value, and nothing about where a value came from."""
    __slots__ = ("_values", "_setup", "_dictionary_rules", "_dictionary_recipients", "_dictionary_snapshot")

    def __init__(self, values: Mapping, *, setup: str | None = None, dictionary_rules=None,
                 dictionary_recipients: tuple[str, ...] = (), dictionary_snapshot=None):
        if values.keys() != TABLE.keys():
            missing = sorted(TABLE.keys() - values.keys())
            raise refusal("request", f"request: incomplete, without {missing[0]}" if missing
                          else f"request: unknown key {_shown(sorted(values.keys() - TABLE.keys())[0])}")
        self._values = {key: TABLE[key].accept(values[key]) for key in TABLE}
        if setup in ("dictation", "notes") or self._values["routing.setup_order"] == "protected":
            self._values["routing.zdr"] = True
        _check(self._values)
        self._setup = setup
        self._dictionary_rules = dictionary_rules
        self._dictionary_recipients = tuple(dictionary_recipients)
        self._dictionary_snapshot = dictionary_snapshot

    @property
    def setup(self) -> str | None:
        return self._setup

    @property
    def dictionary_recipients(self) -> tuple[str, ...]:
        """Setup-authorized dictionary upload routes, independent of request storage."""
        return self._dictionary_recipients

    @property
    def dictionary_snapshot(self):
        """Captured dictionary snapshot used when resolving this request, if any."""
        return self._dictionary_snapshot

    def __getitem__(self, key):
        return self._values[key]

    def __iter__(self):
        return iter(self._values)

    def __len__(self):
        return len(self._values)

    def __eq__(self, other):
        return isinstance(other, Request) and self._values == other._values

    def __hash__(self):
        return hash(self.digest())

    def __repr__(self):
        changed = {key: value for key, value in self._values.items() if value != TABLE[key].default}
        return f"Request({changed})"

    @classmethod
    def over(cls, *layers: Mapping, setup: str | None = None,
             dictionary_recipients: tuple[str, ...] = ()) -> Request:
        """The table's defaults with each layer of fields laid over the one before.

        A layer that sets a common region field replaces what an earlier layer set for one engine.
        """
        values = {field.key: field.default for field in FIELDS}
        for layer in layers:
            for key, value in layer.items():
                if key not in TABLE:
                    raise unknown_key(_shown(key), "request")
                if key == "layers" and value:
                    values[key] = tuple({**dict(values[key]), **dict(TABLE[key].accept(value))}.items())
                else:
                    values[key] = value
            for name in _REGION_NAMES:
                if f"regions.{name}" in layer:
                    for engine in REGION_ENGINES:
                        if f"regions.{engine}.{name}" not in layer:
                            values[f"regions.{engine}.{name}"] = None
        return cls(values, setup=setup, dictionary_recipients=dictionary_recipients)

    def with_values(self, changes: Mapping) -> Request:
        """This request with `changes` laid over it as one more layer."""
        if {"routing.preset", "routing.sort"} & changes.keys() and "routing.setup_order" not in changes:
            changes = {"routing.setup_order": None, **changes}
        request = Request.over(self._values, changes, setup=self.setup,
                               dictionary_recipients=self._dictionary_recipients)
        request._dictionary_rules = self._dictionary_rules
        request._dictionary_snapshot = self._dictionary_snapshot
        return request

    @property
    def dictionary_rules(self):
        """Call-local correction rules, independent of the audio job's identity."""
        return self._dictionary_rules

    def with_dictionary(self, terms, rules, *, snapshot=None):
        return Request({**self._values, DICTIONARY_TERMS: terms}, setup=self.setup,
                       dictionary_rules=rules, dictionary_recipients=self._dictionary_recipients,
                       dictionary_snapshot=self._dictionary_snapshot if snapshot is None else snapshot)

    def document(self) -> dict:
        """The request as a nested document, which is what is stored and digested."""
        document = {}
        for key, value in self._values.items():
            if ((key == DICTIONARY_TERMS and not value)
                    or (key in ("routing.fixture_sha256", "source.hold") and value is None)):
                continue
            *tables, name = key.split(".")
            table = document
            for part in tables:
                table = table.setdefault(part, {})
            if key == "layers":
                value = {layer: {"mode": mode, **({"route": pin} if pin else {})}
                         for layer, (mode, pin) in value}
            if key == "source.hold" and value is not None:
                root, subject_text, archive_id = value
                value = {"root": root, "subject": subject_text,
                         **({"archive_id": archive_id} if archive_id is not None else {})}
            if key == DICTIONARY_TERMS:
                value = {route: list(terms) for route, terms in value}
            table[name] = list(value) if isinstance(value, tuple) else value
        return document

    @classmethod
    def from_document(cls, document) -> Request:
        """Read a complete request, including evidence requests that predate the retention field."""
        return cls({RETENTION: TABLE[RETENTION].default, CALLER_TAG: None, **PLANNING_FIELDS, **flatten(document, "request")})

    def identity_document(self) -> dict:
        """The canonical request for evidence and job identities."""
        document = self.document()
        if self[RETENTION] == TABLE[RETENTION].default:
            del document["output"]["retention"]
        if self[CALLER_TAG] is None:
            del document["output"]["caller_tag"]
        for key, default in PLANNING_FIELDS.items():
            if self[key] == default:
                group, separator, name = key.partition(".")
                if separator:
                    document[group].pop(name, None)
                    if not document[group]:
                        del document[group]
                else:
                    del document[key]
        return document

    def stored(self) -> dict:
        return {"schema": SCHEMA, "request": self.identity_document()}

    @classmethod
    def from_stored(cls, value) -> Request:
        if not isinstance(value, Mapping) or value.get("schema") != SCHEMA or set(value) != {"schema", "request"}:
            raise refusal("request", f"request: expected {SCHEMA}")
        return cls.from_document(value["request"])

    def digest(self) -> Sha256:
        return Sha256.of(json_bytes(self.identity_document()))

    def policy_digest(self) -> Sha256:
        """Source- and path-independent digest of the effective inference policy."""
        from .setups import policy_digest
        return policy_digest(self)

    def region_policy(self, engine: str) -> dict:
        """The region fields as they apply to one engine's routes."""
        return {name: self._values[f"regions.{name}"] if self._values[f"regions.{engine}.{name}"] is None
                else self._values[f"regions.{engine}.{name}"] for name in _REGION_NAMES}

    def custody(self) -> dict:
        """The custodian's connection, empty when none is configured."""
        return {name: self._values[f"custody.{name}"] for name in ("custodian", "root", "archive_id")
                if self._values[f"custody.{name}"] is not None}


def _check(values):
    """What holds between fields."""
    from .settings import shown_name
    tag = values[CALLER_TAG]
    if tag is not None and shown_name(tag) != tag:
        raise refusal(CALLER_TAG, f"{CALLER_TAG}: expected a short application label such as tray")
    for engine in REGION_ENGINES:
        def region(name):
            specific = values[f"regions.{engine}.{name}"]
            return values[f"regions.{name}"] if specific is None else specific
        if region("mode") == "off" and region("requires_regions"):
            raise refusal("regions.requires_regions", "regions.requires_regions: regions.mode off classifies nothing to require")
    if values["features.max_speakers"] is not None and values["features.speakers"] == "off":
        raise refusal("features.max_speakers", "features.max_speakers: needs features.speakers")
    if values["features.speakers"] == "require" and values["features.timestamps"] == "word":
        raise refusal("features.speakers", "features.speakers: required speakers do not come with word timestamps")
    if values["features.text_policy"] == "clean" and values["features.sound_events"] != "off":
        raise refusal("features.sound_events", "features.sound_events: a clean text policy removes the sound events it asks for")
    connection = [values[f"custody.{name}"] for name in ("custodian", "root", "archive_id")]
    if any(item is not None for item in connection):
        if any(item is None for item in connection):
            raise refusal("custody.custodian", "custody.custodian: a custodian needs custody.root and custody.archive_id")
        if not Path(values["custody.root"]).is_absolute():
            raise refusal("custody.root", "custody.root: expected an absolute archive path")
        try:
            canonical = str(uuid.UUID(values["custody.archive_id"]))
        except ValueError:
            canonical = None
        if canonical != values["custody.archive_id"]:
            raise refusal("custody.archive_id", "custody.archive_id: expected an archive UUID")
    location = values["source.location"]
    hold = values["source.hold"]
    if location is not None and hold is not None:
        raise refusal("source.hold", "source.hold: cannot be combined with source.location")
    if hold is not None and values["source.info_json"] is not None:
        raise refusal("source.info_json", "source.info_json: supplier metadata comes from the hold capture, not --info-json")
    remote = location is not None and urlparse(location).scheme in ("http", "https")
    input_bundle, bundle_digest = values["source.observations"], values["source.observations_sha256"]
    if bool(input_bundle) != bool(bundle_digest):
        raise refusal("source.observations", "source.observations needs source.observations_sha256")
    if bundle_digest:
        try:
            Sha256.parse(bundle_digest)
        except ValueError as exc:
            raise refusal("source.observations_sha256", "Expected a SHA-256 digest") from exc
    if remote and values["routing.offline"]:
        raise refusal("routing.offline", "routing.offline: a URL cannot be fetched offline")
    if remote and values["source.info_json"] is not None:
        raise refusal("source.info_json", "source.info_json: supplier metadata describes local media, not a URL")
    if values[RETENTION] != "evidence":
        conflicts = [key for key, default in EVIDENCE_OPTIONS.items() if values[key] != default]
        if conflicts:
            names = ", ".join(f"{key} ({TABLE[key].flag})" if TABLE[key].flag else key for key in conflicts)
            raise refusal(conflicts[0], f"{RETENTION} {values[RETENTION]} conflicts with {names}")
    if values["output.bundle_dir"] is not None:
        for name in ("force", "primary"):
            if values[f"output.{name}"]:
                raise refusal(f"output.{name}", f"output.{name}: applies to a transcript directory, not to output.bundle_dir")
    elif values["output.operation_key"] is not None:
        raise refusal("output.operation_key", "output.operation_key: needs output.bundle_dir")


def add_flags(parser: argparse.ArgumentParser, *, only=None):
    """Declare the table's flags on a parser; `only` keeps the fields a command takes."""
    for field in FIELDS:
        if field.flag is None or only is not None and field.key not in only:
            continue
        options = {"dest": field.key, "default": argparse.SUPPRESS, "help": field.help.replace("%", "%%")}
        if not field.flag.startswith("--"):
            parser.add_argument(nargs="?", metavar=field.flag, **options)
            continue
        if field.kind == "boolean":
            parser.add_argument(field.flag, action=argparse.BooleanOptionalAction, **options)
            continue
        options["metavar"] = field.flag[2:].upper().replace("-", "_")
        if field.kind in ("list", "layers"):
            options["action"] = "append"
        elif field.kind == "hold":
            options["nargs"] = 2
            options["metavar"] = ("ROOT", "SUBJECT")
        elif field.kind == "choice":
            del options["metavar"]
            options["choices"] = field.choices
            if field.bare is not None:
                options.update(nargs="?", const=field.bare, metavar="MODE")
        elif field.kind in ("integer", "number"):
            options["type"] = int if field.kind == "integer" else float
        parser.add_argument(field.flag, **options)


def flag_values(arguments: argparse.Namespace) -> dict:
    """The fields a parsed command line set through the table's flags."""
    def accept_flag(key, value):
        field = TABLE[key]
        if field.kind == "readings":
            return field.parse(value)
        if field.kind == "hold" and isinstance(value, list) and len(value) == 2:
            return field.accept({"root": value[0], "subject": value[1]})
        return field.accept(value)
    return {key: accept_flag(key, value) for key, value in vars(arguments).items() if key in TABLE}


def reference() -> str:
    """The field table as the reference documentation prints it."""
    lines = []
    for group in dict.fromkeys(field.group for field in FIELDS):
        lines += [f"### `{group}`", "", "| Key | Takes | Default | Flag | Meaning |", "|---|---|---|---|---|"]
        for field in FIELDS:
            if field.group != group:
                continue
            flag = "" if field.flag is None else f"`{field.flag}`" if not field.flag.startswith("--") else (
                f"`{field.flag}`, `--no-{field.flag[2:]}`" if field.kind == "boolean" else
                f"`{field.flag} ROOT SUBJECT`" if field.kind == "hold" else
                f"`{field.flag} [MODE]`" if field.bare else f"`{field.flag}`")
            default = ("unset" if field.default is None else "none" if field.default == () else
                       str(field.default).lower() if field.kind == "boolean" else f"`{field.default}`")
            lines.append(f"| `{field.key}` | {field.accepts} | {default} | {flag} | {field.help} |")
        lines.append("")
    return "\n".join(lines)
