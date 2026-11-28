"""Versioned evidence and provider wire types, independent of the CLI."""
from __future__ import annotations

import hashlib
import json
import math
import re
import secrets
import types
from dataclasses import MISSING, dataclass, field, fields, is_dataclass, replace
from enum import Enum
from fractions import Fraction
from functools import cache
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints

EVIDENCE_SCHEMA = "ai-transcribe-evidence/1"
TRANSCRIPT_SCHEMA = "ai-transcribe-transcript/1"
PROVIDER_SCHEMA = "ai-transcribe-provider/1"


class IdKind(str, Enum):
    BUNDLE = "bundle"
    JOB = "job"
    RECEIPT = "receipt"
    ACQUISITION = "acquisition"
    ATTEMPT = "attempt"
    SEGMENTATION = "segmentation"
    PLAN = "plan"
    PROJECTION = "projection"
    RECORD = "record"


@dataclass(frozen=True, init=False)
class OpaqueId:
    value: str

    @classmethod
    def mint(cls, kind: IdKind) -> OpaqueId:
        return cls.parse(f"{kind.value}-{secrets.token_hex(16)}")

    @classmethod
    def parse(cls, value: str) -> OpaqueId:
        if not isinstance(value, str) or not re.fullmatch(
            r"(?:" + "|".join(k.value for k in IdKind) + r")-[0-9a-f]{32}", value
        ):
            raise ValueError("invalid opaque identifier")
        instance = object.__new__(cls)
        object.__setattr__(instance, "value", value)
        return instance

    @property
    def kind(self) -> IdKind:
        return IdKind(self.value.split("-", 1)[0])

    def __str__(self) -> str:
        return self.value


@dataclass(frozen=True, init=False)
class Sha256:
    value: str

    @classmethod
    def of(cls, data: bytes) -> Sha256:
        return cls.parse(hashlib.sha256(data).hexdigest())

    @classmethod
    def parse(cls, value: str) -> Sha256:
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
            raise ValueError("invalid SHA-256 digest")
        instance = object.__new__(cls)
        object.__setattr__(instance, "value", value)
        return instance

    def __str__(self) -> str:
        return self.value


class SchemaError(ValueError):
    def __init__(self, field: str, reason: str):
        self.field = field
        self.reason = reason
        super().__init__(f"{field}: {reason}")


def absent_when_none():
    """A Wire field omitted from encodings while None, so records without it keep their bytes."""
    return field(default=None, metadata={"absent_when_none": True})


class Wire:
    def to_dict(self) -> dict[str, Any]:
        return _encode(self)

    def to_bytes(self) -> bytes:
        return json_bytes(self.to_dict())

    @classmethod
    def from_dict(cls, value: dict[str, Any]):
        return _decode(cls, value, "$")

    @classmethod
    def from_bytes(cls, data: bytes):
        try:
            value = json.loads(data, object_pairs_hook=_unique_object,
                               parse_constant=_invalid_constant)
        except (ValueError, UnicodeError, RecursionError) as exc:
            raise SchemaError("$", "invalid JSON") from exc
        return _decode_trusted_json(cls, value, "$")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError("non-finite JSON number")


def json_bytes(value: Any) -> bytes:
    _json_value(value)
    return (json.dumps(value, sort_keys=True, ensure_ascii=False,
                       separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def _json_value(value):
    value_type = type(value)
    if value_type is str:
        value.encode("utf-8")
        return
    if value_type is int or value_type is bool or value is None:
        return
    if value_type is float:
        if not math.isfinite(value):
            raise ValueError("non-finite JSON number")
        return
    if value_type is dict or isinstance(value, dict):
        for key, item in value.items():
            if type(key) is not str:
                if not isinstance(key, str):
                    raise ValueError("JSON object keys must be strings")
            key.encode("utf-8")
            _json_value(item)
        return
    if value_type is list or isinstance(value, list):
        for item in value:
            _json_value(item)
        return
    raise ValueError("value is not a JSON value")


@cache
def _wire_encode_fields(cls):
    return tuple((f.name, bool(f.metadata.get("absent_when_none"))) for f in _wire_fields(cls))


def _encode(value):
    value_type = type(value)
    if value is None or value_type is str or value_type is int or value_type is float or value_type is bool:
        return value
    if value_type is OpaqueId or value_type is Sha256 or isinstance(value, (OpaqueId, Sha256)):
        return value.value
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value_type):
        out = {}
        for name, omit_none in _wire_encode_fields(value_type):
            item = getattr(value, name)
            if item is not None or not omit_none:
                out[name] = _encode(item)
        return out
    if value_type is dict or isinstance(value, dict):
        return {key: _encode(item) for key, item in value.items()}
    if value_type is tuple or value_type is list or isinstance(value, (tuple, list)):
        return [_encode(item) for item in value]
    return value


@cache
def _wire_fields(annotation):
    return fields(annotation)


@cache
def _wire_schema(annotation):
    members = _wire_fields(annotation)
    return members, frozenset(f.name for f in members), get_type_hints(annotation)


_DECODERS: dict[tuple[Any, bool], Any] = {}


def _decoder(annotation, *, trusted_json: bool = False):
    key = (annotation, trusted_json)
    cached = _DECODERS.get(key)
    if cached is not None:
        return cached
    dec = _build_decoder(annotation, trusted_json=trusted_json)
    _DECODERS[key] = dec
    return dec


def _build_decoder(annotation, *, trusted_json: bool = False):
    if annotation is Any:
        if trusted_json:
            def _dec_any_trusted(value, path):
                return value
            return _dec_any_trusted
        def _dec_any(value, path):
            try:
                _json_value(value)
                return value
            except (ValueError, TypeError, OverflowError, UnicodeError, RecursionError) as exc:
                raise SchemaError(path, str(exc)) from exc
        return _dec_any
    if annotation is str:
        def _dec_str(value, path):
            if type(value) is not str:
                raise SchemaError(path, "expected str")
            return value
        return _dec_str
    if annotation is int:
        def _dec_int(value, path):
            if type(value) is not int:
                raise SchemaError(path, "expected int")
            return value
        return _dec_int
    if annotation is bool:
        def _dec_bool(value, path):
            if type(value) is not bool:
                raise SchemaError(path, "expected bool")
            return value
        return _dec_bool
    if annotation is types.NoneType:
        def _dec_none(value, path):
            if value is not None:
                raise SchemaError(path, "expected NoneType")
            return None
        return _dec_none
    if annotation is float:
        def _dec_float(value, path):
            vt = type(value)
            if (vt is not float and vt is not int) or not math.isfinite(value):
                raise SchemaError(path, "expected finite number")
            return float(value)
        return _dec_float
    if annotation is OpaqueId or annotation is Sha256:
        parse = annotation.parse
        def _dec_parsed(value, path):
            try:
                return parse(value)
            except (ValueError, TypeError) as exc:
                raise SchemaError(path, str(exc)) from exc
        return _dec_parsed

    origin, args = get_origin(annotation), get_args(annotation)
    if origin is Literal:
        expected_type = type(args[0])
        allowed = args
        def _dec_literal(value, path):
            if value not in allowed or type(value) is not expected_type:
                raise SchemaError(path, "unsupported discriminator")
            return value
        return _dec_literal
    if origin in (Union, types.UnionType):
        if len(args) == 2 and types.NoneType in args:
            other = args[0] if args[1] is types.NoneType else args[1]
            other_dec = _decoder(other, trusted_json=trusted_json)
            def _dec_optional(value, path):
                if value is None:
                    return None
                try:
                    return other_dec(value, path)
                except SchemaError:
                    raise SchemaError(path, "value has an incompatible type") from None
            return _dec_optional
        member_decs = tuple(_decoder(member, trusted_json=trusted_json) for member in args)
        def _dec_union(value, path):
            for dec in member_decs:
                try:
                    return dec(value, path)
                except SchemaError:
                    pass
            raise SchemaError(path, "value has an incompatible type")
        return _dec_union
    if origin is tuple:
        item_dec = _decoder(args[0], trusted_json=trusted_json)
        def _dec_tuple(value, path):
            if type(value) is not list and not isinstance(value, list):
                raise SchemaError(path, "expected array")
            return tuple(item_dec(item, f"{path}[{i}]") for i, item in enumerate(value))
        return _dec_tuple
    if origin is dict:
        if trusted_json and args[1] is Any:
            def _dec_dict_any_trusted(value, path):
                if type(value) is not dict and not isinstance(value, dict):
                    raise SchemaError(path, "expected object with string keys")
                return dict(value)
            return _dec_dict_any_trusted
        val_dec = _decoder(args[1], trusted_json=trusted_json)
        def _dec_dict(value, path):
            if type(value) is not dict and not isinstance(value, dict):
                raise SchemaError(path, "expected object with string keys")
            out = {}
            for k, v in value.items():
                if type(k) is not str and not isinstance(k, str):
                    raise SchemaError(path, "expected object with string keys")
                out[k] = val_dec(v, f"{path}.{k}")
            return out
        return _dec_dict
    if isinstance(annotation, type) and issubclass(annotation, Enum):
        def _dec_enum(value, path):
            try:
                return annotation(value)
            except (ValueError, TypeError) as exc:
                raise SchemaError(path, str(exc)) from exc
        return _dec_enum
    if is_dataclass(annotation):
        members, names, hints = _wire_schema(annotation)
        wire_input = getattr(annotation, "_wire_input", None)
        field_specs: list[tuple[str, bool, Any]] = []

        def _dec_dataclass(value, path):
            try:
                if wire_input is not None:
                    value = wire_input(value)
                if type(value) is not dict and not isinstance(value, dict):
                    raise ValueError("expected object")
                if len(value) > len(names) or not names.issuperset(value):
                    for name in sorted(value.keys() - names):
                        raise SchemaError(f"{path}.{name}", "unknown field")
                kwargs = {}
                for fname, required, fdec in field_specs:
                    if fname not in value:
                        if required:
                            raise SchemaError(f"{path}.{fname}", "required field")
                        continue
                    kwargs[fname] = fdec(value[fname], f"{path}.{fname}")
                return annotation(**kwargs)
            except SchemaError:
                raise
            except (ValueError, TypeError, OverflowError, UnicodeError, RecursionError) as exc:
                raise SchemaError(path, str(exc)) from exc

        _DECODERS[(annotation, trusted_json)] = _dec_dataclass
        for f in members:
            required = f.default is MISSING and f.default_factory is MISSING
            field_specs.append((f.name, required, _decoder(hints[f.name], trusted_json=trusted_json)))
        return _dec_dataclass

    def _dec_exact(value, path):
        if type(value) is not annotation:
            raise SchemaError(path, f"expected {annotation.__name__}")
        return value
    return _dec_exact


def _decode(annotation, value, path):
    return _decoder(annotation, trusted_json=False)(value, path)


def _decode_trusted_json(annotation, value, path):
    return _decoder(annotation, trusted_json=True)(value, path)


class Processing(str, Enum):
    NOT_RUN = "not-run"
    RUNNING = "running"
    INDETERMINATE = "indeterminate"
    SUCCEEDED = "succeeded"
    ABSTAINED = "abstained"
    FAILED = "failed"
    UNAVAILABLE = "unavailable"
    CANCELLED = "cancelled"


class ResultKind(str, Enum):
    NONEMPTY = "nonempty"
    SUCCESSFUL_EMPTY = "successful-empty"
    PARTIAL = "partial"
    NONE = "none"


class ReferenceIntegrity(str, Enum):
    INTACT = "intact"
    MISSING = "missing"
    CORRUPT = "corrupt"
    ERASED = "erased"
    UNKNOWN = "unknown"


class ContextCurrency(str, Enum):
    CURRENT = "current"
    STALE = "stale"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class Status(Wire):
    processing: Processing = Processing.NOT_RUN
    result_kind: ResultKind = ResultKind.NONE
    reference_integrity: ReferenceIntegrity = ReferenceIntegrity.UNKNOWN
    context_currency: ContextCurrency = ContextCurrency.UNKNOWN


class ErrorCode(str, Enum):
    OPERATION_KEY_CONFLICT = "operation-key-conflict"
    COST_CEILING_EXCEEDED = "cost-ceiling-exceeded"
    COST_UNVERIFIABLE = "cost-unverifiable"
    BUNDLE_INVALID = "bundle-invalid"
    ROUTE_EXHAUSTED = "route-exhausted"
    CLOUD_UNAVAILABLE = "cloud-unavailable"
    CREDENTIAL_UNAVAILABLE = "credential-unavailable"
    ENGINE_NOT_INSTALLED = "engine-not-installed"
    MODEL_NOT_VERIFIED = "model-not-verified"
    EXECUTABLE_CHANGED = "executable-changed"
    EXECUTABLE_INVALID = "executable-invalid"
    REGIONS_UNAVAILABLE = "regions-unavailable"
    REGIONS_FAILED = "regions-failed"
    PREFLIGHT_UNAVAILABLE = "preflight-unavailable"
    LOCAL_RESOURCES_UNAVAILABLE = "local-resources-unavailable"
    WORKER_START_FAILED = "worker-start-failed"
    LANGUAGE_REQUIRED = "language-required"
    LANGUAGE_UNSUPPORTED = "language-unsupported"
    ALIGNMENT_FAILED = "alignment-failed"
    ALIGNMENT_UNAVAILABLE = "alignment-unavailable"
    GENERATION_TRUNCATED = "generation-truncated"
    INVALID_REQUEST = "invalid-request"
    UNKNOWN_KEY = "unknown-key"
    JOB_OUTDATED = "job-outdated"
    AUTHORITY_MISSING = "authority-missing"
    DISPATCH_INDETERMINATE = "dispatch-indeterminate"
    PUBLICATION_CONFLICT = "publication-conflict"
    STORAGE_FAILURE = "storage-failure"
    SCOPE_ADVANCED = "scope-advanced"


@dataclass(frozen=True)
class Recovery(Wire):
    operation: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class Problem(Wire):
    code: ErrorCode
    message: str
    field: str | None
    recovery: tuple[Recovery, ...]
    remaining_capabilities: tuple[str, ...] = ()

    def __post_init__(self):
        if self.code is ErrorCode.BUNDLE_INVALID:
            if not self.field or self.recovery:
                raise ValueError("bundle-invalid requires a field and has no retry")
        elif not self.recovery:
            raise ValueError("errors require a recovery operation")

    @classmethod
    def make(cls, code: ErrorCode, message: str, *, field: str | None = None,
             arguments: dict[str, Any] | None = None,
             remaining_capabilities: tuple[str, ...] = ()) -> Problem:
        operations = {
            ErrorCode.OPERATION_KEY_CONFLICT: ("submit",),
            ErrorCode.COST_CEILING_EXCEEDED: ("submit", "local runtime install"),
            ErrorCode.COST_UNVERIFIABLE: ("model list", "local runtime install"),
            ErrorCode.BUNDLE_INVALID: (),
            ErrorCode.ROUTE_EXHAUSTED: ("model list",),
            ErrorCode.ENGINE_NOT_INSTALLED: ("local runtime install",),
            ErrorCode.MODEL_NOT_VERIFIED: ("local model verify",),
            ErrorCode.EXECUTABLE_CHANGED: ("local runtime register",),
            ErrorCode.EXECUTABLE_INVALID: ("local runtime register",),
            ErrorCode.REGIONS_UNAVAILABLE: ("local runtime register", "submit"),
            ErrorCode.REGIONS_FAILED: ("submit",),
            ErrorCode.CLOUD_UNAVAILABLE: ("model list",),
            ErrorCode.CREDENTIAL_UNAVAILABLE: ("model list",),
            ErrorCode.PREFLIGHT_UNAVAILABLE: ("local runtime status",),
            ErrorCode.LOCAL_RESOURCES_UNAVAILABLE: ("submit", "manual"),
            ErrorCode.WORKER_START_FAILED: ("local runtime install",),
            ErrorCode.LANGUAGE_REQUIRED: ("submit",),
            ErrorCode.LANGUAGE_UNSUPPORTED: ("submit", "enrich"),
            ErrorCode.ALIGNMENT_FAILED: ("submit", "local model verify", "local runtime status"),
            ErrorCode.ALIGNMENT_UNAVAILABLE: ("enrich", "local model verify", "local runtime status"),
            ErrorCode.GENERATION_TRUNCATED: ("submit",),
            ErrorCode.INVALID_REQUEST: ("submit",),
            ErrorCode.UNKNOWN_KEY: ("setup show",),
            ErrorCode.JOB_OUTDATED: ("submit",),
            ErrorCode.AUTHORITY_MISSING: ("authority open",),
            ErrorCode.DISPATCH_INDETERMINATE: ("job status",),
            ErrorCode.PUBLICATION_CONFLICT: ("bundle verify",),
            ErrorCode.STORAGE_FAILURE: ("store open",),
            ErrorCode.SCOPE_ADVANCED: ("model list",),
        }
        args = dict(arguments or {})
        if code is ErrorCode.ROUTE_EXHAUSTED:
            args["capabilities"] = list(remaining_capabilities)
        return cls(code, message, field,
                   tuple(Recovery(op, args.copy()) for op in operations[code]),
                   remaining_capabilities)


class ProviderFailure(RuntimeError):
    def __init__(self, problem: Problem):
        self.problem = problem
        super().__init__(problem.message)


@dataclass(frozen=True)
class Producer(Wire):
    package: str
    version: str
    revision: str | None = None
    modified: bool | None = None


@dataclass(frozen=True)
class Reference(Wire):
    path: str


@dataclass(frozen=True)
class Artifact(Wire):
    path: str
    sha256: Sha256
    bytes: int
    role: str

    def __post_init__(self):
        if self.bytes < 0:
            raise ValueError("negative byte length")


@dataclass(frozen=True)
class Gap(Wire):
    path: str
    problem: Problem


def cost_upper_bound(amount: Fraction) -> float:
    """Round up if the float's wire decimal would understate the exact cost."""
    try:
        value = float(amount)
    except OverflowError:
        return math.inf
    return math.nextafter(value, math.inf) if Fraction(str(value)) < amount else value


@dataclass(frozen=True)
class CostEstimate(Wire):
    duration_seconds: float
    usd_per_minute: float | None
    estimated_usd: float | None
    ceiling_usd: float | None = None
    price_evidence: Reference | None = None

    def __post_init__(self):
        for value in (self.duration_seconds, self.usd_per_minute, self.estimated_usd, self.ceiling_usd):
            if value is not None and (not math.isfinite(value) or value < 0):
                raise ValueError("cost values must be finite and nonnegative")


@dataclass(frozen=True)
class Fallback(Wire):
    from_route: str
    to_route: str
    reason: Problem
    estimate: CostEstimate


@dataclass(frozen=True)
class EvidenceRecord(Wire):
    id: OpaqueId
    kind: str
    producer: Producer
    options: dict[str, Any]
    status: Status
    references: tuple[Reference, ...] = ()
    data: dict[str, Any] | None = None
    fallbacks: tuple[Fallback, ...] = ()

    def to_dict(self):
        from .compact import pack, unpack
        value = super().to_dict()
        if self.kind in ("layer-selection", "region-attribution"):
            value["data"] = pack(unpack(self.data))
        return value

    @staticmethod
    def _wire_input(value):
        from .compact import unpack
        if isinstance(value, dict) and value.get("kind") in ("layer-selection", "region-attribution"):
            return {**value, "data": unpack(value.get("data"))}
        return value


@dataclass(frozen=True)
class EvidenceManifest(Wire):
    id: OpaqueId
    job_id: OpaqueId
    producer: Producer
    status: Status
    files: tuple[Artifact, ...] = ()
    records: tuple[Artifact, ...] = ()
    projections: tuple[Artifact, ...] = ()
    gaps: tuple[Gap, ...] = ()
    fallbacks: tuple[Fallback, ...] = ()
    schema: Literal["ai-transcribe-evidence/1"] = EVIDENCE_SCHEMA

    def __post_init__(self):
        if self.schema != EVIDENCE_SCHEMA:
            raise ValueError("unsupported evidence schema")
        require_kind(self.id, IdKind.BUNDLE)
        require_kind(self.job_id, IdKind.JOB)


def require_kind(identifier: OpaqueId, kind: IdKind):
    if identifier.kind is not kind:
        raise ValueError(f"expected {kind.value} identifier")


class Selection(str, Enum):
    SELECTED = "selected"
    NOT_SELECTED = "not-selected"
    UNKNOWN = "unknown"


class Classification(str, Enum):
    SPEECH = "speech"
    NON_SPEECH = "non_speech"
    UNCLASSIFIED = "unclassified"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class RegionLabel(Wire):
    label: str
    detector: Producer
    score: float

    def __post_init__(self):
        if not self.label or not math.isfinite(self.score) or not 0 <= self.score <= 1:
            raise ValueError("label requires a name and score in [0, 1]")


@dataclass(frozen=True)
class SpeechRegion(Wire):
    id: OpaqueId
    start: float
    end: float
    classification: Classification
    selection: Selection
    selection_reason: str
    labels: tuple[RegionLabel, ...] = ()

    def __post_init__(self):
        _interval(self.start, self.end)
        if len({label.label for label in self.labels}) != len(self.labels):
            raise ValueError("region labels form a set")


@dataclass(frozen=True)
class SpeechMap(Wire):
    id: OpaqueId
    duration: float
    producer: Producer
    references: tuple[Reference, ...]
    regions: tuple[SpeechRegion, ...]
    options: dict[str, Any] = field(default_factory=dict)

    def to_dict(self):
        from .compact import pack
        value = super().to_dict()
        if "source_segmentation_id" in self.options and "label_regions" in self.options:
            options = value["options"]
            shared = {key: options.pop(key) for key in ("label_regions", "active_labels", "disagreements") if key in options}
            options["label_regions_reference"] = {"path": f"records/{self.options['source_segmentation_id']}.json",
                                                  "sha256": str(Sha256.of(json_bytes(shared))), "fields": list(shared)}
        return pack(value)

    @staticmethod
    def _wire_input(value):
        from .compact import unpack
        return unpack(value)

    def __post_init__(self):
        require_kind(self.id, IdKind.SEGMENTATION)
        if not math.isfinite(self.duration) or self.duration < 0:
            raise ValueError("invalid duration")
        cursor = 0.0
        for region in self.regions:
            if region.start != cursor:
                raise ValueError("regions must cover the whole duration without overlaps")
            cursor = region.end
        if cursor != self.duration:
            raise ValueError("regions must cover the whole duration")


@dataclass(frozen=True)
class SampleClock(Wire):
    offset: float
    rate: float

    def __post_init__(self):
        if not math.isfinite(self.offset) or not math.isfinite(self.rate) or self.rate <= 0:
            raise ValueError("sample clock requires a finite offset and positive seconds per sample")

    def source_time(self, sample: int) -> float:
        if type(sample) is not int or sample < 0:
            raise ValueError("sample index must be a nonnegative integer")
        return self.offset + sample * self.rate


@dataclass(frozen=True)
class EngineLimits(Wire):
    engine: Producer
    max_input_seconds: float | None = None
    max_input_samples: int | None = None

    def __post_init__(self):
        if self.max_input_seconds is not None and (
            not math.isfinite(self.max_input_seconds) or self.max_input_seconds <= 0
        ):
            raise ValueError("engine duration limit must be finite and positive")
        if self.max_input_samples is not None and (
            type(self.max_input_samples) is not int or self.max_input_samples <= 0
        ):
            raise ValueError("engine sample limit must be a positive integer")


@dataclass(frozen=True)
class PlanInterval(Wire):
    id: str
    region_id: OpaqueId
    core_start: float
    core_end: float
    input_start: float
    input_end: float
    parent_id: str | None = None

    def __post_init__(self):
        _interval(self.core_start, self.core_end)
        if (not self.id or not math.isfinite(self.input_start) or not math.isfinite(self.input_end)
                or not 0 <= self.input_start <= self.core_start < self.core_end <= self.input_end):
            raise ValueError("plan interval requires ordered core and input bounds")

    def owns_word(self, start: float, end: float) -> bool:
        return self.core_start <= (start + end) / 2 < self.core_end

    def worker_chunk(self) -> dict[str, Any]:
        return {key: getattr(self, key) for key in
                ("id", "core_start", "core_end", "input_start", "input_end")}


@dataclass(frozen=True)
class ChunkPlan(Wire):
    id: OpaqueId
    segmentation_id: OpaqueId
    producer: Producer
    references: tuple[Reference, ...]
    options: dict[str, Any]
    engine_limits: EngineLimits
    reference_sha256: Sha256
    sample_rate: int
    samples: int
    clock: SampleClock
    chunks: tuple[PlanInterval, ...]
    parents: tuple[PlanInterval, ...] = ()

    def __post_init__(self):
        require_kind(self.id, IdKind.PLAN)
        require_kind(self.segmentation_id, IdKind.SEGMENTATION)
        if (type(self.sample_rate) is not int or self.sample_rate <= 0
                or type(self.samples) is not int or self.samples <= 0):
            raise ValueError("plan requires a positive reference rate and sample count")
        if len({chunk.id for chunk in (*self.chunks, *self.parents)}) != len(self.chunks) + len(self.parents):
            raise ValueError("plan interval IDs must be unique")
        if any(left.core_end > right.core_start for left, right in zip(self.chunks, self.chunks[1:])):
            raise ValueError("chunk cores must be ordered and non-overlapping")
        for chunk in (*self.chunks, *self.parents):
            if chunk.input_end > self.samples / self.sample_rate:
                raise ValueError("plan interval exceeds reference samples")
            if any(not math.isclose(bound * self.sample_rate, round(bound * self.sample_rate),
                                    abs_tol=1e-6, rel_tol=0)
                   for bound in (chunk.core_start, chunk.core_end, chunk.input_start, chunk.input_end)):
                raise ValueError("plan interval bounds must lie on reference samples")
        for chunk in self.chunks:
            count = round(chunk.input_end * self.sample_rate) - round(chunk.input_start * self.sample_rate)
            if ((self.engine_limits.max_input_samples is not None and count > self.engine_limits.max_input_samples)
                    or (self.engine_limits.max_input_seconds is not None
                        and count / self.sample_rate > self.engine_limits.max_input_seconds)):
                raise ValueError("chunk input exceeds recorded engine limits")
        parents = {parent.id: parent for parent in self.parents}
        if any(parent.parent_id is not None for parent in self.parents):
            raise ValueError("subdivision parents must be root intervals")
        for chunk in self.chunks:
            if chunk.parent_id is not None and chunk.parent_id not in parents:
                raise ValueError("child interval requires its recorded parent")
        for parent in self.parents:
            children = tuple(chunk for chunk in self.chunks if chunk.parent_id == parent.id)
            cursor = parent.core_start
            for child in children:
                if (child.region_id != parent.region_id or child.core_start != cursor
                        or child.input_start < parent.input_start or child.input_end > parent.input_end):
                    raise ValueError("children must cover the parent without changing its region")
                cursor = child.core_end
            if not children or cursor != parent.core_end:
                raise ValueError("children must cover their recorded parent")


class TimingOrigin(str, Enum):
    ENGINE = "engine"
    CLOUD_WORD = "native-cloud-word"
    CLOUD_WORD_DERIVED = "cloud-word-derived"
    CLOUD_SEGMENT = "cloud-segment"
    ALIGNED = "aligned"
    INTERPOLATED = "interpolated"
    CHUNK_ONLY = "chunk-only"
    UNTIMED = "untimed"


class CoverageState(str, Enum):
    NOT_SELECTED = "not-selected"
    TRANSCRIBED_EMPTY = "transcribed-empty"
    FAILED = "failed"
    NOT_ATTEMPTED = "not-attempted"
    CLASSIFICATION_UNKNOWN = "classification-unknown"


def _interval(start, end):
    if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start:
        raise ValueError("invalid interval")


@dataclass(frozen=True)
class TranscriptHeader(Wire):
    id: OpaqueId
    job_id: OpaqueId
    producer: Producer
    references: tuple[Reference, ...]
    segmentation_id: OpaqueId
    plan_id: OpaqueId
    options: dict[str, Any]
    schema: Literal["ai-transcribe-transcript/1", "ai-transcribe-transcript/2"] = TRANSCRIPT_SCHEMA
    kind: Literal["header"] = "header"

    def to_dict(self):
        from .compact import pack
        value = super().to_dict()
        if self.schema == "ai-transcribe-transcript/2" and "source_units" in self.options:
            value["options"]["source_units"] = pack(self.options["source_units"])
        return value

    @staticmethod
    def _wire_input(value):
        from .compact import unpack
        if isinstance(value, dict) and value.get("schema") == "ai-transcribe-transcript/2":
            options = value.get("options")
            if isinstance(options, dict) and "source_units" in options:
                return {**value, "options": {**options, "source_units": unpack(options["source_units"])}}
        return value

    def __post_init__(self):
        if self.schema not in (TRANSCRIPT_SCHEMA, "ai-transcribe-transcript/2") or self.kind != "header":
            raise ValueError("unsupported transcript header")
        for identifier, kind in ((self.id, IdKind.PROJECTION), (self.job_id, IdKind.JOB),
                                 (self.segmentation_id, IdKind.SEGMENTATION), (self.plan_id, IdKind.PLAN)):
            require_kind(identifier, kind)


@dataclass(frozen=True)
class TranscriptWord(Wire):
    text: str
    start: float | None
    end: float | None
    timing_origin: TimingOrigin

    def __post_init__(self):
        _timing(self.start, self.end, self.timing_origin)


def _timing(start, end, origin):
    if origin is TimingOrigin.UNTIMED:
        if start is not None or end is not None:
            raise ValueError("untimed text has no interval")
    elif start is None or end is None:
        raise ValueError("timed text requires an interval")
    else:
        if not math.isfinite(start) or not math.isfinite(end) or end < start:
            raise ValueError("invalid source-time interval")


@dataclass(frozen=True)
class Utterance(Wire):
    id: OpaqueId
    text: str
    start: float | None
    end: float | None
    timing_origin: TimingOrigin
    references: tuple[Reference, ...]
    region_ids: tuple[OpaqueId, ...]
    words: tuple[TranscriptWord, ...] = ()
    labels: tuple[RegionLabel, ...] = ()
    speaker: str | None = None
    kind: Literal["utterance"] = "utterance"
    label_set: str | None = None
    reference_set: str | None = None

    def to_dict(self):
        value = _encode(replace(self, labels=() if self.label_set else self.labels,
                                references=() if self.reference_set else self.references))
        if self.label_set is None:
            del value["label_set"]
        else:
            value["labels"] = []
        if self.reference_set is None:
            del value["reference_set"]
        return value

    def __post_init__(self):
        if self.kind != "utterance":
            raise ValueError("expected utterance")
        require_kind(self.id, IdKind.RECORD)
        _timing(self.start, self.end, self.timing_origin)


@dataclass(frozen=True)
class Coverage(Wire):
    id: OpaqueId
    start: float
    end: float
    state: CoverageState
    references: tuple[Reference, ...]
    reason: str
    kind: Literal["coverage"] = "coverage"
    decision: dict[str, Any] | None = None

    def to_dict(self):
        value = super().to_dict()
        if self.decision is None:
            del value["decision"]
        return value

    def __post_init__(self):
        if self.kind != "coverage":
            raise ValueError("expected coverage")
        require_kind(self.id, IdKind.RECORD)
        if not math.isfinite(self.start) or not math.isfinite(self.end) or self.end <= self.start:
            raise ValueError("invalid source-time interval")


@dataclass(frozen=True)
class ReviewFlag(Wire):
    id: OpaqueId
    utterance_id: OpaqueId | None
    producer: Producer
    reason: str
    references: tuple[Reference, ...]
    kind: Literal["review-flag"] = "review-flag"
    coverage_id: OpaqueId | None = None

    def to_dict(self):
        value = super().to_dict()
        if self.coverage_id is None:
            del value["coverage_id"]
        return value

    def __post_init__(self):
        if self.kind != "review-flag":
            raise ValueError("expected review flag")
        require_kind(self.id, IdKind.RECORD)
        if (self.utterance_id is None) == (self.coverage_id is None):
            raise ValueError("review flag requires one utterance or coverage subject")
        require_kind(self.utterance_id or self.coverage_id, IdKind.RECORD)


@dataclass(frozen=True)
class Receipt(Wire):
    id: OpaqueId
    job_id: OpaqueId
    operation_key: str
    request_sha256: Sha256

    def __post_init__(self):
        require_kind(self.id, IdKind.RECEIPT)
        require_kind(self.job_id, IdKind.JOB)


@dataclass(frozen=True)
class ProviderEnvelope(Wire):
    operation: str
    job_id: OpaqueId | None = None
    receipt: Receipt | None = None
    status: Status | None = None
    handles: tuple[Reference, ...] = ()
    counts: dict[str, int] | None = None
    problems: tuple[Problem, ...] = ()
    schema: Literal["ai-transcribe-provider/1"] = PROVIDER_SCHEMA
    data: dict[str, Any] | None = None

    def __post_init__(self):
        if self.schema != PROVIDER_SCHEMA:
            raise ValueError("unsupported provider schema")
        if self.job_id is not None:
            require_kind(self.job_id, IdKind.JOB)
        if self.receipt is not None and self.receipt.job_id != self.job_id:
            raise ValueError("receipt and envelope job identifiers differ")
