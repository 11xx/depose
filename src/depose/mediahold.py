"""Explicit, segregated consumer deposits and verified subject reads through mediahold's CLI contract."""
from __future__ import annotations

import base64
import errno
import fcntl
import hashlib
import json
import os
import re
import selectors
import shutil
import stat
import subprocess
import tempfile
import time
import uuid
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from . import _durability as disk
from .domain import Sha256, json_bytes
from .settings import resolve_strict
from .stage_tools import ByteObservation, invalid, json_object, observe as _REAL_OBSERVE, run as run_tool, subprocess_runner

_TOKEN = re.compile(r"[A-Za-z0-9_-]{1,128}")
_OPERATION_KEY = re.compile(r"[A-Za-z0-9_.:-]{1,128}")
_REAL_SUBPROCESS_RUN = subprocess.run
LEGACY_CALLER_ID = "ai-transcribe"
CANONICAL_CALLER_ID = "depose"
ALLOWED_CALLER_IDS = frozenset({LEGACY_CALLER_ID, CANONICAL_CALLER_ID})
DEFAULT_WRITE_CALLER_ID = CANONICAL_CALLER_ID
SOURCE_NAMESPACES = (
    ("depose", "sources"),
    ("ai-transcribe", "sources"),
)
DEFAULT_SOURCE_NAMESPACE = ("depose", "sources")
TRANSCRIPT_NAMESPACE = ("depose", "transcripts")
CONSUMER_NAMESPACES = frozenset({
    ("ai-transcribe", "sources"),
    ("depose", "sources"),
    ("depose", "transcripts"),
})
WRITE_INTENT_SCHEMA = "depose-mediahold-write-intent/1"
_ADMINISTRATIVE_TREES = frozenset({
    ".locks", ".staging", ".streams", "imports", "operations", "profiles",
    "receipts", "removals", "streams", "transfers", "transformations", "views",
})
_ARCHIVE_MAX_BYTES = 1024 * 1024
_SELECTION_MAX_BYTES = 64 * 1024 * 1024
_SELECTION_TOTAL_MAX_BYTES = 64 * 1024 * 1024
_RESOLVE_MAX_BYTES = 64 * 1024 * 1024
_RESOLVE_MAX_STDERR = 1024 * 1024
_SUBJECT_COMPONENT_MAX_BYTES = 149
_FICLONE = 0x40049409
_SAFE_SUFFIX = re.compile(r"\.[a-z0-9]{1,12}")
_DUB_RE = re.compile(r"\b(?:dubbed|dub|auto-dubbed|audio description|descriptive)\b", re.I)
_DISALLOWED_DEMUXERS = frozenset({
    "hls", "applehttp", "dash", "concat", "sdp", "rtsp", "rtp", "rtmp", "rtmps", "rtmpt", "rtmpte", "rtmpts",
})
_UNDEFINED_LANGS = frozenset({"", "und", "unk", "unknown", "none", "zxx", "qaa"})
_ISO639_TO_1 = {
    "afr": "af", "alb": "sq", "sqi": "sq", "amh": "am", "ara": "ar", "arm": "hy", "hye": "hy",
    "asm": "as", "aze": "az", "baq": "eu", "eus": "eu", "bel": "be", "ben": "bn", "bod": "bo",
    "tib": "bo", "bos": "bs", "bul": "bg", "bur": "my", "mya": "my", "cat": "ca", "ces": "cs",
    "cze": "cs", "chi": "zh", "zho": "zh", "cmn": "zh", "yue": "zh", "cym": "cy", "wel": "cy",
    "dan": "da", "deu": "de", "ger": "de", "dut": "nl", "nld": "nl", "ell": "el", "gre": "el",
    "eng": "en", "est": "et", "fas": "fa", "per": "fa", "fil": "tl", "fin": "fi", "fra": "fr",
    "fre": "fr", "geo": "ka", "kat": "ka", "gle": "ga", "glg": "gl", "guj": "gu", "hau": "ha",
    "heb": "he", "hin": "hi", "hrv": "hr", "hun": "hu", "ibo": "ig", "ice": "is", "isl": "is",
    "in": "id", "ind": "id", "ita": "it", "iw": "he", "jav": "jv", "ji": "yi", "jpn": "ja",
    "kan": "kn", "kaz": "kk", "khm": "km", "kor": "ko", "kur": "ku", "lao": "lo", "lat": "la",
    "lav": "lv", "lit": "lt", "mac": "mk", "mkd": "mk", "mal": "ml", "mar": "mr", "may": "ms",
    "msa": "ms", "mlt": "mt", "mon": "mn", "nep": "ne", "nob": "no", "nno": "no", "nor": "no",
    "ori": "or", "pan": "pa", "pol": "pl", "por": "pt", "pus": "ps", "ron": "ro", "rum": "ro",
    "rus": "ru", "sin": "si", "slk": "sk", "slo": "sk", "slv": "sl", "som": "so", "spa": "es",
    "srp": "sr", "sun": "su", "swa": "sw", "swe": "sv", "tam": "ta", "tel": "te", "tgl": "tl",
    "tha": "th", "tur": "tr", "ukr": "uk", "urd": "ur", "uzb": "uz", "vie": "vi", "xho": "xh",
    "yid": "yi", "yor": "yo", "zul": "zu",
}
_AUDIO_CODEC_ALIASES = {
    "opus": "opus", "libopus": "opus", "a_opus": "opus",
    "aac": "aac", "mp4a": "aac", "a_aac": "aac",
    "vorbis": "vorbis", "libvorbis": "vorbis", "a_vorbis": "vorbis",
    "mp3": "mp3", "libmp3lame": "mp3", "a_mpeg/l3": "mp3", "mp4a.69": "mp3", "mp4a.6b": "mp3",
    "flac": "flac", "a_flac": "flac",
    "ac3": "ac3", "ac-3": "ac3", "a_ac3": "ac3",
    "eac3": "eac3", "ec-3": "eac3", "e-ac-3": "eac3", "a_eac3": "eac3",
    "alac": "alac", "a_alac": "alac",
    "dts": "dts", "a_dts": "dts",
    "amr_nb": "amr_nb", "samr": "amr_nb",
    "amr_wb": "amr_wb", "sawb": "amr_wb",
}
_VIDEO_IDENTITY_FIELDS = (
    "id", "extractor", "extractor_key", "title", "fulltitle",
    "uploader", "uploader_id", "channel", "channel_id",
    "upload_date", "timestamp", "release_timestamp", "epoch",
    "duration", "webpage_url", "original_url", "webpage_url_domain",
)
_AUDIO_FORMAT_FIELDS = (
    "format", "format_note", "language", "language_preference",
    "abr", "asr", "audio_channels", "tbr", "filesize", "filesize_approx", "protocol",
)


class HoldUnavailable(ValueError):
    pass


class CustodyError(ValueError):
    pass


def _closed(value, required, optional=()):
    if not isinstance(value, dict) or set(required) - value.keys() or value.keys() - set(required) - set(optional):
        raise ValueError("invalid mediahold document fields")


def _json(body):
    def unique(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError("duplicate mediahold JSON key")
            value[key] = item
        return value
    def constant(value):
        raise ValueError("non-finite mediahold JSON number")
    return json.loads(body, object_pairs_hook=unique, parse_constant=constant)


def request_digest(request):
    body = {key: value for key, value in request.items() if key != "operation_id"}
    encoded = (json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()
    return hashlib.sha256(encoded).hexdigest()


def encode_component(value: str, *, case_sensitive: bool = True) -> str:
    """Encode a subject or rendition path component using mediahold's reversible component rules."""
    if not isinstance(value, str) or not value or len(value.encode("utf-8")) > _SUBJECT_COMPONENT_MAX_BYTES:
        raise ValueError("invalid mediahold identity component")
    if _TOKEN.fullmatch(value) and (case_sensitive or value == value.lower()):
        return value
    return "~" + base64.b32encode(value.encode("utf-8")).decode("ascii").rstrip("=").lower()


def validate_subject(subject: Any, *, allowed_namespaces=None, expected_native_id: str | None = None) -> dict[str, str]:
    """Validate a structured mediahold subject against optional namespace and native_id bounds."""
    _closed(subject, {"platform", "kind", "native_id"})
    parts = {}
    for label in ("platform", "kind", "native_id"):
        value = subject[label]
        if (not isinstance(value, str) or not value or value in (".", "..")
                or any(ch in value for ch in ("\x00", "\n", "\r", "/"))
                or len(value.encode("utf-8")) > _SUBJECT_COMPONENT_MAX_BYTES):
            raise ValueError(f"invalid mediahold subject {label}")
        parts[label] = value
    namespace = (parts["platform"], parts["kind"])
    if allowed_namespaces is not None:
        if namespace not in allowed_namespaces:
            raise ValueError(
                f"mediahold subject namespace {parts['platform']}/{parts['kind']} is outside declared namespaces"
            )
        if namespace in CONSUMER_NAMESPACES:
            Sha256.parse(parts["native_id"])
    if expected_native_id is not None and parts["native_id"] != expected_native_id:
        raise ValueError("mediahold subject native_id differs from expected digest")
    return parts


def source_subject(sha256: str | Sha256, *, namespace: tuple[str, str] | None = None) -> dict[str, str]:
    """Build a digest-bound mediahold source subject in one of the declared source namespaces."""
    chosen = DEFAULT_SOURCE_NAMESPACE if namespace is None else namespace
    if chosen not in SOURCE_NAMESPACES:
        raise ValueError(f"unsupported mediahold source namespace: {chosen!r}")
    digest = str(Sha256.parse(str(sha256)))
    return {"platform": chosen[0], "kind": chosen[1], "native_id": digest}


def transcript_subject(sha256: str | Sha256) -> dict[str, str]:
    """Build a digest-bound mediahold transcript subject under `depose/transcripts/<sha256>`."""
    digest = str(Sha256.parse(str(sha256)))
    return {"platform": TRANSCRIPT_NAMESPACE[0], "kind": TRANSCRIPT_NAMESPACE[1], "native_id": digest}


def source_lookup_subjects(sha256: str | Sha256) -> list[dict[str, str]]:
    """Ordered read-only lookup subjects for a source digest: canonical depose first, legacy ai-transcribe second."""
    digest = str(Sha256.parse(str(sha256)))
    return [source_subject(digest, namespace=ns) for ns in SOURCE_NAMESPACES]


def subject_object_path(subject: dict[str, str], *, case_sensitive: bool = True) -> str:
    """Compute mediahold's canonical root-relative object prefix for `subject`."""
    validated = validate_subject(subject)
    platform = encode_component(validated["platform"], case_sensitive=case_sensitive)
    if platform in _ADMINISTRATIVE_TREES:
        raise ValueError("mediahold subject overlaps an administrative directory")
    kind = encode_component(validated["kind"], case_sensitive=case_sensitive)
    native_id = encode_component(validated["native_id"], case_sensitive=case_sensitive)
    return f"{platform}/{kind}/{native_id}"


def validate_locator_for_subject(locator: str, subject: dict[str, str], *, case_sensitive: bool = True,
                                 role: str | None = None, allowed_namespaces=None) -> str:
    """Validate that a managed relative locator stays strictly inside `subject`'s custody namespace."""
    validated = validate_subject(subject, allowed_namespaces=allowed_namespaces)
    if (not isinstance(locator, str) or not locator or "\x00" in locator or "\\" in locator
            or locator.startswith("/") or any(part in ("", ".", "..") for part in locator.split("/"))):
        raise ValueError("invalid managed locator")
    object_prefix = subject_object_path(validated, case_sensitive=case_sensitive)
    renditions = f"{object_prefix}/renditions/"
    captures = f"{object_prefix}/captures/"
    if role in ("media", "derivative"):
        if not locator.startswith(renditions) or len(locator) == len(renditions):
            raise ValueError("source lies outside its subject namespace")
    elif role in ("subtitle", "sidecar", "thumbnail", "extractor_output", "response"):
        if not locator.startswith(captures) or len(locator) == len(captures):
            raise ValueError("artifact lies outside its subject capture namespace")
    else:
        if not ((locator.startswith(renditions) and len(locator) > len(renditions))
                or (locator.startswith(captures) and len(locator) > len(captures))):
            raise ValueError("managed holding lies outside its subject namespace")
    return locator


@dataclass(frozen=True)
class WriteIdentity:
    """Immutable mediahold write identity persisted before dispatch for verbatim idempotent replay."""
    caller_id: str
    operation_key: str
    subject: dict[str, str]
    archive_id: str

    def __post_init__(self):
        if not isinstance(self.caller_id, str) or self.caller_id not in ALLOWED_CALLER_IDS:
            raise ValueError("invalid mediahold write caller_id")
        if not isinstance(self.operation_key, str) or not _OPERATION_KEY.fullmatch(self.operation_key):
            raise ValueError("invalid mediahold write operation_key")
        canonical_archive = _canonical_uuid(self.archive_id)
        validated_subject = validate_subject(self.subject, allowed_namespaces=CONSUMER_NAMESPACES)
        object.__setattr__(self, "archive_id", canonical_archive)
        object.__setattr__(self, "subject", validated_subject)

    def to_dict(self) -> dict[str, Any]:
        return {
            "archive_id": self.archive_id,
            "caller_id": self.caller_id,
            "operation_key": self.operation_key,
            "subject": dict(self.subject),
        }

    def intent_document(self, acquisition_id: str) -> dict[str, Any]:
        return {
            "schema": WRITE_INTENT_SCHEMA,
            "custodian": "mediahold",
            "acquisition_id": acquisition_id,
            **self.to_dict(),
        }

    @classmethod
    def from_dict(cls, value: Any, *, allowed_namespaces=CONSUMER_NAMESPACES) -> WriteIdentity:
        _closed(value, {"archive_id", "caller_id", "operation_key", "subject"})
        subject = validate_subject(value["subject"], allowed_namespaces=allowed_namespaces)
        return cls(
            caller_id=value["caller_id"],
            operation_key=value["operation_key"],
            subject=subject,
            archive_id=value["archive_id"],
        )

    @classmethod
    def from_intent_document(cls, value: Any, *, expected_acquisition_id: str | None = None,
                             allowed_namespaces=CONSUMER_NAMESPACES) -> WriteIdentity:
        _closed(value, {"schema", "custodian", "acquisition_id", "archive_id", "caller_id", "operation_key", "subject"})
        if value["schema"] != WRITE_INTENT_SCHEMA or value["custodian"] != "mediahold":
            raise ValueError("invalid mediahold write intent schema")
        acq_id = value["acquisition_id"]
        if not isinstance(acq_id, str) or not acq_id:
            raise ValueError("invalid mediahold write intent acquisition_id")
        if expected_acquisition_id is not None and acq_id != expected_acquisition_id:
            raise ValueError("mediahold write intent acquisition_id differs")
        return cls.from_dict(
            {k: value[k] for k in ("archive_id", "caller_id", "operation_key", "subject")},
            allowed_namespaces=allowed_namespaces,
        )


def _safe_deposit_extension(source_path: str) -> str:
    suffix = Path(source_path).suffix
    return suffix


def _validate_receipt_locator(locator: str, subject: dict[str, str], declared: dict[str, Any], *,
                              case_sensitive: bool, captured_at: str | None, acquisition_id: str) -> None:
    object_prefix = subject_object_path(subject, case_sensitive=case_sensitive)
    namespace = (subject["platform"], subject["kind"])
    role = declared["role"]
    extension = _safe_deposit_extension(declared["source_path"])
    if namespace in SOURCE_NAMESPACES:
        if role not in ("media", "derivative"):
            raise ValueError("source deposit requires media or derivative role")
        if declared["sha256"] != subject["native_id"]:
            raise ValueError("source artifact digest disagrees with subject native_id")
        child = encode_component(declared.get("child_id") or "self", case_sensitive=case_sensitive)
        format_id = encode_component(declared.get("format_id") or role, case_sensitive=case_sensitive)
        expected = f"{object_prefix}/renditions/{child}/{format_id}/{declared['sha256']}{extension}"
        if locator != expected:
            raise ValueError("source lies outside its subject namespace")
        return
    if namespace == TRANSCRIPT_NAMESPACE:
        if role not in ("subtitle", "sidecar", "extractor_output", "response"):
            raise ValueError("transcript deposit rejects media or derivative roles")
        area = "responses" if role == "response" else "sidecars"
        suffix = f"/{area}/{declared['artifact_id']}{extension}"
        if isinstance(captured_at, str) and captured_at:
            stamp = captured_at.replace("-", "").replace(":", "")
            acq = encode_component(acquisition_id, case_sensitive=case_sensitive)
            expected = f"{object_prefix}/captures/{stamp}-{acq}{suffix}"
            if locator != expected:
                raise ValueError("transcript artifact lies outside its subject namespace")
        else:
            captures_prefix = f"{object_prefix}/captures/"
            if not (locator.startswith(captures_prefix) and locator.endswith(suffix)
                    and len(locator) > len(captures_prefix) + len(suffix)):
                raise ValueError("transcript artifact lies outside its subject namespace")
        return
    raise ValueError(f"unsupported deposit namespace {subject['platform']}/{subject['kind']}")


def _open_no_symlink_components(root_fd: int, locator: str) -> None:
    """Verify every existing component along `locator` under `root_fd` is free of symlinks."""
    parts = locator.split("/")
    cur_fd = root_fd
    try:
        for index, part in enumerate(parts):
            try:
                st = os.lstat(part, dir_fd=cur_fd)
            except FileNotFoundError:
                return
            except OSError as exc:
                raise ValueError("holding escapes managed custody") from exc
            if stat.S_ISLNK(st.st_mode):
                raise ValueError("holding escapes managed custody")
            if index < len(parts) - 1:
                if not stat.S_ISDIR(st.st_mode):
                    raise ValueError("holding escapes managed custody")
                try:
                    next_fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=cur_fd)
                except OSError as exc:
                    raise ValueError("holding escapes managed custody") from exc
                if cur_fd != root_fd:
                    os.close(cur_fd)
                cur_fd = next_fd
    finally:
        if cur_fd != root_fd:
            os.close(cur_fd)


class Client:
    def __init__(self, config, *, invoke=None, caller_id: str | None = None):
        if config.get("custodian") != "mediahold":
            raise HoldUnavailable("No mediahold custodian is configured")
        chosen_caller = DEFAULT_WRITE_CALLER_ID if caller_id is None else caller_id
        if chosen_caller not in ALLOWED_CALLER_IDS:
            raise ValueError("unsupported mediahold caller_id")
        self.root = Path(config["root"])
        self.archive_id = config["archive_id"]
        self.caller_id = chosen_caller
        self.invoke = invoke or subprocess.run
        try:
            _, archive = read_archive(self.root, expected_archive_id=self.archive_id)
            self.case_sensitive = archive["case_sensitive"]
            resolved = self.execute("resolve", self.request("availability", [], requirements=[]))
            _closed(resolved, {"schema", "items"})
            if resolved != {"schema": "mediahold.resolve/1", "items": []}:
                raise ValueError("invalid availability result")
        except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
            raise HoldUnavailable("mediahold is unavailable: " + str(exc)) from exc

    def request(self, key, subjects, *, requirements=None, caller_id: str | None = None):
        chosen_caller = self.caller_id if caller_id is None else caller_id
        if chosen_caller not in ALLOWED_CALLER_IDS:
            raise ValueError("unsupported mediahold caller_id")
        return {"schema": "mediahold.request/1", "expected_archive_id": self.archive_id,
                "caller_id": chosen_caller, "operation_key": key, "subjects": subjects,
                "profile": None, "requirements": ["media"] if requirements is None else requirements, "bounds": {}}

    def execute(self, verb, request, *, statuses=(0,)):
        try:
            result = _run_bounded_command(
                ["mediahold", verb, "--root", str(self.root), "--request", "-", "--json"],
                input_bytes=json_bytes(request), timeout=30.0, invoke=self.invoke,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise HoldUnavailable(str(exc)) from exc
        except ValueError as exc:
            raise CustodyError(str(exc)) from exc
        if result.returncode not in statuses:
            if result.returncode in (4, 6):
                raise HoldUnavailable(f"mediahold {verb} unavailable (exit {result.returncode})")
            raise CustodyError(f"mediahold {verb} refused (exit {result.returncode})")
        try:
            envelope = _json(result.stdout)
            _closed(envelope, {"schema", "ok", "result"})
            if envelope["schema"] != "mediahold.result/1" or envelope["ok"] is not True:
                raise ValueError("invalid success envelope")
            return envelope["result"]
        except (ValueError, TypeError, KeyError, UnicodeError) as exc:
            raise CustodyError("mediahold returned an invalid result") from exc

    def locate(self, holding):
        _closed(holding, {"kind", "locator", "name", "verified_at"}, {"shared_with"})
        locator = holding["locator"]
        if (not isinstance(locator, str) or not locator or "\x00" in locator or "\\" in locator
                or locator.startswith("/") or any(p in ("", ".", "..") for p in locator.split("/"))):
            raise ValueError("invalid managed locator")
        path = self.root / locator
        if holding["kind"] != "managed" or holding["name"] is not None or not path.resolve().is_relative_to(self.root.resolve()):
            raise ValueError("holding escapes managed custody")
        root_fd = disk.open_directory(resolve_strict(self.root))
        try:
            _open_no_symlink_components(root_fd, locator)
        finally:
            os.close(root_fd)
        shared = holding.get("shared_with")
        if shared is not None:
            if (not isinstance(shared, str) or not shared or "\x00" in shared or "\\" in shared
                    or shared.startswith("/") or any(p in ("", ".", "..") for p in shared.split("/"))):
                raise ValueError("invalid shared holding locator")
        return path

    def validate_receipt_artifacts(self, receipt, request, *, allowed_namespaces=None) -> list[dict[str, Any]]:
        namespaces = CONSUMER_NAMESPACES if allowed_namespaces is None else frozenset(allowed_namespaces)
        _closed(receipt, {"schema", "archive_id", "operation_id", "caller_id", "operation_key", "request_digest",
                          "committed_at", "acquisitions", "profile_digest", "outcomes", "artifacts"})
        if (request.get("caller_id") not in ALLOWED_CALLER_IDS
                or not isinstance(request.get("subjects"), list) or len(request["subjects"]) != 1
                or not isinstance(request.get("deposit"), list) or len(request["deposit"]) != 1):
            raise ValueError("conflicting mediahold receipt")
        if (receipt["schema"] != "mediahold.receipt/1" or receipt["archive_id"] != self.archive_id
                or receipt["caller_id"] != request["caller_id"] or receipt["operation_key"] != request["operation_key"]
                or receipt["request_digest"] != request_digest(request) or receipt["profile_digest"] is not None
                or not isinstance(receipt["operation_id"], str) or not _TOKEN.fullmatch(receipt["operation_id"])
                or not isinstance(receipt["acquisitions"], list) or len(receipt["acquisitions"]) != 1
                or any(not isinstance(a, str) or not _TOKEN.fullmatch(a) for a in receipt["acquisitions"])):
            raise ValueError("conflicting mediahold receipt")
        for timestamp in (receipt["committed_at"],):
            if not isinstance(timestamp, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?Z", timestamp):
                raise ValueError("invalid receipt timestamp")
            datetime.fromisoformat(timestamp)
        subject = validate_subject(request["subjects"][0], allowed_namespaces=namespaces)
        entry = request["deposit"][0]
        if not isinstance(entry, dict) or not isinstance(entry.get("artifacts"), list) or not entry["artifacts"]:
            raise ValueError("conflicting mediahold receipt")
        if "subject" in entry and entry["subject"] != subject:
            raise ValueError("deposit subject differs from request subject")
        if not isinstance(receipt["outcomes"], list) or len(receipt["outcomes"]) != 1:
            raise ValueError("deposit did not satisfy requested custody")
        [outcome] = receipt["outcomes"]
        _closed(outcome, {"subject", "status", "coverage", "failures"})
        coverage = outcome["coverage"]
        _closed(coverage, {"fulfilled", "missing", "unknown"})
        expected_fulfilled = list(request.get("requirements", []))
        fulfilled = coverage["fulfilled"]
        if (outcome["subject"] != subject or outcome["status"] != "satisfied"
                or outcome["failures"] != [] or coverage["missing"] != [] or coverage["unknown"] != []
                or not isinstance(fulfilled, list) or len(fulfilled) != len(expected_fulfilled)
                or set(fulfilled) != set(expected_fulfilled)):
            raise ValueError("deposit did not satisfy media custody")
        declared_list = entry["artifacts"]
        if not isinstance(receipt["artifacts"], list) or len(receipt["artifacts"]) != len(declared_list):
            raise ValueError("receipt differs from declared source")
        by_id = {}
        for declared in declared_list:
            art_id = declared.get("artifact_id")
            if not isinstance(art_id, str) or not art_id or art_id in by_id:
                raise ValueError("invalid declared deposit artifact_id")
            by_id[art_id] = declared
        validated_artifacts = []
        seen_ids: set[str] = set()
        acquisition_id = receipt["acquisitions"][0]
        captured_at = entry.get("captured_at")
        for artifact in receipt["artifacts"]:
            _closed(artifact, {"artifact_id", "child_id", "role", "format_id", "container", "streams", "size", "sha256",
                               "holding", "derived_from"}, {"provenance", "presentation"})
            art_id = artifact["artifact_id"]
            if art_id not in by_id or art_id in seen_ids:
                raise ValueError("receipt differs from declared source")
            seen_ids.add(art_id)
            declared = by_id[art_id]
            if type(artifact["size"]) is not int or artifact["size"] < 0:
                raise ValueError("invalid receipt size")
            expected_derived = declared.get("derived_from", [])
            if (any(artifact.get(k) != v for k, v in declared.items() if k not in ("source_path", "derived_from"))
                    or artifact["derived_from"] != expected_derived
                    or artifact.get("provenance") != declared.get("provenance")
                    or artifact.get("presentation") != declared.get("presentation")):
                raise ValueError("receipt differs from declared source")
            Sha256.parse(artifact["sha256"])
            if not isinstance(artifact["derived_from"], list) or any(
                not isinstance(d, str) or not Sha256.parse(d) for d in artifact["derived_from"]
            ):
                raise ValueError("invalid receipt derived_from digest")
            self.locate(artifact["holding"])
            _validate_receipt_locator(
                artifact["holding"]["locator"], subject, declared,
                case_sensitive=self.case_sensitive, captured_at=captured_at, acquisition_id=acquisition_id,
            )
            validated_artifacts.append(artifact)
        return validated_artifacts

    def validate_receipt(self, receipt, request, *, allowed_namespaces=None):
        artifacts = self.validate_receipt_artifacts(receipt, request, allowed_namespaces=allowed_namespaces)
        if len(artifacts) != 1:
            raise ValueError("receipt differs from declared source")
        return artifacts[0]

    def verify(self, request, artifact, *, allowed_namespaces=None):
        namespaces = CONSUMER_NAMESPACES if allowed_namespaces is None else frozenset(allowed_namespaces)
        artifacts = [artifact] if isinstance(artifact, dict) else list(artifact)
        if not artifacts:
            raise CustodyError("mediahold returned invalid or unverified custody: no artifacts to verify")
        try:
            subject = validate_subject(request["subjects"][0], allowed_namespaces=namespaces)
            verify_caller = request.get("caller_id", self.caller_id)
            verified = self.execute(
                "verify",
                self.request("verify:" + request_digest(request), request["subjects"],
                             requirements=[], caller_id=verify_caller),
                statuses=(0, 5),
            )
            _closed(verified, {"schema", "ok", "holdings", "issues"})
            if (verified["schema"] != "mediahold.verify/1" or type(verified["ok"]) is not bool
                    or not isinstance(verified["issues"], list) or not isinstance(verified["holdings"], list)
                    or not verified["holdings"]):
                raise ValueError("custody verification failed")
            from . import stage_tools
            for item in artifacts:
                selected = [h for h in verified["holdings"] if h["locator"] == item["holding"]["locator"]]
                if not selected or not all(
                    h["availability"] == "present" and h["artifact_id"] == item["artifact_id"]
                    and h["kind"] == "managed" and h["name"] is None and h["sha256"] == item["sha256"]
                    and type(h["size"]) is int and h["size"] == item["size"]
                    for h in selected
                ):
                    raise ValueError("verification omitted or rejected deposited bytes")
                expected_obs = ByteObservation(Sha256.parse(item["sha256"]), item["size"])
                try:
                    located = verify_managed_holding_in_archive(
                        self.root, item["holding"], expected_obs,
                        expected_archive_id=self.archive_id, strict_fields=True,
                        expected_subject=subject, allowed_namespaces=namespaces, role=item.get("role"),
                    )
                except ValueError as exc:
                    if "size mismatch" in str(exc) or "SHA-256 mismatch" in str(exc):
                        raise ValueError("custody bytes differ from receipt") from exc
                    raise
                if stage_tools.observe is not _REAL_OBSERVE:
                    actual = stage_tools.observe(located)
                    if str(actual.sha256) != item["sha256"] or actual.bytes != item["size"]:
                        raise ValueError("custody bytes differ from receipt")
            return verified
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise CustodyError("mediahold returned invalid or unverified custody: " + str(exc)) from exc

    def deposit(self, request, *, allowed_namespaces=None):
        self.deposit_started = True
        try:
            receipt = self.execute("deposit", request)
            artifacts = self.validate_receipt_artifacts(receipt, request, allowed_namespaces=allowed_namespaces)
            target = artifacts[0] if len(artifacts) == 1 else artifacts
            return receipt, self.verify(request, target, allowed_namespaces=allowed_namespaces)
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            if isinstance(exc, HoldUnavailable):
                raise
            raise CustodyError("mediahold returned invalid or unverified custody: " + str(exc)) from exc

    def find_source_holding(self, expected: ByteObservation, *,
                            allowed_namespaces=SOURCE_NAMESPACES) -> dict[str, Any] | None:
        """Read-only dual-identity lookup for an already-held source in this archive.

        Checks declared source namespaces in priority order (`depose/sources/<sha256>`, then
        `ai-transcribe/sources/<sha256>`), verifying archive UUID, subject/locator prefix,
        O_NOFOLLOW containment, byte length, and streaming SHA-256. Never silently ignores
        corruption on the chosen or only matching holding.
        """
        ordered_namespaces = tuple(allowed_namespaces)
        if not ordered_namespaces or any(ns not in SOURCE_NAMESPACES for ns in ordered_namespaces):
            raise ValueError("source lookup requires declared source namespaces")
        subjects = [source_subject(expected.sha256, namespace=ns) for ns in ordered_namespaces]
        root_fd: int | None = None
        try:
            root_real, root_fd, archive = open_archive(self.root, expected_archive_id=self.archive_id)
            case_sensitive = archive["case_sensitive"]
            resolved = self.execute(
                "resolve",
                self.request(f"resolve-source:{expected.sha256}", subjects, requirements=["media"]),
                statuses=(0, 4),
            )
            _closed(resolved, {"schema", "items"}, {"archive_id"})
            if resolved["schema"] != "mediahold.resolve/1":
                raise ValueError("unsupported mediahold resolve schema")
            if "archive_id" in resolved and resolved["archive_id"] != self.archive_id:
                raise ValueError("mediahold resolve archive_id mismatch")
            _read_archive_from_fd(root_fd, expected_archive_id=self.archive_id)
            read_archive(root_real, expected_archive_id=self.archive_id)
            items = resolved["items"]
            if not isinstance(items, list):
                raise ValueError("mediahold resolve returned invalid items")
            requested_keys = {(s["platform"], s["kind"], s["native_id"]): s for s in subjects}
            items_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
            for item in items:
                _closed(item, {"subject", "captures"}, {"found", "object"})
                subj = validate_subject(item["subject"], allowed_namespaces=ordered_namespaces,
                                        expected_native_id=str(expected.sha256))
                key = (subj["platform"], subj["kind"], subj["native_id"])
                if key not in requested_keys or key in items_by_key:
                    raise ValueError("mediahold resolve returned an unexpected or duplicate subject")
                if not isinstance(item["captures"], list):
                    raise ValueError("mediahold resolve item requires a captures list")
                items_by_key[key] = item

            def capture_rank(cap: dict[str, Any]):
                outcome = cap.get("outcome")
                satisfied = isinstance(outcome, dict) and outcome.get("status") == "satisfied"
                return (str(cap.get("captured_at") or ""), satisfied, str(cap.get("acquisition_id") or ""))

            for subj in subjects:
                key = (subj["platform"], subj["kind"], subj["native_id"])
                item = items_by_key.get(key)
                if item is None:
                    continue
                captures = item["captures"]
                if not captures:
                    continue
                validated_captures = []
                for capture in captures:
                    if not isinstance(capture, dict):
                        raise ValueError("invalid mediahold capture document")
                    if "object" in capture and capture["object"] != subj:
                        raise ValueError("capture object disagrees with requested subject")
                    acq_id = capture.get("acquisition_id")
                    if not isinstance(acq_id, str) or not _TOKEN.fullmatch(acq_id):
                        raise ValueError("capture requires a valid acquisition_id")
                    if not isinstance(capture.get("artifacts"), list):
                        raise ValueError("capture requires an artifacts list")
                    validated_captures.append(capture)
                matching_candidates = []
                for capture in sorted(validated_captures, key=capture_rank, reverse=True):
                    for artifact in capture["artifacts"]:
                        if not isinstance(artifact, dict):
                            raise ValueError("invalid mediahold artifact document")
                        role = artifact.get("role")
                        if role not in ("media", "derivative"):
                            continue
                        if artifact.get("sha256") != str(expected.sha256) or type(artifact.get("size")) is not int or artifact["size"] != expected.bytes:
                            continue
                        art_id = artifact.get("artifact_id")
                        if not isinstance(art_id, str) or not _TOKEN.fullmatch(art_id):
                            raise ValueError("held source artifact requires a valid artifact_id")
                        holding = artifact.get("holding")
                        locator = validate_managed_holding(holding, strict_fields=True)
                        validate_locator_for_subject(
                            locator, subj, case_sensitive=case_sensitive,
                            role=role, allowed_namespaces=ordered_namespaces,
                        )
                        matching_candidates.append((capture, artifact, holding))
                if not matching_candidates:
                    continue
                capture, artifact, holding = matching_candidates[0]
                file_fd, _ = open_managed_holding(root_fd, holding, strict_fields=True)
                try:
                    verify_managed_fd(file_fd, expected.bytes, expected.sha256)
                finally:
                    os.close(file_fd)
                return {
                    "disposition": "held",
                    "hold_state": "verified",
                    "custodian": "mediahold",
                    "archive_id": self.archive_id,
                    "root": str(self.root),
                    "subject": subj,
                    "hold_acquisition_id": capture["acquisition_id"],
                    "artifact_id": artifact["artifact_id"],
                    "identity": expected.to_dict(),
                    "holding": dict(holding),
                    "shared_bytes": 0,
                }
            return None
        except HoldUnavailable:
            raise
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            raise CustodyError("mediahold source lookup failed: " + str(exc)) from exc
        finally:
            if root_fd is not None:
                os.close(root_fd)


@dataclass(frozen=True)
class HoldPin:
    """Exact held artifact identity pinned between discovery and execution."""
    archive_id: str
    acquisition_id: str
    artifact_id: str
    sha256: str
    size: int
    supplier_info_sha256: str | None = None


@dataclass(frozen=True)
class ResolvedHoldMedia:
    """Verified mediahold artifact selected for offline transcription."""
    root: Path
    archive_id: str
    subject: dict[str, str]
    subject_text: str
    acquisition_id: str
    artifact_id: str
    role: str
    format_id: str | None
    path: Path
    locator: str
    holding: dict[str, Any]
    content: ByteObservation
    captured_at: str | None
    canonical_url: str | None
    is_audio_only: bool
    supplier_info_bytes: bytes | None
    supplier_metadata: dict[str, Any]
    directory_metadata: dict[str, Any]
    yt_dlp_version: str | None
    selection_artifact: dict[str, Any] | None
    staged_path: Path | None = None
    expected_audio_codec: str | None = None
    expected_audio_language: tuple[str, ...] | None = None
    original_languages: tuple[tuple[str, ...], ...] = ()
    declared_language: tuple[str, ...] | None = None
    multi_audio_languages: bool = False

    @property
    def media_path(self) -> Path:
        return self.staged_path if self.staged_path is not None else self.path

    def pin(self) -> HoldPin:
        return HoldPin(
            archive_id=self.archive_id,
            acquisition_id=self.acquisition_id,
            artifact_id=self.artifact_id,
            sha256=str(self.content.sha256),
            size=self.content.bytes,
            supplier_info_sha256=(str(Sha256.of(self.supplier_info_bytes))
                                  if self.supplier_info_bytes is not None else None),
        )


def parse_subject(text: str) -> dict[str, str]:
    """Parse `platform/kind/native_id` into mediahold's structured subject object."""
    if not isinstance(text, str) or any(ch in text for ch in ("\x00", "\n", "\r")):
        raise ValueError("hold subject must be platform/kind/native_id")
    parts = text.split("/", 2)
    if len(parts) != 3 or any(not part or part in (".", "..") for part in parts):
        raise ValueError("hold subject must be platform/kind/native_id")
    for label, part in zip(("platform", "kind", "native_id"), parts):
        if len(part.encode("utf-8")) > _SUBJECT_COMPONENT_MAX_BYTES:
            raise ValueError(
                f"hold subject {label} exceeds mediahold's {_SUBJECT_COMPONENT_MAX_BYTES}-byte component limit"
            )
    platform, kind, native_id = parts
    return {"platform": platform, "kind": kind, "native_id": native_id}


def format_subject(subject: dict[str, str]) -> str:
    return f"{subject['platform']}/{subject['kind']}/{subject['native_id']}"


def _canonical_uuid(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("archive_id must be a canonical UUID")
    try:
        canonical = str(uuid.UUID(value))
    except ValueError as exc:
        raise ValueError("archive_id must be a canonical UUID") from exc
    if canonical != value:
        raise ValueError("archive_id must be a canonical UUID")
    return canonical


def _stat_stamp(st: os.stat_result) -> tuple[int, int, int, int, int]:
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _read_archive_from_fd(root_fd: int, *, expected_archive_id: str | None = None) -> dict[str, Any]:
    try:
        with os.fdopen(disk.open_regular(root_fd, "archive.json"), "rb") as stream:
            body = stream.read(_ARCHIVE_MAX_BYTES + 1)
    except OSError as exc:
        raise ValueError("hold root is missing a readable regular archive.json") from exc
    if len(body) > _ARCHIVE_MAX_BYTES:
        raise ValueError("archive.json exceeds maximum size")
    archive = _json(body)
    if (not isinstance(archive, dict) or archive.get("schema") != "mediahold.archive/2"
            or type(archive.get("case_sensitive")) is not bool):
        raise ValueError("unsupported or invalid mediahold archive.json")
    archive_id = _canonical_uuid(archive.get("archive_id"))
    if expected_archive_id is not None and archive_id != expected_archive_id:
        raise ValueError(f"mediahold archive UUID mismatch: expected {expected_archive_id}, got {archive_id}")
    return archive


def open_archive(root: Path | str, *, expected_archive_id: str | None = None) -> tuple[Path, int, dict[str, Any]]:
    """Resolve a mediahold root strictly, anchor an open directory fd, and verify archive.json."""
    try:
        root_real = resolve_strict(Path(root).expanduser())
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"hold root could not be resolved: {getattr(exc, 'strerror', None) or exc}") from exc
    try:
        root_fd = disk.open_directory(root_real)
    except OSError as exc:
        raise ValueError("hold root must be a readable directory") from exc
    try:
        archive = _read_archive_from_fd(root_fd, expected_archive_id=expected_archive_id)
    except BaseException:
        os.close(root_fd)
        raise
    return root_real, root_fd, archive


def read_archive(root: Path | str, *, expected_archive_id: str | None = None) -> tuple[Path, dict[str, Any]]:
    """Resolve a mediahold root strictly and verify its archive.json identity."""
    root_real, root_fd, archive = open_archive(root, expected_archive_id=expected_archive_id)
    os.close(root_fd)
    return root_real, archive


def validate_managed_holding(holding: Any, *, strict_fields: bool = True) -> str:
    """Validate managed holding fields and relative POSIX locator syntax."""
    if strict_fields:
        _closed(holding, {"kind", "locator", "name", "verified_at"}, {"shared_with"})
    elif not isinstance(holding, dict) or {"kind", "locator"} - holding.keys() or holding.keys() - {
        "kind", "locator", "name", "verified_at", "shared_with"
    }:
        raise ValueError("invalid managed locator")
    if holding["kind"] != "managed" or holding.get("name") is not None:
        raise ValueError("invalid managed locator")
    locator = holding["locator"]
    if (not isinstance(locator, str) or not locator or "\x00" in locator or "\\" in locator
            or locator.startswith("/") or any(part in ("", ".", "..") for part in locator.split("/"))):
        raise ValueError("invalid managed locator")
    shared = holding.get("shared_with")
    if shared is not None:
        if (not isinstance(shared, str) or not shared or "\x00" in shared or "\\" in shared
                or shared.startswith("/") or any(part in ("", ".", "..") for part in shared.split("/"))):
            raise ValueError("invalid shared holding locator")
    return locator


def open_managed_holding(root_fd: int, holding: Any, *, strict_fields: bool = True) -> tuple[int, str]:
    """Open a managed holding directly from `root_fd` with component-wise O_NOFOLLOW."""
    locator = validate_managed_holding(holding, strict_fields=strict_fields)
    parts = locator.split("/")
    cur_fd = root_fd
    try:
        for part in parts[:-1]:
            try:
                next_fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=cur_fd)
            except OSError as exc:
                if exc.errno == errno.ELOOP:
                    raise ValueError("managed locator escapes its root") from exc
                if exc.errno == errno.ENOTDIR:
                    try:
                        if stat.S_ISLNK(os.lstat(part, dir_fd=cur_fd).st_mode):
                            raise ValueError("managed locator escapes its root") from exc
                    except OSError:
                        pass
                raise ValueError(f"managed holding is missing or unreadable: {locator}") from exc
            if cur_fd != root_fd:
                os.close(cur_fd)
            cur_fd = next_fd
        try:
            file_fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd=cur_fd)
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise ValueError("managed locator escapes its root") from exc
            raise ValueError(f"managed holding is missing or unreadable: {locator}") from exc
        if cur_fd != root_fd:
            os.close(cur_fd)
            cur_fd = root_fd
        try:
            st = os.fstat(file_fd)
            if not stat.S_ISREG(st.st_mode):
                raise ValueError("managed holding must be a regular file")
        except BaseException:
            os.close(file_fd)
            raise
        return file_fd, locator
    except BaseException:
        if cur_fd != root_fd:
            os.close(cur_fd)
        raise


def verify_managed_fd(file_fd: int, expected_size: int, expected_digest: Sha256) -> ByteObservation:
    """Verify exact byte length and streaming SHA-256 directly on an open regular file descriptor."""
    os.lseek(file_fd, 0, os.SEEK_SET)
    before = os.fstat(file_fd)
    if not stat.S_ISREG(before.st_mode):
        raise ValueError("managed holding must be a regular file")
    digest = hashlib.sha256()
    length = 0
    limit = expected_size + 1
    while length < limit:
        chunk = os.read(file_fd, min(1024 * 1024, limit - length))
        if not chunk:
            break
        digest.update(chunk)
        length += len(chunk)
    after = os.fstat(file_fd)
    if _stat_stamp(before) != _stat_stamp(after):
        raise ValueError("held file changed during verification")
    if length != expected_size or after.st_size != expected_size:
        raise ValueError(f"held file size mismatch: expected {expected_size}, observed {after.st_size}")
    actual_digest = Sha256.parse(digest.hexdigest())
    if actual_digest != expected_digest:
        raise ValueError("held file SHA-256 mismatch")
    return ByteObservation(actual_digest, length)


def locate_managed_holding(root_real: Path, holding: Any, *, strict_fields: bool = True) -> Path:
    """Resolve a managed holding strictly inside `root_real` via component-wise O_NOFOLLOW."""
    root_fd = disk.open_directory(root_real)
    try:
        file_fd, locator = open_managed_holding(root_fd, holding, strict_fields=strict_fields)
        os.close(file_fd)
    finally:
        os.close(root_fd)
    return root_real / locator


def verify_managed_holding_in_archive(root: Path | str, holding: Any, expected: ByteObservation, *,
                                      expected_archive_id: str, strict_fields: bool = False,
                                      expected_subject: dict[str, str] | None = None,
                                      allowed_namespaces=None, role: str | None = None) -> Path:
    """Verify archive UUID, optional subject/locator prefix, symlink-free containment, exact size, and SHA-256."""
    locator = validate_managed_holding(holding, strict_fields=strict_fields)
    root_real, root_fd, archive = open_archive(root, expected_archive_id=expected_archive_id)
    try:
        if expected_subject is not None:
            validate_locator_for_subject(
                locator, expected_subject, case_sensitive=archive["case_sensitive"],
                role=role, allowed_namespaces=allowed_namespaces,
            )
        file_fd, locator = open_managed_holding(root_fd, holding, strict_fields=strict_fields)
        try:
            verify_managed_fd(file_fd, expected.bytes, expected.sha256)
        finally:
            os.close(file_fd)
    finally:
        os.close(root_fd)
    return root_real / locator


def _expected_artifact_identity(artifact: dict[str, Any]) -> tuple[int, Sha256]:
    expected_size = artifact.get("size")
    expected_sha = artifact.get("sha256")
    if type(expected_size) is not int or expected_size < 0:
        raise ValueError("invalid artifact byte size")
    if not isinstance(expected_sha, str):
        raise ValueError("invalid artifact SHA-256")
    return expected_size, Sha256.parse(expected_sha)


def verify_managed_file(root_real: Path, artifact: dict[str, Any], *, root_fd: int | None = None) -> tuple[Path, ByteObservation]:
    """Verify containment, exact byte length, and streaming SHA-256 of a managed holding."""
    expected_size, expected_digest = _expected_artifact_identity(artifact)
    owned_root = root_fd is None
    if owned_root:
        root_fd = disk.open_directory(root_real)
    try:
        file_fd, locator = open_managed_holding(root_fd, artifact.get("holding"))
        try:
            actual = verify_managed_fd(file_fd, expected_size, expected_digest)
        finally:
            os.close(file_fd)
    finally:
        if owned_root:
            os.close(root_fd)
    return root_real / locator, actual


@contextmanager
def hold_stage_directory(parent: Path | None = None):
    """Scoped private 0700 directory for verified held-media snapshots."""
    if parent is None:
        from .pipeline.scratch import current
        from .xdg import root as xdg_root
        parent = current() or (xdg_root("CACHE") / "hold-stage")
    parent = Path(parent)
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="hold-stage-", dir=parent) as directory:
        path = Path(directory)
        os.chmod(path, 0o700)
        yield path


def _safe_media_suffix(locator: str) -> str:
    suffix = Path(locator).suffix.lower()
    return suffix if _SAFE_SUFFIX.fullmatch(suffix) else ".bin"


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        if written <= 0:
            raise OSError("write made no progress")
        view = view[written:]


def stage_verified_fd(file_fd: int, locator: str, expected_size: int, expected_digest: Sha256,
                      stage_parent: Path) -> tuple[Path, ByteObservation]:
    """Materialize a privately-owned read-only snapshot from `file_fd` and verify its exact bytes."""
    stage_parent.mkdir(parents=True, exist_ok=True)
    private_dir = Path(tempfile.mkdtemp(prefix="hold-", dir=stage_parent))
    os.chmod(private_dir, 0o700)
    dst_path = private_dir / f"held{_safe_media_suffix(locator)}"
    dst_fd = None
    try:
        before = os.fstat(file_fd)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("managed holding must be a regular file")
        dst_fd = os.open(dst_path, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
        cloned = False
        try:
            fcntl.ioctl(dst_fd, _FICLONE, file_fd)
            cloned = True
        except OSError:
            cloned = False
        if cloned:
            actual = verify_managed_fd(dst_fd, expected_size, expected_digest)
        else:
            os.lseek(file_fd, 0, os.SEEK_SET)
            digest = hashlib.sha256()
            length = 0
            limit = expected_size + 1
            while length < limit:
                chunk = os.read(file_fd, min(1024 * 1024, limit - length))
                if not chunk:
                    break
                length += len(chunk)
                if length > expected_size:
                    break
                digest.update(chunk)
                _write_all(dst_fd, chunk)
            after = os.fstat(file_fd)
            if _stat_stamp(before) != _stat_stamp(after):
                raise ValueError("held file changed during verification")
            if length != expected_size or after.st_size != expected_size:
                raise ValueError(f"held file size mismatch: expected {expected_size}, observed {after.st_size}")
            dst_stat = os.fstat(dst_fd)
            if dst_stat.st_size != expected_size:
                raise ValueError("staged held file size mismatch")
            actual_digest = Sha256.parse(digest.hexdigest())
            if actual_digest != expected_digest:
                raise ValueError("held file SHA-256 mismatch")
            actual = ByteObservation(actual_digest, length)
        os.fchmod(dst_fd, 0o400)
        os.close(dst_fd)
        dst_fd = None
        return dst_path, actual
    except BaseException:
        if dst_fd is not None:
            os.close(dst_fd)
        shutil.rmtree(private_dir, ignore_errors=True)
        raise


def _stage_or_verify_artifact(root_fd: int, root_real: Path, artifact: dict[str, Any],
                              stage_parent: Path | None, *, subject: dict[str, str] | None = None,
                              case_sensitive: bool = True) -> tuple[Path, Path | None, ByteObservation]:
    expected_size, expected_digest = _expected_artifact_identity(artifact)
    locator = validate_managed_holding(artifact.get("holding"))
    if subject is not None:
        validate_locator_for_subject(locator, subject, case_sensitive=case_sensitive, role=artifact.get("role"))
    file_fd, locator = open_managed_holding(root_fd, artifact.get("holding"))
    try:
        if stage_parent is not None:
            staged_path, actual = stage_verified_fd(file_fd, locator, expected_size, expected_digest, stage_parent)
            return root_real / locator, staged_path, actual
        actual = verify_managed_fd(file_fd, expected_size, expected_digest)
        return root_real / locator, None, actual
    finally:
        os.close(file_fd)


def _read_verified_json_fd(root_fd: int, artifact: dict[str, Any], *, max_bytes: int,
                           subject: dict[str, str] | None = None,
                           case_sensitive: bool = True) -> tuple[bytes, ByteObservation]:
    expected_size, expected_digest = _expected_artifact_identity(artifact)
    if expected_size > max_bytes:
        raise ValueError("JSON sidecar exceeds maximum size")
    locator = validate_managed_holding(artifact.get("holding"))
    if subject is not None:
        validate_locator_for_subject(locator, subject, case_sensitive=case_sensitive, role=artifact.get("role"))
    file_fd, _ = open_managed_holding(root_fd, artifact.get("holding"))
    try:
        before = os.fstat(file_fd)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("managed holding must be a regular file")
        chunks: list[bytes] = []
        length = 0
        limit = expected_size + 1
        while length < limit:
            chunk = os.read(file_fd, min(1024 * 1024, limit - length))
            if not chunk:
                break
            chunks.append(chunk)
            length += len(chunk)
        after = os.fstat(file_fd)
        if _stat_stamp(before) != _stat_stamp(after):
            raise ValueError("JSON sidecar changed during verification")
        if length != expected_size or after.st_size != expected_size:
            raise ValueError(f"held file size mismatch: expected {expected_size}, observed {after.st_size}")
        body = b"".join(chunks)
        actual_digest = Sha256.of(body)
        if actual_digest != expected_digest:
            raise ValueError("held file SHA-256 mismatch")
        return body, ByteObservation(actual_digest, length)
    finally:
        os.close(file_fd)


def _load_selection(root_fd: int, capture: dict[str, Any], *,
                    case_sensitive: bool = True) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Locate the capture's `mediahold.selection/1` sidecar strictly by schema within aggregate byte bounds."""
    chosen_doc: dict[str, Any] | None = None
    chosen_summary: dict[str, Any] | None = None
    chosen_digest: str | None = None
    bytes_read = 0
    subject_obj = capture["object"]
    for artifact in capture["artifacts"]:
        if not isinstance(artifact, dict):
            continue
        role = artifact.get("role")
        if role not in ("extractor_output", "sidecar"):
            continue
        holding = artifact.get("holding")
        locator = holding.get("locator") if isinstance(holding, dict) else None
        is_json_sidecar = (role == "extractor_output"
                           or artifact.get("container") == "json"
                           or (isinstance(locator, str) and locator.endswith(".json")))
        if not is_json_sidecar:
            continue
        expected_size = artifact.get("size")
        if type(expected_size) is not int or expected_size < 0 or expected_size > _SELECTION_MAX_BYTES:
            raise ValueError("JSON sidecar exceeds maximum size")
        remaining = _SELECTION_TOTAL_MAX_BYTES - bytes_read
        if expected_size > remaining:
            raise ValueError("capture JSON sidecars exceed aggregate size budget")
        body, actual = _read_verified_json_fd(root_fd, artifact, max_bytes=remaining,
                                              subject=subject_obj, case_sensitive=case_sensitive)
        bytes_read += actual.bytes
        digest = str(actual.sha256)
        if chosen_digest is not None and digest == chosen_digest:
            del body
            continue
        doc = _json(body)
        del body
        if not isinstance(doc, dict) or doc.get("schema") != "mediahold.selection/1":
            del doc
            continue
        extractor_output = doc.get("extractor_output")
        if not isinstance(extractor_output, dict):
            raise ValueError("mediahold.selection/1 requires an extractor_output object")
        if "id" in extractor_output and str(extractor_output["id"]) != subject_obj["native_id"]:
            raise ValueError("selection extractor_output id disagrees with capture subject")
        platform = subject_obj["platform"].lower()
        if platform in ("youtube", "tiktok") and isinstance(extractor_output.get("extractor_key"), str):
            if extractor_output["extractor_key"].lower() != platform:
                raise ValueError("selection extractor_key disagrees with capture platform")
        selected = doc.get("selected_formats")
        if selected is not None and (not isinstance(selected, list) or any(not isinstance(item, dict) for item in selected)):
            raise ValueError("selection selected_formats must be a list of objects")
        if chosen_digest is not None:
            del doc
            raise ValueError("capture contains multiple distinct mediahold.selection/1 documents")
        chosen_digest = digest
        chosen_doc = doc
        chosen_summary = {
            "artifact_id": artifact.get("artifact_id"),
            "sha256": digest,
            "size": actual.bytes,
            "locator": artifact["holding"]["locator"],
        }
    return chosen_doc, chosen_summary


def _run_bounded_command(argv: list[str], *, input_bytes: bytes, timeout: float = 30.0,
                         max_stdout: int | None = None, max_stderr: int | None = None,
                         invoke=None) -> subprocess.CompletedProcess[bytes]:
    stdout_limit = _RESOLVE_MAX_BYTES if max_stdout is None else max_stdout
    stderr_limit = _RESOLVE_MAX_STDERR if max_stderr is None else max_stderr
    active_invoke = subprocess.run if invoke is None else invoke
    if active_invoke is not _REAL_SUBPROCESS_RUN:
        result = active_invoke(argv, input=input_bytes, capture_output=True, check=False, timeout=timeout)
        if len(result.stdout) > stdout_limit:
            raise ValueError("mediahold resolve output exceeds maximum size")
        return result
    proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
    selector = selectors.DefaultSelector()
    stdout_buf = bytearray()
    stderr_buf = bytearray()
    in_view = memoryview(input_bytes)
    in_offset = 0
    deadline = time.monotonic() + timeout
    try:
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            os.set_blocking(pipe.fileno(), False)
        if in_view:
            selector.register(proc.stdin, selectors.EVENT_WRITE, "stdin")
        else:
            proc.stdin.close()
        selector.register(proc.stdout, selectors.EVENT_READ, "stdout")
        selector.register(proc.stderr, selectors.EVENT_READ, "stderr")
        while selector.get_map():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                proc.kill()
                proc.wait()
                raise subprocess.TimeoutExpired(argv, timeout, output=bytes(stdout_buf), stderr=bytes(stderr_buf))
            for key, _ in selector.select(timeout=remaining):
                tag = key.data
                if tag == "stdin":
                    try:
                        written = os.write(key.fd, in_view[in_offset:])
                    except BrokenPipeError:
                        selector.unregister(proc.stdin)
                        proc.stdin.close()
                        continue
                    except BlockingIOError:
                        continue
                    in_offset += written
                    if in_offset >= len(in_view):
                        selector.unregister(proc.stdin)
                        proc.stdin.close()
                elif tag == "stdout":
                    try:
                        chunk = os.read(key.fd, 65536)
                    except BlockingIOError:
                        continue
                    if not chunk:
                        selector.unregister(proc.stdout)
                        proc.stdout.close()
                        continue
                    if len(stdout_buf) + len(chunk) > stdout_limit:
                        proc.kill()
                        proc.wait()
                        raise ValueError("mediahold resolve output exceeds maximum size")
                    stdout_buf.extend(chunk)
                else:
                    try:
                        chunk = os.read(key.fd, 65536)
                    except BlockingIOError:
                        continue
                    if not chunk:
                        selector.unregister(proc.stderr)
                        proc.stderr.close()
                        continue
                    if len(stderr_buf) < stderr_limit:
                        stderr_buf.extend(chunk[:stderr_limit - len(stderr_buf)])
        remaining = max(0.0, deadline - time.monotonic())
        returncode = proc.wait(timeout=remaining)
        return subprocess.CompletedProcess(argv, returncode, bytes(stdout_buf), bytes(stderr_buf))
    except BaseException:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        raise
    finally:
        selector.close()
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            try:
                pipe.close()
            except OSError:
                pass


def canonical_lang(value: Any) -> tuple[str, ...] | None:
    """Normalize a BCP-47 / ISO-639 language tag to canonical lowercase subtags."""
    if not isinstance(value, str):
        return None
    cleaned = value.strip().lower().replace("_", "-")
    if cleaned in _UNDEFINED_LANGS:
        return None
    parts = [part for part in cleaned.split("-") if part]
    if not parts or parts[0] in _UNDEFINED_LANGS:
        return None
    parts[0] = _ISO639_TO_1.get(parts[0], parts[0])
    return tuple(parts)


def langs_compatible(left: tuple[str, ...] | None, right: tuple[str, ...] | None) -> bool:
    """True when two normalized language tags agree or either is unspecified."""
    if left is None or right is None:
        return True
    if left[0] != right[0]:
        return False
    common = min(len(left), len(right))
    return left[:common] == right[:common]


def canonical_audio_codec(value: Any) -> str | None:
    """Normalize equivalent container, yt-dlp, and ffprobe audio codec spellings."""
    if not isinstance(value, str):
        return None
    cleaned = value.strip().lower()
    if not cleaned or cleaned == "none":
        return None
    if cleaned in _AUDIO_CODEC_ALIASES:
        return _AUDIO_CODEC_ALIASES[cleaned]
    if cleaned.startswith(("mp4a.40.", "a_aac")):
        return "aac"
    if cleaned.startswith(("pcm_", "a_pcm/")) or cleaned == "lpcm":
        return "pcm"
    if cleaned.startswith("opus"):
        return "opus"
    return cleaned


def _is_dub(fmt: dict[str, Any]) -> bool:
    for key in ("format_note", "format"):
        text = fmt.get(key)
        if isinstance(text, str) and _DUB_RE.search(text):
            return True
    return False


def _is_dub_stream(stream: dict[str, Any]) -> bool:
    disposition = stream.get("disposition")
    if isinstance(disposition, dict):
        if any(disposition.get(flag) == 1 for flag in ("dub", "descriptions", "visual_impaired")):
            return True
    tags = stream.get("tags")
    if isinstance(tags, dict):
        for key in ("title", "handler_name", "comment"):
            text = tags.get(key)
            if isinstance(text, str) and _DUB_RE.search(text):
                return True
    return False


def _is_original(fmt: dict[str, Any]) -> bool:
    if _is_dub(fmt):
        return False
    if fmt.get("language_preference") == 10:
        return True
    for key in ("format_note", "format"):
        text = fmt.get(key)
        if isinstance(text, str) and re.search(r"\boriginal\b", text, re.I):
            return True
    return False


def _format_checker(selection_doc: dict[str, Any] | None):
    if selection_doc is None:
        return [], [], None, (), None, False
    extractor = selection_doc["extractor_output"]
    raw_formats = extractor.get("formats") or []
    if not isinstance(raw_formats, list) or any(not isinstance(item, dict) for item in raw_formats):
        raise ValueError("selection extractor_output.formats must be a list of objects")
    selected_formats = selection_doc.get("selected_formats") or []
    originals = [fmt for fmt in raw_formats if _is_original(fmt)]
    orig_langs = tuple(dict.fromkeys(lang for fmt in originals if (lang := canonical_lang(fmt.get("language")))))
    declared_lang = canonical_lang(extractor.get("original_language") or extractor.get("language"))
    non_dub_audio = [fmt for fmt in raw_formats
                     if fmt.get("acodec") not in (None, "none") and not fmt.get("has_drm") and not _is_dub(fmt)]
    all_audio_primaries = {lang[0] for fmt in non_dub_audio if (lang := canonical_lang(fmt.get("language")))}
    multi_audio_langs = len(all_audio_primaries) > 1

    def check_language(lang: tuple[str, ...] | None, label: str) -> tuple[bool, str | None]:
        if originals:
            if orig_langs and lang is not None and any(langs_compatible(lang, orig) for orig in orig_langs):
                return True, None
            if orig_langs and lang is not None:
                return False, f"{label} language {'-'.join(lang)!r} disagrees with original language"
            return False, f"{label} does not match the original language"
        if declared_lang is not None:
            if lang is None or langs_compatible(lang, declared_lang):
                return True, None
            return False, (f"{label} language {'-'.join(lang)!r} differs from original language "
                           f"{'-'.join(declared_lang)!r}")
        if multi_audio_langs:
            return False, "multiple audio languages in selection metadata without an original-language marker"
        return True, None

    def check(fmt: dict[str, Any]) -> tuple[bool, str | None]:
        label = f"held audio format {fmt.get('format_id') or '(unknown)'}"
        if fmt.get("has_drm"):
            return False, "held audio format is DRM-protected"
        if _is_dub(fmt):
            return False, f"{label} is dubbed or audio-described"
        if originals and _is_original(fmt):
            lang = canonical_lang(fmt.get("language"))
            if lang is not None and orig_langs and not any(langs_compatible(lang, orig) for orig in orig_langs):
                return False, f"{label} language disagrees with original language"
            return True, None
        return check_language(canonical_lang(fmt.get("language")), label)

    return raw_formats, selected_formats, (check, check_language), orig_langs, declared_lang, multi_audio_langs


def _lookup_format_rows(format_id: str | None, formats: list[dict[str, Any]],
                        selected_formats: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not format_id:
        return [], []
    inv = [fmt for fmt in formats if fmt.get("format_id") == format_id]
    sel = [fmt for fmt in selected_formats if fmt.get("format_id") == format_id]
    return inv, sel


def _audio_format_rows_for_artifact(
    artifact: dict[str, Any], capture: dict[str, Any],
    formats: list[dict[str, Any]], selected_formats: list[dict[str, Any]],
    *, is_audio_only: bool, streams_by_id: dict[int, list[dict[str, Any]]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    format_id = artifact.get("format_id")
    if isinstance(format_id, str) and format_id:
        inv, sel = _lookup_format_rows(format_id, formats, selected_formats)
        if inv or sel:
            inv_audio = [fmt for fmt in inv if fmt.get("acodec") not in (None, "none")]
            sel_audio = [fmt for fmt in sel if fmt.get("acodec") not in (None, "none")]
            if inv_audio or sel_audio:
                return inv_audio or inv, sel_audio or sel
            return inv, sel
        if "+" in format_id:
            inv_audio, sel_audio = [], []
            for part in format_id.split("+"):
                p_inv, p_sel = _lookup_format_rows(part, formats, selected_formats)
                p_inv_a = [fmt for fmt in p_inv if fmt.get("acodec") not in (None, "none")]
                p_sel_a = [fmt for fmt in p_sel if fmt.get("acodec") not in (None, "none")]
                if p_inv_a or p_sel_a:
                    inv_audio.extend(p_inv_a or p_inv)
                    sel_audio.extend(p_sel_a or p_sel)
            if inv_audio or sel_audio:
                return inv_audio, sel_audio
    if not is_audio_only:
        derived = set(artifact.get("derived_from") or ())
        if derived:
            inv_audio, sel_audio = [], []
            for sibling in capture["artifacts"]:
                if isinstance(sibling, dict) and sibling.get("sha256") in derived:
                    sib_streams = streams_by_id.get(id(sibling), sibling.get("streams") or [])
                    if any(s.get("kind") == "audio" for s in sib_streams):
                        s_inv, s_sel = _lookup_format_rows(sibling.get("format_id"), formats, selected_formats)
                        inv_audio.extend(s_inv)
                        sel_audio.extend(s_sel)
            if inv_audio or sel_audio:
                return inv_audio, sel_audio
        if selected_formats:
            inv_audio, sel_audio = [], []
            for sel_row in selected_formats:
                if sel_row.get("acodec") in (None, "none"):
                    continue
                sel_audio.append(sel_row)
                p_inv, _ = _lookup_format_rows(sel_row.get("format_id"), formats, [])
                inv_audio.extend(p_inv)
            if inv_audio or sel_audio:
                return inv_audio, sel_audio
    return [], []


def _reconcile_matched_rows(
    inv_rows: list[dict[str, Any]], sel_rows: list[dict[str, Any]],
    *, check, check_language, is_audio_only: bool,
) -> tuple[dict[str, Any] | None, str | None, str | None, tuple[str, ...] | None]:
    all_rows = [*inv_rows, *sel_rows]
    if not all_rows:
        return None, None, None, None
    for row in all_rows:
        if row.get("has_drm"):
            return None, "held audio format is DRM-protected", None, None
        if _is_dub(row):
            return None, f"held audio format {row.get('format_id') or '(unknown)'} is dubbed or audio-described", None, None
        if row.get("acodec") == "none":
            return None, "selection row contradicts audio presence", None, None
        if is_audio_only and row.get("vcodec") not in (None, "none"):
            return None, "audio-only format metadata contradicts video codec", None, None
    codecs = [codec for row in all_rows if (codec := canonical_audio_codec(row.get("acodec")))]
    if len(set(codecs)) > 1:
        return None, f"contradictory audio codecs in selection metadata ({', '.join(sorted(set(codecs)))})", None, None
    langs = [lang for row in all_rows if (lang := canonical_lang(row.get("language")))]
    for i, left in enumerate(langs):
        for right in langs[i + 1:]:
            if not langs_compatible(left, right):
                return None, "contradictory audio languages in selection metadata", None, None
        if check_language is not None:
            ok, reason = check_language(left, f"held audio format {all_rows[0].get('format_id') or '(unknown)'}")
            if not ok:
                return None, reason, None, None
    if not is_audio_only:
        distinct_ids = {row.get("format_id") for row in all_rows if row.get("format_id")}
        if len(distinct_ids) > 1:
            return None, "muxed rendition maps to multiple audio formats", None, None
    # Merge non-conflicting fields (inventory supplements selected_formats' stripped attributes).
    merged: dict[str, Any] = {}
    ordered_rows = [*sel_rows, *inv_rows]
    audio_only_rows = [row for row in ordered_rows if row.get("vcodec") in (None, "none")]
    for row in (audio_only_rows or ordered_rows):
        for key, value in row.items():
            if value is not None:
                merged[key] = value
    if check is not None:
        ok, reason = check(merged)
        if not ok:
            return None, reason, None, None
    expected_codec = codecs[0] if codecs else None
    # Prefer the most specific compatible language tag.
    expected_lang = max(langs, key=len) if langs else None
    return merged, None, expected_codec, expected_lang


def _select_from_tier(
    candidates: list[dict[str, Any]], capture: dict[str, Any],
    selection_doc: dict[str, Any] | None, *, is_audio_only: bool,
    streams_by_id: dict[int, list[dict[str, Any]]],
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, str | None, str | None, tuple[str, ...] | None]:
    if not candidates:
        return None, None, None, None, None
    formats, selected_formats, checkers, _, _, _ = _format_checker(selection_doc)
    check, check_language = checkers if checkers is not None else (None, None)
    eligible: list[tuple[dict[str, Any], dict[str, Any] | None, str | None, tuple[str, ...] | None]] = []
    reasons: list[str] = []
    for artifact in candidates:
        eff_streams = streams_by_id.get(id(artifact), artifact.get("streams") or [])
        audio_streams = [s for s in eff_streams if s.get("kind") == "audio"]
        if len(audio_streams) > 1:
            reasons.append(f"held media {artifact.get('artifact_id')} has {len(audio_streams)} audio streams; "
                           "audio stream identity is ambiguous")
            continue
        audio_stream = audio_streams[0] if audio_streams else {}
        if _is_dub_stream(audio_stream):
            reasons.append(f"held audio stream in {artifact.get('artifact_id') or '(unknown)'} is dubbed or audio-described")
            continue
        stream_codec = canonical_audio_codec(audio_stream.get("codec"))
        stream_lang = canonical_lang(audio_stream.get("language"))

        inv_rows, sel_rows = _audio_format_rows_for_artifact(
            artifact, capture, formats, selected_formats, is_audio_only=is_audio_only, streams_by_id=streams_by_id,
        )
        chosen_fmt = None
        exp_codec = stream_codec
        exp_lang = stream_lang
        if inv_rows or sel_rows:
            chosen_fmt, reason, fmt_codec, fmt_lang = _reconcile_matched_rows(
                inv_rows, sel_rows, check=check, check_language=check_language, is_audio_only=is_audio_only,
            )
            if reason is not None:
                reasons.append(reason)
                continue
            if fmt_codec is not None and stream_codec is not None and fmt_codec != stream_codec:
                reasons.append(f"artifact audio codec {stream_codec!r} contradicts selection codec {fmt_codec!r}")
                continue
            if not langs_compatible(fmt_lang, stream_lang):
                reasons.append("artifact audio language contradicts selection metadata")
                continue
            exp_codec = fmt_codec or stream_codec
            if fmt_lang is not None and stream_lang is not None:
                exp_lang = fmt_lang if len(fmt_lang) >= len(stream_lang) else stream_lang
            else:
                exp_lang = fmt_lang or stream_lang
        elif check is not None and formats:
            probe_fmt = {
                "format_id": artifact.get("format_id"),
                "language": "-".join(stream_lang) if stream_lang else None,
            }
            ok, reason = check(probe_fmt)
            if not ok:
                reasons.append(reason or "held audio does not match original-language selection rules")
                continue
        if check_language is not None and stream_lang is not None:
            ok, reason = check_language(stream_lang, f"artifact {artifact.get('artifact_id') or '(unknown)'} audio stream")
            if not ok:
                reasons.append(reason or "artifact audio language contradicts original-language selection rules")
                continue
        eligible.append((artifact, chosen_fmt, exp_codec, exp_lang))
    if not eligible:
        return None, None, reasons[0] if reasons else "no eligible audio rendition", None, None
    # Deduplicate identical verified identities (sha256, size).
    unique: dict[tuple[Any, Any], tuple[dict[str, Any], dict[str, Any] | None, str | None, tuple[str, ...] | None]] = {}
    for item in eligible:
        artifact = item[0]
        key = (artifact.get("sha256"), artifact.get("size"))
        if key not in unique:
            unique[key] = item
    if len(unique) > 1 and not is_audio_only:
        # Prefer an original muxed `media` rendition over a `derivative` derived from it.
        media_items = [item for item in unique.values() if item[0].get("role") == "media"]
        deriv_items = [item for item in unique.values() if item[0].get("role") == "derivative"]
        if len(media_items) == 1 and deriv_items:
            media_sha = media_items[0][0].get("sha256")
            if all(media_sha in (item[0].get("derived_from") or ()) for item in deriv_items):
                unique = {(media_items[0][0].get("sha256"), media_items[0][0].get("size")): media_items[0]}
    if len(unique) > 1:
        names = ", ".join(sorted(str(item[0].get("artifact_id") or item[0].get("format_id") or "?") for item in unique.values()))
        raise ValueError(f"ambiguous held audio renditions ({names}); cannot choose without an unambiguous original track")
    chosen, chosen_fmt, exp_codec, exp_lang = next(iter(unique.values()))
    eff_streams = streams_by_id.get(id(chosen), chosen.get("streams") or [])
    audio_streams = [s for s in eff_streams if s.get("kind") == "audio"]
    if eff_streams and len(audio_streams) != 1:
        raise ValueError(f"held media {chosen.get('artifact_id')} has {len(audio_streams)} audio streams; "
                         "audio stream identity is ambiguous")
    return chosen, chosen_fmt, None, exp_codec, exp_lang


def probe_hold_snapshot(path: Path, runner=None) -> dict[str, Any]:
    """Run local-only ffprobe on a verified held-media snapshot."""
    probe_runner = runner or subprocess_runner
    argv = ["ffprobe", "-v", "error", "-protocol_whitelist", "file",
            "-show_format", "-show_streams", "-of", "json", str(path)]
    probe = json_object(run_tool(probe_runner, argv).stdout, "ffprobe")
    fmt = probe.get("format")
    if isinstance(fmt, dict) and isinstance(fmt.get("format_name"), str):
        names = {part.strip().lower() for part in fmt["format_name"].split(",") if part.strip()}
        if names & _DISALLOWED_DEMUXERS:
            raise ValueError(f"disallowed external-reference media format: {fmt['format_name']}")
    streams = probe.get("streams")
    if not isinstance(streams, list) or any(not isinstance(s, dict) for s in streams):
        raise ValueError("ffprobe returned invalid stream entries")
    return probe


def _streams_from_probe(probe: dict[str, Any]) -> list[dict[str, Any]]:
    normalized = []
    for stream in probe.get("streams", ()):
        if not isinstance(stream, dict):
            continue
        tags = stream.get("tags") if isinstance(stream.get("tags"), dict) else {}
        disposition = stream.get("disposition") if isinstance(stream.get("disposition"), dict) else {}
        normalized.append({
            "index": stream.get("index"),
            "kind": stream.get("codec_type"),
            "codec": stream.get("codec_name"),
            "language": tags.get("language"),
            "disposition": disposition,
            "tags": tags,
        })
    return normalized


def validate_probed_hold_media(resolved: ResolvedHoldMedia, probe: dict[str, Any]) -> None:
    """Reject material contradictions between verified ffprobe streams and selected hold metadata."""
    fmt = probe.get("format")
    if isinstance(fmt, dict) and isinstance(fmt.get("format_name"), str):
        names = {part.strip().lower() for part in fmt["format_name"].split(",") if part.strip()}
        if names & _DISALLOWED_DEMUXERS:
            raise invalid("source.hold", f"source.hold: disallowed external-reference format {fmt['format_name']!r}")
    streams = probe.get("streams")
    if not isinstance(streams, list) or any(not isinstance(s, dict) for s in streams):
        raise invalid("source.hold", "source.hold: ffprobe returned invalid streams")
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    if len(audio_streams) != 1:
        raise invalid("source.hold", f"source.hold: held media has {len(audio_streams)} audio streams; "
                                     "audio stream identity is ambiguous")
    if resolved.is_audio_only and any(s.get("codec_type") == "video" for s in streams):
        raise invalid("source.hold", "source.hold: held audio-only rendition contains a video stream")
    audio = audio_streams[0]
    if _is_dub_stream(audio):
        raise invalid("source.hold", "source.hold: probed audio stream is dubbed or audio-described")
    probed_codec = canonical_audio_codec(audio.get("codec_name"))
    if resolved.expected_audio_codec is not None and probed_codec is not None and probed_codec != resolved.expected_audio_codec:
        raise invalid("source.hold",
                      f"source.hold: probed audio codec {probed_codec!r} contradicts selected codec {resolved.expected_audio_codec!r}")
    tags = audio.get("tags") if isinstance(audio.get("tags"), dict) else {}
    probed_lang = canonical_lang(tags.get("language"))
    if probed_lang is not None:
        if not langs_compatible(probed_lang, resolved.expected_audio_language):
            raise invalid("source.hold",
                          f"source.hold: probed audio language {'-'.join(probed_lang)!r} contradicts selected language "
                          f"{'-'.join(resolved.expected_audio_language)!r}")
        if resolved.original_languages and not any(langs_compatible(probed_lang, orig) for orig in resolved.original_languages):
            raise invalid("source.hold",
                          f"source.hold: probed audio language {'-'.join(probed_lang)!r} contradicts original language")
        if resolved.declared_language is not None and not langs_compatible(probed_lang, resolved.declared_language):
            raise invalid("source.hold",
                          f"source.hold: probed audio language {'-'.join(probed_lang)!r} differs from original language "
                          f"{'-'.join(resolved.declared_language)!r}")


def _presentation_map(capture: dict[str, Any], artifact: dict[str, Any]) -> dict[str, str]:
    merged: dict[str, str] = {}
    for source in (capture.get("presentation"), artifact.get("presentation")):
        if isinstance(source, dict):
            for key in ("domain", "uploader", "date", "title"):
                value = source.get(key)
                if isinstance(value, str) and value.strip():
                    merged[key] = value.strip()
    return merged


def _yt_dlp_version(capture: dict[str, Any], selection_doc: dict[str, Any] | None) -> str | None:
    if selection_doc is not None:
        producer = selection_doc.get("producer")
        if isinstance(producer, dict) and producer.get("name") == "yt-dlp" and isinstance(producer.get("version"), str):
            return producer["version"]
    producer = capture.get("producer")
    if isinstance(producer, dict):
        downloader = producer.get("downloader")
        if isinstance(downloader, dict) and downloader.get("name") == "yt-dlp" and isinstance(downloader.get("version"), str):
            return downloader["version"]
    return None


def _synthesize_metadata(capture: dict[str, Any], artifact: dict[str, Any],
                         selection_doc: dict[str, Any] | None, resolved_format: dict[str, Any] | None,
                         *, is_audio_only: bool, effective_streams: list[dict[str, Any]] | None = None
                         ) -> tuple[bytes | None, dict[str, Any], dict[str, Any]]:
    presentation = _presentation_map(capture, artifact)
    subject_obj = capture["object"]
    canonical_url = capture.get("canonical_url") if isinstance(capture.get("canonical_url"), str) else None
    streams = effective_streams if effective_streams is not None else (artifact.get("streams") or [])
    audio_stream = next((s for s in streams if s.get("kind") == "audio"), {})
    video_stream = next((s for s in streams if s.get("kind") == "video"), None)

    if selection_doc is None:
        directory_meta: dict[str, Any] = {
            "id": subject_obj["native_id"],
            "extractor": subject_obj["platform"],
            "title": presentation.get("title") or subject_obj["native_id"],
        }
        if presentation.get("uploader"):
            directory_meta["uploader"] = presentation["uploader"]
        if presentation.get("date"):
            directory_meta["upload_date"] = presentation["date"]
        if presentation.get("domain"):
            directory_meta["webpage_url_domain"] = presentation["domain"]
        if canonical_url:
            directory_meta["webpage_url"] = canonical_url
        return None, {}, directory_meta

    extractor = selection_doc["extractor_output"]
    doc: dict[str, Any] = {}
    for key in _VIDEO_IDENTITY_FIELDS:
        if key in extractor and extractor[key] is not None:
            doc[key] = extractor[key]
    doc.setdefault("id", subject_obj["native_id"])
    if canonical_url and "webpage_url" not in doc:
        doc["webpage_url"] = canonical_url
    if presentation.get("domain") and "webpage_url_domain" not in doc:
        doc["webpage_url_domain"] = presentation["domain"]
    if presentation.get("uploader") and not any(doc.get(k) for k in ("uploader", "channel", "uploader_id")):
        doc["uploader"] = presentation["uploader"]
    if presentation.get("date") and "upload_date" not in doc:
        doc["upload_date"] = presentation["date"].replace("-", "")
    if presentation.get("title") and "title" not in doc:
        doc["title"] = presentation["title"]

    fmt = resolved_format or {}
    format_id = fmt.get("format_id") if is_audio_only else (artifact.get("format_id") or fmt.get("format_id"))
    if isinstance(format_id, str) and format_id:
        doc["format_id"] = format_id
    if is_audio_only:
        doc["vcodec"] = "none"
        acodec = fmt.get("acodec") or audio_stream.get("codec")
        if acodec:
            doc["acodec"] = acodec
        ext = fmt.get("ext") or artifact.get("container")
        if ext:
            doc["ext"] = ext
    else:
        vcodec = (video_stream or {}).get("codec") or fmt.get("vcodec")
        if vcodec:
            doc["vcodec"] = vcodec
        acodec = fmt.get("acodec") or audio_stream.get("codec")
        if acodec:
            doc["acodec"] = acodec
        ext = artifact.get("container") or fmt.get("ext")
        if ext:
            doc["ext"] = ext
    for key in _AUDIO_FORMAT_FIELDS:
        if key in fmt and fmt[key] is not None:
            doc[key] = fmt[key]
    if "language" not in doc and isinstance(audio_stream.get("language"), str) and audio_stream["language"]:
        doc["language"] = audio_stream["language"]

    encoded = json_bytes(doc)
    return encoded, doc, dict(doc)


def _has_candidate_media(capture: dict[str, Any]) -> bool:
    artifacts = capture.get("artifacts")
    if not isinstance(artifacts, list):
        return False
    for artifact in artifacts:
        if not isinstance(artifact, dict) or artifact.get("role") not in ("media", "derivative"):
            continue
        streams = artifact.get("streams")
        if isinstance(streams, list) and (not streams or any(isinstance(s, dict) and s.get("kind") == "audio" for s in streams)):
            return True
    return False


def _cleanup_snapshot(path: Path | None) -> None:
    if path is not None:
        shutil.rmtree(path.parent, ignore_errors=True)


def _classify_capture_artifacts(
    root_fd: int, root_real: Path, capture: dict[str, Any], *,
    probe_runner, stage_parent_factory, case_sensitive: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]],
           dict[int, list[dict[str, Any]]], dict[int, tuple[Path, Path | None, ByteObservation, dict[str, Any]]]]:
    audio_media: list[dict[str, Any]] = []
    audio_deriv: list[dict[str, Any]] = []
    muxed_video: list[dict[str, Any]] = []
    streams_by_id: dict[int, list[dict[str, Any]]] = {}
    verified_unprobed: dict[int, tuple[Path, Path | None, ByteObservation, dict[str, Any]]] = {}
    subject_obj = capture["object"]
    try:
        for artifact in capture["artifacts"]:
            if not isinstance(artifact, dict):
                continue
            role = artifact.get("role")
            if role not in ("media", "derivative"):
                continue
            streams = artifact.get("streams")
            if not isinstance(streams, list) or any(not isinstance(s, dict) for s in streams):
                continue
            if not streams:
                # Verify bytes from the anchored archive fd before probing an unprobed artifact.
                stage_parent = stage_parent_factory()
                orig_path, staged_path, content = _stage_or_verify_artifact(
                    root_fd, root_real, artifact, stage_parent,
                    subject=subject_obj, case_sensitive=case_sensitive,
                )
                assert staged_path is not None
                try:
                    probe = probe_hold_snapshot(staged_path, probe_runner)
                except BaseException:
                    _cleanup_snapshot(staged_path)
                    raise
                probed_streams = _streams_from_probe(probe)
                audio_streams = [s for s in probed_streams if s.get("kind") == "audio"]
                if not audio_streams:
                    _cleanup_snapshot(staged_path)
                    continue
                streams_by_id[id(artifact)] = probed_streams
                verified_unprobed[id(artifact)] = (orig_path, staged_path, content, probe)
                has_video = any(s.get("kind") == "video" for s in probed_streams)
            else:
                streams_by_id[id(artifact)] = streams
                audio_streams = [s for s in streams if s.get("kind") == "audio"]
                if not audio_streams:
                    continue
                has_video = any(s.get("kind") == "video" for s in streams)
            if not has_video and role == "media":
                audio_media.append(artifact)
            elif not has_video and role == "derivative":
                audio_deriv.append(artifact)
            else:
                muxed_video.append(artifact)
        return audio_media, audio_deriv, muxed_video, streams_by_id, verified_unprobed
    except BaseException:
        for _, staged, _, _ in verified_unprobed.values():
            _cleanup_snapshot(staged)
        raise


def _select_from_classified(
    audio_media: list[dict[str, Any]], audio_deriv: list[dict[str, Any]], muxed_video: list[dict[str, Any]],
    capture: dict[str, Any], selection_doc: dict[str, Any] | None,
    streams_by_id: dict[int, list[dict[str, Any]]],
) -> tuple[dict[str, Any], dict[str, Any] | None, bool, str | None, tuple[str, ...] | None]:
    rejection: str | None = None
    for candidates, is_audio_only in (
        (audio_media, True),
        (audio_deriv, True),
        (muxed_video, False),
    ):
        if not candidates:
            continue
        chosen, fmt, reason, exp_codec, exp_lang = _select_from_tier(
            candidates, capture, selection_doc, is_audio_only=is_audio_only, streams_by_id=streams_by_id,
        )
        if chosen is not None:
            return chosen, fmt, is_audio_only, exp_codec, exp_lang
        if reason and rejection is None:
            rejection = reason
    if rejection:
        raise ValueError(rejection)
    raise ValueError("hold subject has no playable media rendition with an audio stream")


def resolve_hold_subject(root: Path | str, subject_text: str, *, expected_archive_id: str | None = None,
                         invoke=None, runner=None, stage_dir: Path | None = None,
                         pin: HoldPin | None = None) -> ResolvedHoldMedia:
    """Resolve and verify a mediahold subject offline for transcription."""
    probe_runner = runner or subprocess_runner
    root_fd: int | None = None
    kept_staged_path: Path | None = None
    try:
        subject_obj = parse_subject(subject_text)
        pinned_archive = pin.archive_id if pin is not None else expected_archive_id
        if pin is not None and expected_archive_id is not None and expected_archive_id != pin.archive_id:
            raise ValueError(f"mediahold archive UUID mismatch: expected {expected_archive_id}, got {pin.archive_id}")
        root_real, root_fd, archive = open_archive(root, expected_archive_id=pinned_archive)
        archive_id = archive["archive_id"]
        request = {
            "schema": "mediahold.request/1",
            "expected_archive_id": archive_id,
            "caller_id": "depose",
            "operation_key": f"resolve-input:{Sha256.of(json_bytes(subject_obj))}",
            "subjects": [subject_obj],
            "profile": None,
            "requirements": ["media"],
            "bounds": {},
        }
        try:
            result = _run_bounded_command(
                ["mediahold", "resolve", "--root", str(root_real), "--request", "-", "--json"],
                input_bytes=json_bytes(request), timeout=30.0, invoke=invoke,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise ValueError(f"mediahold resolve could not run: {exc}") from exc
        if result.returncode != 0:
            raise ValueError(f"mediahold resolve failed (exit {result.returncode})")
        envelope = _json(result.stdout)
        _closed(envelope, {"schema", "ok", "result"})
        if envelope["schema"] != "mediahold.result/1" or envelope["ok"] is not True:
            raise ValueError("mediahold resolve returned an invalid envelope")
        resolved = envelope["result"]
        _closed(resolved, {"schema", "items"}, {"archive_id"})
        if resolved["schema"] != "mediahold.resolve/1":
            raise ValueError("unsupported mediahold resolve schema")
        if "archive_id" in resolved and resolved["archive_id"] != archive_id:
            raise ValueError(f"mediahold resolve archive_id mismatch: expected {archive_id}, got {resolved['archive_id']}")
        _read_archive_from_fd(root_fd, expected_archive_id=archive_id)
        _, post_archive = read_archive(root_real, expected_archive_id=archive_id)
        if post_archive["archive_id"] != archive_id:
            raise ValueError("mediahold archive UUID changed during resolution")
        items = resolved["items"]
        if not isinstance(items, list) or len(items) != 1:
            raise ValueError("mediahold resolve must return exactly one subject item")
        item = items[0]
        _closed(item, {"subject", "found", "captures"}, {"object"})
        if item["subject"] != subject_obj:
            raise ValueError("mediahold resolve returned a different subject")
        captures = item["captures"]
        if item["found"] is not True or not isinstance(captures, list) or not captures:
            raise ValueError(f"hold subject not found: {subject_text}")

        validated_captures = []
        for capture in captures:
            if not isinstance(capture, dict):
                raise ValueError("invalid mediahold capture document")
            if capture.get("object") != subject_obj:
                raise ValueError("capture object disagrees with requested subject")
            acq_id = capture.get("acquisition_id")
            if not isinstance(acq_id, str) or not _TOKEN.fullmatch(acq_id):
                raise ValueError("capture requires a valid acquisition_id")
            if not isinstance(capture.get("artifacts"), list):
                raise ValueError("capture requires an artifacts list")
            validated_captures.append(capture)

        def capture_rank(cap: dict[str, Any]):
            outcome = cap.get("outcome")
            satisfied = isinstance(outcome, dict) and outcome.get("status") == "satisfied"
            return (str(cap.get("captured_at") or ""), satisfied, cap["acquisition_id"])

        with ExitStack() as scratch_stack:
            ephemeral_stage: Path | None = None

            def stage_parent_factory() -> Path:
                nonlocal ephemeral_stage
                if stage_dir is not None:
                    return stage_dir
                if ephemeral_stage is None:
                    ephemeral_stage = scratch_stack.enter_context(hold_stage_directory())
                return ephemeral_stage

            selected_capture = None
            selection_doc = None
            selection_artifact = None
            artifact = None
            resolved_format = None
            is_audio_only = False
            exp_codec: str | None = None
            exp_lang: tuple[str, ...] | None = None
            effective_streams: list[dict[str, Any]] = []
            path: Path | None = None
            staged_path: Path | None = None
            content: ByteObservation | None = None
            probed_doc: dict[str, Any] | None = None

            if pin is not None:
                selected_capture = next((c for c in validated_captures if c["acquisition_id"] == pin.acquisition_id), None)
                if selected_capture is None:
                    raise ValueError(f"pinned capture {pin.acquisition_id} is no longer present")
                selection_doc, selection_artifact = _load_selection(
                    root_fd, selected_capture, case_sensitive=archive["case_sensitive"],
                )
                artifact = next(
                    (a for a in selected_capture["artifacts"]
                     if isinstance(a, dict) and a.get("artifact_id") == pin.artifact_id
                     and a.get("role") in ("media", "derivative")),
                    None,
                )
                if artifact is None:
                    raise ValueError(f"pinned artifact {pin.artifact_id} is no longer present")
                raw_streams = artifact.get("streams")
                if not isinstance(raw_streams, list) or any(not isinstance(s, dict) for s in raw_streams):
                    raise ValueError("pinned artifact has invalid streams")
                if not raw_streams:
                    path, staged_path, content = _stage_or_verify_artifact(
                        root_fd, root_real, artifact, stage_parent_factory(),
                        subject=subject_obj, case_sensitive=archive["case_sensitive"],
                    )
                    assert staged_path is not None
                    try:
                        probed_doc = probe_hold_snapshot(staged_path, probe_runner)
                    except BaseException:
                        _cleanup_snapshot(staged_path)
                        raise
                    effective_streams = _streams_from_probe(probed_doc)
                    if stage_dir is None:
                        _cleanup_snapshot(staged_path)
                        staged_path = None
                else:
                    effective_streams = raw_streams
                    path, staged_path, content = _stage_or_verify_artifact(
                        root_fd, root_real, artifact, stage_dir,
                        subject=subject_obj, case_sensitive=archive["case_sensitive"],
                    )
                kept_staged_path = staged_path
                audio_streams = [s for s in effective_streams if s.get("kind") == "audio"]
                if not audio_streams:
                    raise ValueError("pinned artifact has no audio stream")
                is_audio_only = not any(s.get("kind") == "video" for s in effective_streams)
                streams_by_id = {id(artifact): effective_streams}
                chosen, resolved_format, reason, exp_codec, exp_lang = _select_from_tier(
                    [artifact], selected_capture, selection_doc, is_audio_only=is_audio_only, streams_by_id=streams_by_id,
                )
                if chosen is None:
                    raise ValueError(reason or "pinned artifact is no longer eligible")
                assert content is not None
                if str(content.sha256) != pin.sha256 or content.bytes != pin.size:
                    raise ValueError("pinned artifact bytes disagree with recorded pin")
            else:
                candidate_captures = [c for c in validated_captures if _has_candidate_media(c)]
                if not candidate_captures:
                    raise ValueError(f"hold subject has no playable media rendition: {subject_text}")
                ranked_captures = sorted(candidate_captures, key=capture_rank, reverse=True)
                for capture in ranked_captures:
                    cap_selection, cap_sel_artifact = _load_selection(
                        root_fd, capture, case_sensitive=archive["case_sensitive"],
                    )
                    audio_media, audio_deriv, muxed_video, streams_by_id, verified_unprobed = _classify_capture_artifacts(
                        root_fd, root_real, capture, probe_runner=probe_runner,
                        stage_parent_factory=stage_parent_factory,
                        case_sensitive=archive["case_sensitive"],
                    )
                    if not (audio_media or audio_deriv or muxed_video):
                        for _, staged, _, _ in verified_unprobed.values():
                            _cleanup_snapshot(staged)
                        continue
                    try:
                        chosen, fmt, audio_only, codec_exp, lang_exp = _select_from_classified(
                            audio_media, audio_deriv, muxed_video, capture, cap_selection, streams_by_id,
                        )
                    except BaseException:
                        for _, staged, _, _ in verified_unprobed.values():
                            _cleanup_snapshot(staged)
                        raise
                    # Discard snapshots for non-winning unprobed artifacts in this capture.
                    for art_obj_id, (_, staged, _, _) in verified_unprobed.items():
                        if art_obj_id != id(chosen):
                            _cleanup_snapshot(staged)
                    selected_capture = capture
                    selection_doc = cap_selection
                    selection_artifact = cap_sel_artifact
                    artifact = chosen
                    resolved_format = fmt
                    is_audio_only = audio_only
                    exp_codec = codec_exp
                    exp_lang = lang_exp
                    effective_streams = streams_by_id.get(id(chosen), chosen.get("streams") or [])
                    if id(chosen) in verified_unprobed:
                        path, staged_path, content, probed_doc = verified_unprobed[id(chosen)]
                        if stage_dir is None:
                            _cleanup_snapshot(staged_path)
                            staged_path = None
                        kept_staged_path = staged_path
                    else:
                        path, staged_path, content = _stage_or_verify_artifact(
                            root_fd, root_real, chosen, stage_dir,
                            subject=subject_obj, case_sensitive=archive["case_sensitive"],
                        )
                        kept_staged_path = staged_path
                    break
                if selected_capture is None or artifact is None:
                    raise ValueError(f"hold subject has no playable media rendition with an audio stream: {subject_text}")

        art_id = artifact.get("artifact_id")
        if not isinstance(art_id, str) or not _TOKEN.fullmatch(art_id):
            raise ValueError("selected artifact requires a valid artifact_id")
        _, _, _, orig_langs, declared_lang, multi_audio_langs = _format_checker(selection_doc)
        supplier_bytes, supplier_meta, directory_meta = _synthesize_metadata(
            selected_capture, artifact, selection_doc, resolved_format,
            is_audio_only=is_audio_only, effective_streams=effective_streams,
        )
        if pin is not None:
            actual_info_sha = str(Sha256.of(supplier_bytes)) if supplier_bytes is not None else None
            if actual_info_sha != pin.supplier_info_sha256:
                raise ValueError("pinned selection metadata disagrees with recorded pin")
        canonical_url = selected_capture.get("canonical_url")
        if not isinstance(canonical_url, str) or not canonical_url:
            canonical_url = supplier_meta.get("webpage_url") if isinstance(supplier_meta.get("webpage_url"), str) else None
        effective_format_id = (resolved_format.get("format_id") if is_audio_only and resolved_format
                               else artifact.get("format_id") or (resolved_format.get("format_id") if resolved_format else None))
        if not isinstance(effective_format_id, str) or not effective_format_id:
            effective_format_id = None
        assert path is not None and content is not None
        media = ResolvedHoldMedia(
            root=root_real,
            archive_id=archive_id,
            subject=subject_obj,
            subject_text=format_subject(subject_obj),
            acquisition_id=selected_capture["acquisition_id"],
            artifact_id=art_id,
            role=artifact["role"],
            format_id=effective_format_id,
            path=path,
            locator=artifact["holding"]["locator"],
            holding=dict(artifact["holding"]),
            content=content,
            captured_at=selected_capture.get("captured_at") if isinstance(selected_capture.get("captured_at"), str) else None,
            canonical_url=canonical_url,
            is_audio_only=is_audio_only,
            supplier_info_bytes=supplier_bytes,
            supplier_metadata=supplier_meta,
            directory_metadata=directory_meta,
            yt_dlp_version=_yt_dlp_version(selected_capture, selection_doc),
            selection_artifact=selection_artifact,
            staged_path=staged_path,
            expected_audio_codec=exp_codec,
            expected_audio_language=exp_lang,
            original_languages=orig_langs,
            declared_language=declared_lang,
            multi_audio_languages=multi_audio_langs,
        )
        if probed_doc is not None:
            validate_probed_hold_media(media, probed_doc)
        return media
    except BaseException as exc:
        _cleanup_snapshot(kept_staged_path)
        if isinstance(exc, (OSError, ValueError, KeyError, TypeError, UnicodeError)):
            raise invalid("source.hold", f"source.hold: {exc}") from exc
        raise
    finally:
        if root_fd is not None:
            os.close(root_fd)
