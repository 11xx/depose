"""Explicit, segregated consumer deposits and verified subject reads through mediahold's CLI contract."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import stat
import subprocess
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from . import _durability as disk
from .domain import Sha256, json_bytes
from .settings import resolve_strict
from .stage_tools import ByteObservation, invalid, observe

_TOKEN = re.compile(r"[A-Za-z0-9_-]{1,128}")
_ARCHIVE_MAX_BYTES = 1024 * 1024
_SELECTION_MAX_BYTES = 64 * 1024 * 1024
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


class Client:
    def __init__(self, config, *, invoke=None):
        if config.get("custodian") != "mediahold":
            raise HoldUnavailable("No mediahold custodian is configured")
        self.root = Path(config["root"])
        self.archive_id = config["archive_id"]
        self.invoke = invoke or subprocess.run
        try:
            archive = _json((self.root / "archive.json").read_bytes())
            if (archive["schema"] != "mediahold.archive/2" or archive["archive_id"] != self.archive_id
                    or type(archive["case_sensitive"]) is not bool):
                raise ValueError("archive identity or schema differs")
            self.case_sensitive = archive["case_sensitive"]
            resolved = self.execute("resolve", self.request("availability", [], requirements=[]))
            _closed(resolved, {"schema", "items"})
            if resolved != {"schema": "mediahold.resolve/1", "items": []}:
                raise ValueError("invalid availability result")
        except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
            raise HoldUnavailable("mediahold is unavailable: " + str(exc)) from exc

    def request(self, key, subjects, *, requirements=None):
        return {"schema": "mediahold.request/1", "expected_archive_id": self.archive_id,
                "caller_id": "ai-transcribe", "operation_key": key, "subjects": subjects,
                "profile": None, "requirements": ["media"] if requirements is None else requirements, "bounds": {}}

    def execute(self, verb, request, *, statuses=(0,)):
        try:
            result = self.invoke(["mediahold", verb, "--root", str(self.root), "--request", "-", "--json"],
                                 input=json_bytes(request), capture_output=True, check=False, timeout=30)
        except (OSError, subprocess.SubprocessError) as exc:
            raise HoldUnavailable(str(exc)) from exc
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
        if not isinstance(locator, str) or not locator or any(p in ("", ".", "..") for p in locator.split("/")):
            raise ValueError("invalid managed locator")
        path = self.root / locator
        if holding["kind"] != "managed" or holding["name"] is not None or not path.resolve().is_relative_to(self.root.resolve()):
            raise ValueError("holding escapes managed custody")
        shared = holding.get("shared_with")
        if shared is not None:
            if (not isinstance(shared, str) or not shared or shared.startswith("/")
                    or any(p in ("", ".", "..") for p in shared.split("/"))):
                raise ValueError("invalid shared holding locator")
        return path

    def validate_receipt(self, receipt, request):
        _closed(receipt, {"schema", "archive_id", "operation_id", "caller_id", "operation_key", "request_digest",
                          "committed_at", "acquisitions", "profile_digest", "outcomes", "artifacts"})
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
        [outcome] = receipt["outcomes"]
        _closed(outcome, {"subject", "status", "coverage", "failures"})
        if outcome != {"subject": request["subjects"][0], "status": "satisfied", "failures": [],
                       "coverage": {"fulfilled": ["media"], "missing": [], "unknown": []}}:
            raise ValueError("deposit did not satisfy media custody")
        [artifact] = receipt["artifacts"]
        _closed(artifact, {"artifact_id", "child_id", "role", "format_id", "container", "streams", "size", "sha256",
                           "holding", "derived_from"}, {"provenance"})
        declared = request["deposit"][0]["artifacts"][0]
        if any(artifact[k] != v for k, v in declared.items() if k != "source_path") or artifact["derived_from"] != []:
            raise ValueError("receipt differs from declared source")
        if type(artifact["size"]) is not int:
            raise ValueError("invalid receipt size")
        self.locate(artifact["holding"])
        subject = request["subjects"][0]
        prefix = f"ai-transcribe/sources/{subject['native_id']}/renditions/"
        format_id = declared["format_id"] or "media"
        if not _TOKEN.fullmatch(format_id) or not self.case_sensitive and format_id != format_id.lower():
            format_id = "~" + base64.b32encode(format_id.encode()).decode().rstrip("=").lower()
        extension = Path(declared["source_path"]).suffix
        expected = f"{prefix}self/{format_id}/{declared['sha256']}{extension}"
        if artifact["holding"]["locator"] != expected:
            raise ValueError("source lies outside its subject namespace")
        return artifact

    def verify(self, request, artifact):
        try:
            verified = self.execute("verify", self.request("verify:" + request_digest(request), request["subjects"], requirements=[]), statuses=(0, 5))
            _closed(verified, {"schema", "ok", "holdings", "issues"})
            if (verified["schema"] != "mediahold.verify/1" or type(verified["ok"]) is not bool
                    or not isinstance(verified["issues"], list) or not isinstance(verified["holdings"], list)
                    or not verified["holdings"]):
                raise ValueError("custody verification failed")
            selected = [h for h in verified["holdings"] if h["locator"] == artifact["holding"]["locator"]]
            if not selected or not all(h["availability"] == "present" and h["artifact_id"] == artifact["artifact_id"]
                       and h["kind"] == "managed" and h["name"] is None and h["sha256"] == artifact["sha256"]
                       and type(h["size"]) is int and h["size"] == artifact["size"] for h in selected):
                raise ValueError("verification omitted or rejected deposited bytes")
            from .stage_tools import observe
            actual = observe(self.locate(artifact["holding"]))
            if str(actual.sha256) != artifact["sha256"] or actual.bytes != artifact["size"]:
                raise ValueError("custody bytes differ from receipt")
            return verified
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise CustodyError("mediahold returned invalid or unverified custody: " + str(exc)) from exc

    def deposit(self, request):
        self.deposit_started = True
        try:
            receipt = self.execute("deposit", request)
            artifact = self.validate_receipt(receipt, request)
            return receipt, self.verify(request, artifact)
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            if isinstance(exc, HoldUnavailable):
                raise
            raise CustodyError("mediahold returned invalid or unverified custody: " + str(exc)) from exc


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


def parse_subject(text: str) -> dict[str, str]:
    """Parse `platform/kind/native_id` into mediahold's structured subject object."""
    if not isinstance(text, str) or any(ch in text for ch in ("\x00", "\n", "\r")):
        raise ValueError("hold subject must be platform/kind/native_id")
    parts = text.split("/", 2)
    if len(parts) != 3 or any(not part or part in (".", "..") for part in parts):
        raise ValueError("hold subject must be platform/kind/native_id")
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


def read_archive(root: Path | str, *, expected_archive_id: str | None = None) -> tuple[Path, dict[str, Any]]:
    """Resolve a mediahold root strictly and verify its archive.json identity."""
    try:
        root_real = resolve_strict(Path(root).expanduser())
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"hold root could not be resolved: {getattr(exc, 'strerror', None) or exc}") from exc
    if not stat.S_ISDIR(os.stat(root_real).st_mode):
        raise ValueError("hold root must be a directory")
    dir_fd = disk.open_directory(root_real)
    try:
        with os.fdopen(disk.open_regular(dir_fd, "archive.json"), "rb") as stream:
            body = stream.read(_ARCHIVE_MAX_BYTES + 1)
    except OSError as exc:
        raise ValueError("hold root is missing a readable regular archive.json") from exc
    finally:
        os.close(dir_fd)
    if len(body) > _ARCHIVE_MAX_BYTES:
        raise ValueError("archive.json exceeds maximum size")
    archive = _json(body)
    if (not isinstance(archive, dict) or archive.get("schema") != "mediahold.archive/2"
            or type(archive.get("case_sensitive")) is not bool):
        raise ValueError("unsupported or invalid mediahold archive.json")
    archive_id = _canonical_uuid(archive.get("archive_id"))
    if expected_archive_id is not None and archive_id != expected_archive_id:
        raise ValueError(f"mediahold archive UUID mismatch: expected {expected_archive_id}, got {archive_id}")
    return root_real, archive


def locate_managed_holding(root_real: Path, holding: Any, *, strict_fields: bool = True) -> Path:
    """Resolve a managed holding strictly inside `root_real` without traversing symlinks."""
    if strict_fields:
        _closed(holding, {"kind", "locator", "name", "verified_at"}, {"shared_with"})
    elif not isinstance(holding, dict) or {"kind", "locator"} - holding.keys() or holding.keys() - {
        "kind", "locator", "name", "verified_at", "shared_with"
    }:
        raise ValueError("invalid mediahold holding fields")
    if holding["kind"] != "managed" or holding.get("name") is not None:
        raise ValueError("held artifact must be a managed holding")
    locator = holding["locator"]
    if (not isinstance(locator, str) or not locator or "\x00" in locator or "\\" in locator
            or locator.startswith("/") or any(part in ("", ".", "..") for part in locator.split("/"))):
        raise ValueError("invalid managed holding locator")
    shared = holding.get("shared_with")
    if shared is not None:
        if (not isinstance(shared, str) or not shared or shared.startswith("/")
                or any(part in ("", ".", "..") for part in shared.split("/"))):
            raise ValueError("invalid shared holding locator")
    current = root_real
    for part in locator.split("/"):
        current = current / part
        try:
            st = os.lstat(current)
        except OSError as exc:
            raise ValueError(f"managed holding is missing or unreadable: {locator}") from exc
        if stat.S_ISLNK(st.st_mode):
            target = current.resolve(strict=False)
            if not target.is_relative_to(root_real):
                raise ValueError("holding symlink escapes hold root")
            raise ValueError("managed holding must not traverse symlinks")
    resolved = resolve_strict(current)
    if not resolved.is_relative_to(root_real) or resolved == root_real:
        raise ValueError("holding locator escapes hold root")
    if not stat.S_ISREG(os.stat(resolved).st_mode):
        raise ValueError("managed holding must be a regular file")
    return resolved


def verify_managed_file(root_real: Path, artifact: dict[str, Any]) -> tuple[Path, ByteObservation]:
    """Verify containment, exact byte length, and streaming SHA-256 of a managed holding."""
    expected_size = artifact.get("size")
    expected_sha = artifact.get("sha256")
    if type(expected_size) is not int or expected_size < 0:
        raise ValueError("invalid artifact byte size")
    if not isinstance(expected_sha, str):
        raise ValueError("invalid artifact SHA-256")
    expected_digest = Sha256.parse(expected_sha)
    path = locate_managed_holding(root_real, artifact.get("holding"))
    actual = observe(path)
    if actual.bytes != expected_size:
        raise ValueError(f"held file size mismatch: expected {expected_size}, observed {actual.bytes}")
    if actual.sha256 != expected_digest:
        raise ValueError("held file SHA-256 mismatch")
    return path, actual


def _read_verified_json(root_real: Path, artifact: dict[str, Any]) -> tuple[Any, Path, ByteObservation]:
    expected_size = artifact.get("size")
    if type(expected_size) is not int or expected_size < 0 or expected_size > _SELECTION_MAX_BYTES:
        raise ValueError("JSON sidecar exceeds maximum size")
    path, actual = verify_managed_file(root_real, artifact)
    parent_fd = disk.open_directory(path.parent)
    try:
        with os.fdopen(disk.open_regular(parent_fd, path.name), "rb") as stream:
            body = stream.read(expected_size + 1)
    finally:
        os.close(parent_fd)
    if len(body) != actual.bytes or Sha256.of(body) != actual.sha256:
        raise ValueError("JSON sidecar changed during verification")
    return _json(body), path, actual


def _load_selection(root_real: Path, capture: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Locate the capture's `mediahold.selection/1` sidecar strictly by schema."""
    found: list[tuple[dict[str, Any], dict[str, Any]]] = []
    seen_digests: set[str] = set()
    subject_obj = capture["object"]
    for artifact in capture["artifacts"]:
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
        doc, _, actual = _read_verified_json(root_real, artifact)
        if not isinstance(doc, dict) or doc.get("schema") != "mediahold.selection/1":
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
        digest = str(actual.sha256)
        if digest not in seen_digests:
            seen_digests.add(digest)
            summary = {
                "artifact_id": artifact.get("artifact_id"),
                "sha256": digest,
                "size": actual.bytes,
                "locator": artifact["holding"]["locator"],
            }
            found.append((doc, summary))
    if len(found) > 1:
        raise ValueError("capture contains multiple distinct mediahold.selection/1 documents")
    return found[0] if found else (None, None)


def _norm_lang(value: Any) -> str | None:
    return value.strip().lower() if isinstance(value, str) and value.strip() else None


def _is_dub(fmt: dict[str, Any]) -> bool:
    for key in ("format_note", "format"):
        text = fmt.get(key)
        if isinstance(text, str) and re.search(r"\b(?:dubbed|dub|auto-dubbed|audio description|descriptive)\b", text, re.I):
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
        return [], [], None
    extractor = selection_doc["extractor_output"]
    raw_formats = extractor.get("formats") or []
    if not isinstance(raw_formats, list) or any(not isinstance(item, dict) for item in raw_formats):
        raise ValueError("selection extractor_output.formats must be a list of objects")
    selected_formats = selection_doc.get("selected_formats") or []
    originals = [fmt for fmt in raw_formats if _is_original(fmt)]
    orig_langs = {lang for fmt in originals if (lang := _norm_lang(fmt.get("language")))}
    declared_lang = _norm_lang(extractor.get("original_language") or extractor.get("language"))
    non_dub_audio = [fmt for fmt in raw_formats
                     if fmt.get("acodec") not in (None, "none") and not fmt.get("has_drm") and not _is_dub(fmt)]
    all_audio_langs = {lang for fmt in non_dub_audio if (lang := _norm_lang(fmt.get("language")))}

    def check(fmt: dict[str, Any]) -> tuple[bool, str | None]:
        if fmt.get("has_drm"):
            return False, "held audio format is DRM-protected"
        if _is_dub(fmt):
            return False, f"held audio format {fmt.get('format_id') or '(unknown)'} is dubbed or audio-described"
        if originals:
            if _is_original(fmt):
                return True, None
            lang = _norm_lang(fmt.get("language"))
            if orig_langs and lang in orig_langs:
                return True, None
            return False, f"held audio format {fmt.get('format_id') or '(unknown)'} does not match the original language"
        if declared_lang:
            lang = _norm_lang(fmt.get("language"))
            if lang is None or lang == declared_lang:
                return True, None
            return False, (f"held audio format {fmt.get('format_id') or '(unknown)'} language {lang!r} "
                           f"differs from original language {declared_lang!r}")
        if len(all_audio_langs) > 1:
            return False, "multiple audio languages in selection metadata without an original-language marker"
        return True, None

    return raw_formats, selected_formats, check


def _lookup_formats(format_id: str | None, formats: list[dict[str, Any]],
                    selected_formats: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not format_id:
        return []
    matches = [fmt for fmt in formats if fmt.get("format_id") == format_id]
    if not matches:
        matches = [fmt for fmt in selected_formats if fmt.get("format_id") == format_id]
    return matches


def _audio_format_for_artifact(artifact: dict[str, Any], capture: dict[str, Any],
                               formats: list[dict[str, Any]], selected_formats: list[dict[str, Any]],
                               *, is_audio_only: bool) -> list[dict[str, Any]]:
    format_id = artifact.get("format_id")
    if isinstance(format_id, str) and format_id:
        direct = _lookup_formats(format_id, formats, selected_formats)
        if direct:
            audio = [fmt for fmt in direct if fmt.get("acodec") not in (None, "none")]
            return audio or direct
        if "+" in format_id:
            audio = []
            for part in format_id.split("+"):
                for fmt in _lookup_formats(part, formats, selected_formats):
                    if fmt.get("acodec") not in (None, "none"):
                        audio.append(fmt)
            if audio:
                return audio
    if not is_audio_only:
        derived = set(artifact.get("derived_from") or ())
        if derived:
            audio = []
            for sibling in capture["artifacts"]:
                if sibling.get("sha256") in derived:
                    if any(s.get("kind") == "audio" for s in (sibling.get("streams") or ())):
                        audio.extend(_lookup_formats(sibling.get("format_id"), formats, selected_formats))
            if audio:
                return audio
        if selected_formats:
            audio = []
            for sel in selected_formats:
                if sel.get("acodec") in (None, "none"):
                    continue
                matched = _lookup_formats(sel.get("format_id"), formats, [])
                audio.extend(matched or [sel])
            if audio:
                return audio
    return []


def _select_from_tier(candidates: list[dict[str, Any]], capture: dict[str, Any],
                      selection_doc: dict[str, Any] | None, *, is_audio_only: bool) -> tuple[dict[str, Any] | None, dict[str, Any] | None, str | None]:
    if not candidates:
        return None, None, None
    formats, selected_formats, checker = _format_checker(selection_doc)
    eligible: list[tuple[dict[str, Any], dict[str, Any] | None]] = []
    reasons: list[str] = []
    for artifact in candidates:
        matched = _audio_format_for_artifact(artifact, capture, formats, selected_formats, is_audio_only=is_audio_only)
        if checker is not None and matched:
            bad = [reason for fmt in matched if not (ok_reason := checker(fmt))[0] and (reason := ok_reason[1])]
            if bad:
                reasons.append(bad[0])
                continue
            langs = {lang for fmt in matched if (lang := _norm_lang(fmt.get("language")))}
            if len(langs) > 1:
                reasons.append("conflicting languages matched the same format_id")
                continue
            if not is_audio_only:
                distinct_ids = {fmt.get("format_id") for fmt in matched if fmt.get("format_id")}
                if len(distinct_ids) > 1:
                    reasons.append("muxed rendition maps to multiple audio formats")
                    continue
            chosen_fmt = next((fmt for fmt in matched if fmt.get("vcodec") in (None, "none")), matched[0])
            eligible.append((artifact, chosen_fmt))
        elif checker is not None and formats:
            audio_streams = [s for s in artifact["streams"] if s.get("kind") == "audio"]
            stream_langs = {lang for s in audio_streams if (lang := _norm_lang(s.get("language")))}
            probe_fmt = {
                "format_id": artifact.get("format_id"),
                "language": next(iter(stream_langs)) if len(stream_langs) == 1 else None,
            }
            ok, reason = checker(probe_fmt)
            if not ok:
                reasons.append(reason or "held audio does not match original-language selection rules")
                continue
            eligible.append((artifact, None))
        else:
            eligible.append((artifact, matched[0] if matched else None))
    if not eligible:
        return None, None, reasons[0] if reasons else "no eligible audio rendition"
    # Deduplicate identical verified identities (sha256, size).
    unique: dict[tuple[Any, Any], tuple[dict[str, Any], dict[str, Any] | None]] = {}
    for artifact, fmt in eligible:
        key = (artifact.get("sha256"), artifact.get("size"))
        if key not in unique:
            unique[key] = (artifact, fmt)
    if len(unique) > 1 and not is_audio_only:
        # Prefer an original muxed `media` rendition over a `derivative` derived from it.
        media_items = [(a, f) for a, f in unique.values() if a.get("role") == "media"]
        deriv_items = [(a, f) for a, f in unique.values() if a.get("role") == "derivative"]
        if len(media_items) == 1 and deriv_items:
            media_sha = media_items[0][0].get("sha256")
            if all(media_sha in (d.get("derived_from") or ()) for d, _ in deriv_items):
                unique = {(media_items[0][0].get("sha256"), media_items[0][0].get("size")): media_items[0]}
    if len(unique) > 1:
        names = ", ".join(sorted(str(a.get("artifact_id") or a.get("format_id") or "?") for a, _ in unique.values()))
        raise ValueError(f"ambiguous held audio renditions ({names}); cannot choose without an unambiguous original track")
    chosen, chosen_fmt = next(iter(unique.values()))
    audio_streams = [s for s in chosen["streams"] if s.get("kind") == "audio"]
    if chosen["streams"] and len(audio_streams) != 1:
        raise ValueError(f"held media {chosen.get('artifact_id')} has {len(audio_streams)} audio streams; "
                         "audio stream identity is ambiguous")
    return chosen, chosen_fmt, None


def _select_capture_artifact(capture: dict[str, Any], selection_doc: dict[str, Any] | None) -> tuple[dict[str, Any], dict[str, Any] | None, bool]:
    audio_media: list[dict[str, Any]] = []
    audio_deriv: list[dict[str, Any]] = []
    muxed_video: list[dict[str, Any]] = []
    unprobed_media: list[dict[str, Any]] = []
    unprobed_deriv: list[dict[str, Any]] = []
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
            (unprobed_media if role == "media" else unprobed_deriv).append(artifact)
            continue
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
    rejection: str | None = None
    for candidates, is_audio_only in (
        (audio_media, True),
        (audio_deriv, True),
        (muxed_video, False),
        (unprobed_media, False),
        (unprobed_deriv, False),
    ):
        if not candidates:
            continue
        chosen, fmt, reason = _select_from_tier(candidates, capture, selection_doc, is_audio_only=is_audio_only)
        if chosen is not None:
            return chosen, fmt, is_audio_only
        if reason and rejection is None:
            rejection = reason
    if rejection:
        raise ValueError(rejection)
    raise ValueError("hold subject has no playable media rendition with an audio stream")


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
                         *, is_audio_only: bool) -> tuple[bytes | None, dict[str, Any], dict[str, Any]]:
    presentation = _presentation_map(capture, artifact)
    subject_obj = capture["object"]
    canonical_url = capture.get("canonical_url") if isinstance(capture.get("canonical_url"), str) else None
    streams = artifact.get("streams") or []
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


def _has_playable_media(capture: dict[str, Any]) -> bool:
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


def resolve_hold_subject(root: Path | str, subject_text: str, *, expected_archive_id: str | None = None,
                         invoke=None) -> ResolvedHoldMedia:
    """Resolve and verify a mediahold subject offline for transcription."""
    runner = invoke or subprocess.run
    try:
        subject_obj = parse_subject(subject_text)
        root_real, archive = read_archive(root, expected_archive_id=expected_archive_id)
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
            result = runner(
                ["mediahold", "resolve", "--root", str(root_real), "--request", "-", "--json"],
                input=json_bytes(request), capture_output=True, check=False, timeout=30,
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

        valid_captures = []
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
            if _has_playable_media(capture):
                valid_captures.append(capture)
        if not valid_captures:
            raise ValueError(f"hold subject has no playable media rendition: {subject_text}")

        # Prefer the newest capture with playable media (tie-breaking on satisfied status and acquisition_id).
        def capture_rank(cap: dict[str, Any]):
            outcome = cap.get("outcome")
            satisfied = isinstance(outcome, dict) and outcome.get("status") == "satisfied"
            return (str(cap.get("captured_at") or ""), satisfied, cap["acquisition_id"])

        selected_capture = max(valid_captures, key=capture_rank)
        selection_doc, selection_artifact = _load_selection(root_real, selected_capture)
        artifact, resolved_format, is_audio_only = _select_capture_artifact(selected_capture, selection_doc)
        art_id = artifact.get("artifact_id")
        if not isinstance(art_id, str) or not _TOKEN.fullmatch(art_id):
            raise ValueError("selected artifact requires a valid artifact_id")
        path, content = verify_managed_file(root_real, artifact)
        supplier_bytes, supplier_meta, directory_meta = _synthesize_metadata(
            selected_capture, artifact, selection_doc, resolved_format, is_audio_only=is_audio_only,
        )
        canonical_url = selected_capture.get("canonical_url")
        if not isinstance(canonical_url, str) or not canonical_url:
            canonical_url = supplier_meta.get("webpage_url") if isinstance(supplier_meta.get("webpage_url"), str) else None
        effective_format_id = (resolved_format.get("format_id") if is_audio_only and resolved_format
                               else artifact.get("format_id") or (resolved_format.get("format_id") if resolved_format else None))
        if not isinstance(effective_format_id, str) or not effective_format_id:
            effective_format_id = None
        return ResolvedHoldMedia(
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
        )
    except (OSError, ValueError, KeyError, TypeError, UnicodeError) as exc:
        raise invalid("source.hold", f"source.hold: {exc}") from exc
