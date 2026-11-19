"""Explicit, segregated consumer deposits through mediahold's CLI contract."""
from __future__ import annotations

import base64
import hashlib
import json
import re
import subprocess
from datetime import datetime
from pathlib import Path

from .domain import json_bytes

_TOKEN = re.compile(r"[A-Za-z0-9_-]{1,128}")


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
