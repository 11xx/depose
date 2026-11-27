from depose.everyday import _records
import copy
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from depose.cloud import HTTPResponse
from depose.mediahold import request_digest
from depose.provider import provide
from support.media_stages import FakeTools


ARCHIVE_ID = "00000000-0000-0000-0000-000000000001"


class HoldCLI:
    def __init__(self, root):
        self.root = root
        root.mkdir()
        (root / "archive.json").write_text(json.dumps({"schema": "mediahold.archive/2", "archive_id": ARCHIVE_ID,
            "case_sensitive": True, "created_at": "2026-01-01T00:00:00Z"}))
        self.config = {"custodian": "mediahold", "root": str(root), "archive_id": ARCHIVE_ID}
        self.calls = []
        self.receipts = {}
        self.subjects = {}
        self.shared = False
        self.exit = None
        self.change_receipt = lambda value: value
        self.change_verification = lambda value: value
        self.duplicate_json = False
        self.corrupt_bytes = False

    def __call__(self, argv, **options):
        assert argv == ["mediahold", argv[1], "--root", str(self.root), "--request", "-", "--json"]
        assert options["timeout"] == 30
        request = json.loads(options["input"])
        self.calls.append((argv[1], request))
        if self.exit and argv[1] == self.exit[0]:
            return subprocess.CompletedProcess(argv, self.exit[1], b"{}", b"fixture failure")
        if argv[1] == "resolve":
            items = []
            for subj in request["subjects"]:
                key = f"{subj['platform']}/{subj['kind']}/{subj['native_id']}"
                captures = self.subjects.get(key, [])
                items.append({"subject": subj, "found": bool(captures), "captures": captures})
            value = {"schema": "mediahold.resolve/1", "items": items}
        elif argv[1] == "deposit":
            [entry] = request["deposit"]
            digest = request_digest(request)
            receipt_key = (request["caller_id"], request["operation_key"])
            if receipt_key in self.receipts:
                assert self.receipts[receipt_key]["request_digest"] == digest, "replay conflicts with historical request"
            else:
                subj = request["subjects"][0]
                prefix = f"{subj['platform']}/{subj['kind']}/{subj['native_id']}"
                acq_id = "capture-example" if not self.receipts else f"capture-example-{len(self.receipts) + 1}"
                stamp = entry.get("captured_at", "2026-01-01T00:00:00Z").replace("-", "").replace(":", "")
                built_artifacts = []
                for declared in entry["artifacts"]:
                    role = declared["role"]
                    suffix = Path(declared["source_path"]).suffix
                    if role in ("media", "derivative"):
                        locator = (
                            f"{prefix}/renditions/self/"
                            f"{declared['format_id'] or role}/{declared['sha256']}{suffix}"
                        )
                    else:
                        area = "responses" if role == "response" else "sidecars"
                        locator = f"{prefix}/captures/{stamp}-{acq_id}/{area}/{declared['artifact_id']}{suffix}"
                    held = self.root / locator
                    held.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(declared["source_path"], held)
                    if self.corrupt_bytes:
                        held.write_bytes(b"corrupt holding")
                    artifact = {k: v for k, v in declared.items() if k != "source_path"}
                    artifact["derived_from"] = list(declared.get("derived_from", []))
                    artifact["holding"] = {
                        "kind": "managed", "locator": locator, "name": None,
                        "verified_at": "2026-01-01T00:00:00Z",
                        **({"shared_with": "example/media/peer.webm"} if self.shared else {}),
                    }
                    built_artifacts.append(artifact)
                roles = {a["role"] for a in built_artifacts}
                fulfilled, unknown = [], []
                for req_name in request.get("requirements", []):
                    satisfied = (
                        (req_name == "media" and bool(roles & {"media", "derivative"}))
                        or (req_name == "metadata" and bool(roles & {"response", "extractor_output"}))
                        or (req_name == "subtitles" and "subtitle" in roles)
                        or (req_name == "thumbnails" and "thumbnail" in roles)
                    )
                    (fulfilled if satisfied else unknown).append(req_name)
                self.receipts[receipt_key] = {
                    "schema": "mediahold.receipt/1", "archive_id": ARCHIVE_ID, "operation_id": "operation-example",
                    "caller_id": request["caller_id"], "operation_key": request["operation_key"], "request_digest": digest,
                    "committed_at": "2026-01-01T00:00:00Z", "acquisitions": [acq_id], "profile_digest": None,
                    "outcomes": [{
                        "subject": subj, "status": "satisfied" if not unknown else "partial", "failures": [],
                        "coverage": {"fulfilled": fulfilled, "missing": [], "unknown": unknown},
                    }],
                    "artifacts": built_artifacts,
                }
            value = self.change_receipt(copy.deepcopy(self.receipts[receipt_key]))
        elif argv[1] == "verify":
            artifacts = [a for r in self.receipts.values() for a in r["artifacts"]]
            value = self.change_verification({"schema": "mediahold.verify/1", "ok": True, "issues": [], "holdings": [
                {"artifact_id": a["artifact_id"], "capture_locator": "example/capture.json", "sha256": a["sha256"], "size": a["size"],
                    **{k: a["holding"][k] for k in ("kind", "locator", "name")}, "availability": "present",
                    "checked_at": "2026-01-01T00:00:00Z"} for a in artifacts]})
        else:
            pytest.fail("unexpected mediahold verb")
        body = json.dumps({"schema": "mediahold.result/1", "ok": True, "result": value}).encode()
        if self.duplicate_json and argv[1] == "deposit":
            body = body.replace(b'"ok": true', b'"ok": true, "ok": true', 1)
        status = (
            5 if argv[1] == "verify" and not value["ok"] else
            4 if argv[1] == "resolve" and any(not item["found"] for item in value["items"]) else
            0
        )
        return subprocess.CompletedProcess(argv, status, body, b"")


def transcribe(context, *, cli=None, tools=None, custody=None, retain_source=False, hold_only=False, values=None):
    request, policy, store = context
    request = request.with_values({"routing.model": "openai:gpt-transcribe", "custody.retain_source": retain_source,
                                   "custody.hold_only": hold_only,
                                   **{f"custody.{name}": value for name, value in (custody or {}).items()}, **(values or {})})
    return provide(request, store=store, policy=policy,
                   runner=tools or FakeTools(duration=1), custodian_runner=cli,
                   http_transport=lambda request: HTTPResponse(200, b'{"text":"Example"}'))


def custody_record(directory):
    return next(r for r in reversed(_records(directory)[1]) if r.kind == "source-custody")
