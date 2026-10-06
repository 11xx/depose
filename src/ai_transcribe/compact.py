"""Digest-bound lossless JSON encoding for derived metadata."""
from __future__ import annotations

import base64
import hashlib
import json
import zlib

ENCODING = "ai-transcribe-json/1"
LIMIT = 64 * 1024 * 1024


def pack(value, *, threshold=65536):
    from .domain import json_bytes
    body = json_bytes(value)
    if len(body) < threshold or len(body) > LIMIT:
        return value
    return {"encoding": ENCODING, "bytes": len(body), "sha256": hashlib.sha256(body).hexdigest(),
            "data": base64.b64encode(zlib.compress(body)).decode("ascii")}


def unpack(value):
    if not isinstance(value, dict) or value.get("encoding") != ENCODING:
        return value
    if set(value) != {"encoding", "bytes", "sha256", "data"} or type(value["bytes"]) is not int or not 0 <= value["bytes"] <= LIMIT:
        raise ValueError("Invalid compact JSON envelope")
    decoder = zlib.decompressobj()
    try:
        body = decoder.decompress(base64.b64decode(value["data"], validate=True), value["bytes"] + 1)
    except (ValueError, zlib.error) as exc:
        raise ValueError("Invalid compact JSON data") from exc
    if (not decoder.eof or decoder.unused_data or decoder.unconsumed_tail or len(body) != value["bytes"]
            or hashlib.sha256(body).hexdigest() != value["sha256"]):
        raise ValueError("Compact JSON length or digest differs")
    from .domain import _unique_object, _invalid_constant
    return json.loads(body, object_pairs_hook=_unique_object, parse_constant=_invalid_constant)
