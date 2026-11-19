"""Pinned repository declarations and separately sourced licence text."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

from .assets import canonical_bytes, file_digest, read_json

LICENSES = Path(__file__).parent / "licenses"


def apache_text() -> tuple[dict, Path]:
    descriptor = read_json(LICENSES / "Apache-2.0.json")
    path = LICENSES / "Apache-2.0.txt"
    if path.stat().st_size != descriptor["size"] or file_digest(path) != descriptor["sha256"]:
        raise ValueError("owned licence text differs from its retained identity")
    return descriptor, path


def declaration(repo: str, revision: str, card: bytes | None, metadata: dict | None = None) -> dict:
    observations = []
    declared = None
    if card is not None:
        text = card.decode("utf-8")
        front = re.match(r"\A---\r?\n(.*?)\r?\n---(?:\r?\n|$)", text, re.S)
        field = re.search(r"^license:\s*['\"]?([A-Za-z0-9.+-]+)['\"]?\s*$", front[1], re.M) if front else None
        declared = field[1] if field else None
        observations.append({"kind": "model-card", "repo": repo, "revision": revision,
                             "path": "README.md", "sha256": hashlib.sha256(card).hexdigest(),
                             "text": text, "field": "license", "declared_spdx": declared})
    if metadata is not None:
        if metadata["repo"] != repo or metadata["revision"] != revision:
            raise ValueError("licence metadata must name the pinned repository revision")
        hub_license = metadata.get("license")
        observations.append({"kind": "hub-metadata", "value": metadata,
                             "sha256": hashlib.sha256(canonical_bytes(metadata)).hexdigest(),
                             "field": "cardData.license", "declared_spdx": hub_license})
        if declared and hub_license and declared.lower() != hub_license.lower():
            raise ValueError("repository licence declarations disagree")
    spdx = "Apache-2.0" if declared and declared.lower() == "apache-2.0" else declared
    text = apache_text()[0] if spdx == "Apache-2.0" else None
    return {"declared_spdx": spdx, "status": "declared" if spdx else "unknown",
            "observations": observations, "text_artifact": text}


def verify_declaration(value: dict, repo: str, revision: str) -> None:
    card = next((entry["text"].encode("utf-8") for entry in value["observations"]
                 if entry["kind"] == "model-card"), None)
    metadata = next((entry["value"] for entry in value["observations"]
                     if entry["kind"] == "hub-metadata"), None)
    if declaration(repo, revision, card, metadata) != value:
        raise ValueError("licence declaration or owned text identity mismatch")
