"""Read the flat submission and transcript signature of checkpoint 6c685d7."""
from __future__ import annotations

from .domain import Sha256, json_bytes
from .request import REGION_ENGINES, TABLE, Request

# A checkpoint omits these fields when they have their historical default.
_FIELDS = {
    "backend": ("routing.backend", "auto"),
    "sort": ("routing.sort", "preset"),
    "use_case": ("routing.for", None),
    "profile": ("routing.profile", None),
    "compute_type": ("routing.compute_type", None),
    "also": ("routing.also", ()),
    "languages": ("hints.languages", ()),
    "prompt": ("hints.prompt", None),
    "keywords": ("hints.keywords", ()),
    "cookies_from_browser": ("source.cookies_from_browser", None),
    "region_seconds": ("audio.chunk_seconds", 60.0),
    "request_retention": ("evidence.requests", "digest"),
}
_REQUIRED = {
    "source": "source.location", "info_json": "source.info_json", "offline": "routing.offline",
    "prefer": "routing.prefer", "fallback": "routing.fallback", "max_cost_usd": "cloud.max_cost_usd",
    "price_max_age_days": "cloud.price_max_age_days", "gpu_memory_margin_mb": "local.gpu_memory_margin_mb",
}
_UNSIGNED = {"bundle_dir", "retain_source", "retain_pcm", "keep_source_in_hold", "custody",
             "cloud_retry", "cloud_retry_frozen", "feature_sources"}


def signature(saved, source_hashes):
    """Recreate the checkpoint's signature with the media and sidecar digests."""
    value = {key: item for key, item in saved.items() if key not in _UNSIGNED}
    if value.get("request_retention") == "digest":
        del value["request_retention"]
    value.update(source_hashes)
    return str(Sha256.of(json_bytes(value)))


def translate(saved):
    """Interpret only the checkpoint's known fields, using its frozen effective values."""
    remaining = {key: item for key, item in saved.items() if key not in _UNSIGNED}
    values = {target: remaining.pop(key) for key, target in _REQUIRED.items()}
    values.update({target: remaining.pop(key, default) for key, (target, default) in _FIELDS.items()})
    engine, model = remaining.pop("engine"), remaining.pop("model")
    preset = remaining.pop("preset")
    values.update({
        "routing.cloud": True, "routing.zdr": False,
        "routing.model": f"{engine}:{model}" if engine and model else None,
        "routing.preset": preset if preset is not None else "balanced",
        "features.timestamps": {"any": "chunk", "segment": "segment", "word": "word"}[remaining.pop("timing", "any")],
    })
    policy = remaining.pop("policy_sources")
    for key in ("prefer", "fallback", "max_cost_usd", "gpu_memory_margin_mb"):
        if policy[key]["value"] != saved[key]:
            raise ValueError("Checkpoint policy values disagree")
    regions = remaining.pop("region_policy_sources")
    for family in REGION_ENGINES:
        for key in (field.rsplit(".", 1)[-1] for field in TABLE if field.startswith(f"regions.{family}.")):
            item = regions[family][key]
            mode = key == "mode" and item == {"source": "default", "value": "observe"}
            values[f"regions.{family}.{key}"] = "auto" if mode else item["value"]
    # Region flags are already folded into the frozen per-engine policy.
    for key in ("region_mode", "requires_regions", "region_provider", "region_options"):
        remaining.pop(key, None)
    cloud = remaining.pop("cloud_text")
    if remaining.pop("cloud_text_frozen") is not True or cloud.keys() != {
            "mai_diarization", "regroup_max_gap_seconds", "regroup_max_fragment_seconds"}:
        raise ValueError("Checkpoint cloud text policy is incomplete")
    if remaining.pop("cloud_text_legacy", False) and cloud["mai_diarization"]:
        raise ValueError("Checkpoint cloud text policy disagrees with its legacy mode")
    values.update({f"cloud.{key}": value for key, value in cloud.items()})
    values.update(_features(remaining.pop("features", None) or {}, remaining.pop("diarization", False)))
    if remaining or bool(engine) != bool(model):
        raise ValueError("Unsupported checkpoint request")
    return Request.over(values)


def _features(features, diarization):
    values = {f"features.{name}": "off" for name in ("speakers", "sound_events", "word_confidence")}
    for name, spec in features.items():
        spec = dict(spec)
        mode = spec.pop("mode", "require")
        if name in ("speakers", "sound_events", "word_confidence"):
            values[f"features.{name}"] = mode
            if name == "speakers" and "max_speakers" in spec:
                values["features.max_speakers"] = spec.pop("max_speakers")
        elif name in ("text_policy", "seed"):
            values[f"features.{name}"] = spec.pop("value")
            values[f"features.{name}_mode"] = mode
        else:
            raise ValueError("Unknown checkpoint feature")
        if spec:
            raise ValueError("Unknown checkpoint feature parameters")
    if diarization:
        values["features.speakers"] = "require"
    return values
