"""Content observations usable for planning on the same acquired audio."""
from dataclasses import asdict
from pathlib import Path

from .domain import ProviderFailure, Reference, Sha256


def _partition(rows, samples, *, overlaps=False):
    end = 0
    for start, stop in sorted(rows):
        if not 0 <= start < stop <= samples or start > end or not overlaps and start != end:
            return False
        end = max(end, stop)
    return end == samples


def _language(windows, samples):
    values = {row.get("language") for row in windows}
    if (len(values) == 1 and None not in values
            and _partition([(row["sample_start"], row["sample_end"]) for row in windows], samples, overlaps=True)):
        language = next(iter(values))
        return language.lower() if isinstance(language, str) and language.strip() else None
    return None


def _region_share(record, label, samples):
    options = record.data["speech_map"]["options"]
    rows = options.get("region_observations", {}).values()
    if options.get("schema") != "phonotope-regions/1":
        return None
    bounds = [(row["span"]["start"], row["span"]["end"]) for row in rows]
    if not _partition(bounds, samples):
        return None
    present = 0
    for row, (start, end) in zip(rows, bounds, strict=True):
        states = {state[label] for state in row["states"].values() if label in state}
        if states not in ({"present"}, {"absent"}) or row["disagreements"]:
            return None
        if states == {"present"}:
            present += end - start
    return present / samples


def read_observations(request, source):
    from .evidence import inspect_bundle

    bundle = request["source.observations"]
    if not bundle:
        return None
    digest = request["source.observations_sha256"]
    content = {"manifest_sha256": digest, "state": "unavailable"}
    if source is None:
        return {**content, "reason": "source-byte-identity-unavailable"}
    try:
        records = []
        body, _ = inspect_bundle(Path(bundle), records=records)
        if str(Sha256.of(body)) != digest:
            return {**content, "reason": "manifest-digest-mismatch"}
        acquisitions = [record for record in records if record.kind == "acquisition"]
        if len(acquisitions) != 1 or acquisitions[0].data["observation"]["content"] != source.to_dict():
            return {**content, "reason": "source-byte-identity-mismatch"}
        acquired = Reference(f"records/{acquisitions[0].id}.json")
        prepared = [record for record in records if record.kind == "preparation" and acquired in record.references]
        if len(prepared) != 1:
            return {**content, "reason": "reference-clock-unavailable"}
        preparation = prepared[0]
        reference = Reference(f"records/{preparation.id}.json")
        samples = preparation.data["samples"]
        available = {"language": [], "singing_share": [], "music_share": []}
        for record in records:
            if reference not in record.references or record.status.processing.value != "succeeded":
                continue
            values = {}
            if record.kind == "language-identification":
                values["language"] = _language(record.data["windows"], samples)
            elif record.kind == "inference" and "language_observations" in record.data:
                values["language"] = _language(record.data["language_observations"], samples)
            elif (record.kind == "segmentation" and record.data["reference_pcm"] == preparation.data["output"]
                  and record.data["samples"] == samples and record.data["sample_rate"] == preparation.data["sample_rate"]):
                values.update((f"{label}_share", _region_share(record, label, samples)) for label in ("singing", "music"))
            for field, value in values.items():
                if value is not None:
                    available[field].append((value, str(record.id)))
    except (ProviderFailure, OSError, TypeError, KeyError, ValueError, ZeroDivisionError):
        return {**content, "reason": "observations-unverifiable"}
    observations = {field: {"value": entries[0][0], "records": [ref for _, ref in entries]}
                    for field, entries in available.items() if entries and len({v for v, _ in entries}) == 1}
    return {**content, "state": "observed" if observations else "unavailable",
            "reason": None if observations else "incomplete-or-conflicting-observations",
            "reference": {"sha256": preparation.data["output"]["sha256"], "samples": samples,
                          "clock": preparation.data["clock"], "preparation": str(preparation.id)},
            "observations": observations}


def preferences(row, content, as_of):
    if row is None or not content or content["state"] != "observed":
        return ()
    values = {key: observation["value"] for key, observation in content["observations"].items()}
    return tuple(asdict(profile) for profile in row.content_preferences if profile.observed_on <= as_of
                 and (profile.language is None or profile.language.lower() == values.get("language"))
                 and all(threshold is None or threshold <= values.get(field, -1) for field, threshold in (
                     ("singing_share", profile.singing_share), ("music_share", profile.music_share))))
