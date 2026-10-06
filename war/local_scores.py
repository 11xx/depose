"""Scoring over source-clock words and explicitly annotated windows."""
from __future__ import annotations

import math
import unicodedata
from functools import cache

NORMALIZATION = "nfkc-casefold-letter-number-mark-spaces-opencc-1.4.2-t2s/2"


@cache
def chinese_converter():
    from importlib.metadata import version
    from opencc import OpenCC

    if version("opencc") != "1.4.2":
        raise ValueError("benchmark normalization requires opencc==1.4.2")
    return OpenCC("t2s.json")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join("".join(char if unicodedata.category(char)[0] in "LNM" else " "
                            for char in text).split())


def units(text, language, *, characters=False):
    normalized = normalize(text)
    if language == "zh":
        normalized = chinese_converter().convert(normalized)
    return list(normalized.replace(" ", "")) if characters or language == "zh" else normalized.split()


def align(reference, hypothesis):
    """Levenshtein alignment, ties preferring diagonal, deletion, insertion."""
    previous = list(range(len(hypothesis) + 1))
    trace = [bytearray([2] * (len(hypothesis) + 1))]
    for i, token in enumerate(reference, 1):
        current, row = [i], bytearray(len(hypothesis) + 1)
        row[0] = 1
        for j, other in enumerate(hypothesis, 1):
            candidates = (previous[j - 1] + (token != other), previous[j] + 1, current[j - 1] + 1)
            operation = min(range(3), key=candidates.__getitem__)
            current.append(candidates[operation])
            row[j] = operation
        previous = current
        trace.append(row)
    i, j, result = len(reference), len(hypothesis), []
    while i or j:
        operation = trace[i][j]
        if i and j and operation == 0:
            i, j = i - 1, j - 1
            result.append(("match" if reference[i] == hypothesis[j] else "substitution", i, j))
        elif i and (not j or operation == 1):
            i -= 1
            result.append(("deletion", i, None))
        else:
            j -= 1
            result.append(("insertion", None, j))
    return list(reversed(result))


def error_counts(reference, hypothesis):
    previous = [(0, 0, j) for j in range(len(hypothesis) + 1)]
    for i, token in enumerate(reference, 1):
        current = [(0, i, 0)]
        for j, other in enumerate(hypothesis, 1):
            s, d, extra = previous[j - 1]
            diagonal = (s + (token != other), d, extra)
            s, d, extra = previous[j]
            deletion = (s, d + 1, extra)
            s, d, extra = current[j - 1]
            insertion = (s, d, extra + 1)
            current.append(min((diagonal, deletion, insertion), key=sum))
        previous = current
    substitutions, deletions, insertions = previous[-1]
    return {"reference_units": len(reference), "substitution": substitutions,
            "deletion": deletions, "insertion": insertions}


def rate(counts):
    total = counts["reference_units"]
    return sum(counts[key] for key in ("substitution", "deletion", "insertion")) / total if total else None


def percentile(values, probability):
    if not values:
        return None
    values = sorted(values)
    position = (len(values) - 1) * probability
    left, right = math.floor(position), math.ceil(position)
    return values[left] + (values[right] - values[left]) * (position - left)


def in_span(items, span):
    def midpoint(item):
        bounds = item if item["start"] is not None else item["scoring_span"]
        return (bounds["start"] + bounds["end"]) / 2
    return [item for item in items if span["start"] <= midpoint(item) < span["end"]]


def reference_tokens(clip, span):
    language = clip["language"]
    tokens = units(span["text"], language)
    timed = [word for window in clip.get("word_boundaries", [])
             for word in in_span(window["words"], span)]
    if timed and units(" ".join(word["text"] for word in timed), language) == tokens:
        return [(token, (word["start"] + word["end"]) / 2)
                for word in timed for token in units(word["text"], language)]
    return [(token, span["start"] + (i + .5) / len(tokens) * (span["end"] - span["start"]))
            for i, token in enumerate(tokens)]


def text_windows(clip, words):
    chunks = {}
    for word in words:
        if word["timing"] in ("chunk-only", "untimed"):
            bounds = word if word["start"] is not None else word["scoring_span"]
            chunks.setdefault((bounds["start"], bounds["end"]), [])
    if not chunks:
        return [(span["text"], " ".join(word["text"] for word in in_span(words, span)))
                for span in clip.get("reference_segments", [])]
    cores = sorted(chunks)
    def owner(midpoint):
        return next((core for core in cores if core[0] <= midpoint < core[1]), None)
    remainder_words = []
    for word in words:
        if word["timing"] in ("chunk-only", "untimed"):
            bounds = word if word["start"] is not None else word["scoring_span"]
            core = (bounds["start"], bounds["end"])
        else:
            core = owner((word["start"] + word["end"]) / 2)
        if core is None:
            remainder_words.append(word)
        else:
            chunks[core].append(word["text"])
    references = {core: [] for core in cores}
    windows = []
    for span in clip.get("reference_segments", []):
        remainder = []
        for token, midpoint in reference_tokens(clip, span):
            core = owner(midpoint)
            (references[core] if core else remainder).append(token)
        hypothesis = [word["text"] for word in in_span(remainder_words, span)]
        windows.append((" ".join(remainder), " ".join(hypothesis)))
    for core in cores:
        if any(core[0] < span["end"] and core[1] > span["start"]
               for span in clip.get("reference_segments", [])):
            windows.append((" ".join(references[core]), " ".join(chunks[core])))
    return windows


def text_metrics(windows, language):
    metrics = {}
    for metric, characters in (("wer", False), ("cer", True)):
        if not windows or metric == "wer" and language == "zh":
            metrics[metric] = None
            continue
        counts = {key: 0 for key in ("reference_units", "substitution", "deletion", "insertion")}
        for reference, hypothesis in windows:
            window = error_counts(units(reference, language, characters=characters),
                                  units(hypothesis, language, characters=characters))
            for key, value in window.items():
                counts[key] += value
        metrics[metric] = {**counts, "rate": rate(counts)}
    return metrics


def repetition_loops(tokens):
    count, index = 0, 0
    while index < len(tokens):
        for width in range(1, min(8, (len(tokens) - index) // 3) + 1):
            phrase = tokens[index:index + width]
            end = index + width
            while tokens[end:end + width] == phrase:
                end += width
            if end - index >= width * 3:
                count += 1
                index = end
                break
        else:
            index += 1
    return count


def interval_audit(items, skipped, language, *, word_timing=False):
    findings, contained, overlapping = [], 0, 0
    total = 0
    for item in items:
        if word_timing and (item.get("timing") != "word" or item.get("start") is None):
            continue
        tokens = units(item["text"], language)
        total += len(tokens)
        overlaps = [r for r in skipped if item["start"] < r["end"] and item["end"] > r["start"]]
        inside = any(r["start"] <= item["start"] and item["end"] <= r["end"] for r in overlaps)
        if overlaps:
            contained += len(tokens) if inside else 0
            overlapping += len(tokens)
            findings.append({"text": item["text"], "start": item["start"], "end": item["end"],
                             "units": len(tokens), "contained": inside, "regions": overlaps})
    return {"normalization": NORMALIZATION, "unit_kind": "characters" if language == "zh" else "words",
            "reference_units": total, "contained_units": contained, "overlapping_units": overlapping, "findings": findings}


def score(clip, words):
    language = clip["language"]
    metrics = text_metrics(text_windows(clip, words), language)
    whole = [(" ".join(span["text"] for span in clip["reference_segments"]),
              " ".join(word["text"] for word in words))] if clip.get("reference_segments") else []
    errors, matched, expected = [], 0, 0
    for span in clip.get("word_boundaries", []):
        reference, hypothesis = [], []
        for word in span["words"]:
            reference.extend((token, word) for token in units(word["text"], language))
        for word in in_span(words, span):
            if word["timing"] == "word":
                hypothesis.extend((token, word) for token in units(word["text"], language))
        expected += len(reference)
        for kind, i, j in align([token for token, _ in reference], [token for token, _ in hypothesis]):
            if kind == "match":
                matched += 1
                errors.extend(abs(reference[i][1][bound] - hypothesis[j][1][bound]) for bound in ("start", "end"))
    tokens = units(" ".join(word["text"] for word in words), language)
    controls = "silence-control" in clip.get("tags", []) or "music" in clip.get("tags", [])
    empty_control = controls and bool(clip.get("reference_segments")) and all(
        not units(span["text"], language) for span in clip["reference_segments"])
    return {"normalization": NORMALIZATION, **metrics,
            "whole_recording": text_metrics(whole, language),
            "primary_metric": "cer" if language == "zh" else "wer",
            "omissions": (metrics["cer" if language == "zh" else "wer"] or {}).get("deletion"),
            "insertions": (metrics["cer" if language == "zh" else "wer"] or {}).get("insertion"),
            "timestamps": {"matched_units": matched, "reference_units": expected,
                           "unmatched_units": expected - matched, "boundary_errors_seconds": errors,
                           "p50_seconds": percentile(errors, .5), "p95_seconds": percentile(errors, .95)},
            "controls": {"repetition_loops": repetition_loops(tokens) if controls else None,
                         "inserted_characters": len(units(" ".join(w["text"] for w in words), language, characters=True))
                             if empty_control else None,
                         "silence_hallucinations": int(bool(tokens)) if "silence-control" in clip.get("tags", []) else None}}
