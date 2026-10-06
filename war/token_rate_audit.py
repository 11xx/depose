#!/usr/bin/env python3
"""Measure Mandarin reference token rates with a local SentencePiece tokenizer."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def measure(corpus, tokenizer):
    rows = []
    for clip in corpus["recordings"]:
        if clip["language"].split("-")[0] != "zh":
            continue
        spans = clip.get("reference_segments", [])
        if not spans:
            continue
        counts = [len(tokenizer.encode(span["text"])) for span in spans]
        durations = [span["end"] - span["start"] for span in spans]
        if clip["duration"] <= 0 or any(duration <= 0 for duration in durations):
            raise ValueError("reference durations must be positive")
        rates = [count / duration for count, duration in zip(counts, durations)]
        maximum = rates.index(max(rates))
        rows.append({"recording": clip["id"], "intervals": len(spans), "tokens": sum(counts),
            "recording_tokens_per_second": sum(counts) / clip["duration"],
            "annotated_tokens_per_second": sum(counts) / sum(durations),
            "maximum_interval_tokens_per_second": rates[maximum],
            "maximum_interval_seconds": durations[maximum]})
    if not rows:
        raise ValueError("corpus has no Mandarin reference intervals")
    maximum = max(row["maximum_interval_tokens_per_second"] for row in rows)
    return {"schema": "ai-transcribe-reference-token-rate/1", "language": "zh", "rows": rows,
            "maximum_tokens_per_second": maximum, "budget_tokens_per_second": 25,
            "headroom_tokens_per_second": 25 - maximum, "headroom_fraction_of_maximum": 25 / maximum - 1 if maximum else None}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("tokenizer", type=Path)
    args = parser.parse_args(argv)
    import sentencepiece
    tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(args.tokenizer))
    report = measure(json.loads(args.corpus.read_bytes()), tokenizer)
    report["tokenizer_sha256"] = hashlib.sha256(args.tokenizer.read_bytes()).hexdigest()
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
