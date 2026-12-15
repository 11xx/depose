"""Published observations are separate from route selection and qualification."""
import json
from pathlib import Path

OBSERVED = "2026-12-14"
ORIGIN = "https://openrouter.ai"
AA = "https://artificialanalysis.ai/speech-to-text"
LIVE = {
    "elevenlabs/scribe-v2-realtime": {
        "id": "scribe_v2_realtime", "wer_percent": 3.5946, "partial_wer_percent": 3.5928,
        "partial_ms_after_speech": 134.1, "final_ms_after_speech": 141.2},
    "elevenlabs/scribe-v3-live": {
        "id": "scribe_v3_live", "wer_percent": 2.8619, "partial_wer_percent": 2.8777,
        "partial_ms_after_speech": 72.4, "final_ms_after_speech": 81.2},
}
SESSION_USD = "0.22"


def inventory():
    from . import cloud_candidates

    curated = {c.model: c for c in cloud_candidates() if c.backend == "openrouter"}
    rows = json.loads(Path(__file__).with_name("published.json").read_text(encoding="utf-8"))
    for model, measurement in LIVE.items():
        rows[model] = {
            "endpoints": {"elevenlabs": SESSION_USD}, "zdr": ["elevenlabs"],
            "price": {"unit": "session hour", "usd": SESSION_USD},
            "parameters": {"pcm_hz": 48000, "language_code": True, "keyterms": False,
                           "commit_strategy": "manual", "audio_output": False},
            "independent": {"provider": "ElevenLabs", **measurement},
        }
    for model, row in rows.items():
        live = model in LIVE
        candidate = curated.get(model)
        row.update(id=f"openrouter:{model}", observed_on=OBSERVED,
                   modality="audio->text" if live else "audio->transcription",
                   transport="realtime" if live else "file",
                   support=("native dictation alpha" if live else "discovery" if not candidate else
                            "explicit unprobed" if candidate.explicit_only else "catalog"),
                   routed_wer_percent=None, routed_latency_ms=None,
                   sources={"offers": f"{ORIGIN}/{model}", "endpoints": f"{ORIGIN}/api/v1/models/{model}/endpoints",
                            "zdr": f"{ORIGIN}/api/v1/endpoints/zdr",
                            "contract": (f"{ORIGIN}/docs/guides/overview/multimodal/realtime" if live else
                                         f"{ORIGIN}/api/v1/audio/transcriptions/models")})
        if candidate and candidate.promotion:
            row["price"]["promotion_until"] = candidate.promotion.last_day
            row["price"]["standard_usd_per_1000min"] = candidate.usd_per_1000min
        if measurement := row.get("independent"):
            measurement["source"] = AA + ("/streaming" if live else "")
    ordered = sorted(rows.values(), key=lambda r: (
        r["transport"] != "realtime", r.get("independent", {}).get("wer_percent", 101), r["id"]))
    ranks = {"file": 0, "realtime": 0}
    for row in ordered:
        row["rank"] = None
        if row.get("independent"):
            ranks[row["transport"]] += 1
            row["rank"] = ranks[row["transport"]]
    return ordered


def format_inventory(rows):
    lines = [f"OPENROUTER  {OBSERVED}  ·  USD by billing unit  ·  ZDR lists eligible endpoints",
             "  AA WER ranks within each group use direct supplier results. Routed accuracy and latency unknown.",
             "  File speed is median xRT. Live partial and final times start at speech end. A dash means unknown."]
    for transport in ("realtime", "file"):
        group = [row for row in rows if row["transport"] == transport]
        if not group:
            continue
        lines.append("  LIVE  ·  audio to text, session time including silence" if transport == "realtime"
                     else "  FILE  ·  audio to transcription")
        for row in group:
            price, direct = row["price"], row.get("independent")
            cost = (f"${price['usd']}/{price['unit']}" if "usd" in price else
                    f"${price['input']}/${price['output']} per 1M in/out tokens")
            if "promotion_until" in price:
                cost += f" to {price['promotion_until']}, standard ${price['standard_usd_per_1000min']:g}/1000min"
            metrics = "—"
            if direct:
                timing = (f"{direct['speed_factor']}x" if transport == "file" else
                          f"{direct['partial_ms_after_speech']} / {direct['final_ms_after_speech']} ms")
                metrics = f"{direct['wer_percent']}%  {timing}  {direct['provider']}"
            if vendor := row.get("vendor"):
                metrics = f"vendor {vendor['wer_percent']}% ({vendor['conditions']})"
            lines.append(f"  {row['rank'] or '—':>2}  {row['id']}  {metrics}  {cost}  "
                         f"ZDR {', '.join(row['zdr']) or 'unlisted'}  {row['support']}")
    return lines
