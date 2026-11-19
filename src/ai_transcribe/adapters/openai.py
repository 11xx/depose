"""Direct OpenAI multipart and response contracts."""
from __future__ import annotations

from typing import Any

from ..cloud_text import WordAssignmentError, assign_words, text_key, text_segments
from ..cloud_turns import speaker_label
from ..domain import Sha256, json_bytes
from ..stage_tools import invalid
from .contract import HTTPRequest
from .response import observations, speaker_evidence

OPENAI_ENDPOINT = "https://api.openai.com/v1/audio/transcriptions"


def _openai_form_data(
    *,
    model: str,
    response_kind: str,
    language: tuple[str, ...],
    prompt: str | None,
    keywords: tuple[str, ...],
) -> dict[str, Any]:
    data: dict[str, Any] = {
        "model": model,
        "temperature": "0",
    }

    if response_kind == "diarized":
        if prompt:
            raise invalid("request", "OpenAI diarized transcription does not accept prompt")
        data["response_format"] = "diarized_json"
        data["chunking_strategy"] = "auto"
    elif response_kind == "verbose_segment":
        data["response_format"] = "verbose_json"
        data["timestamp_granularities[]"] = ["segment"]
    elif response_kind == "verbose_word":
        data["response_format"] = "verbose_json"
        data["timestamp_granularities[]"] = ["segment", "word"]
    else:
        data["response_format"] = "json"

    if model == "gpt-transcribe":
        if language:
            data["languages[]"] = list(language)
        if keywords:
            data["keywords[]"] = list(keywords)
    else:
        if len(language) > 1:
            raise invalid("request", f"{model} accepts one --language hint")
        if language:
            data["language"] = language[0]
        if keywords:
            raise invalid("request", f"{model} does not accept --keyword")
    if prompt:
        data["prompt"] = prompt
    return data

def multipart(model, response_kind, audio, extension, *, languages=(), prompt=None, keywords=()):
    fields = _openai_form_data(model=model, response_kind=response_kind, language=languages, prompt=prompt, keywords=keywords)
    boundary = "ai-transcribe-" + str(Sha256.of(json_bytes(fields) + audio))
    parts = []
    for name, value in fields.items():
        for item in value if isinstance(value, list) else (value,):
            parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{item}\r\n'.encode())
    mime = {"m4a": "audio/mp4", "ogg": "audio/ogg", "wav": "audio/wav", "mp3": "audio/mpeg"}[extension]
    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="audio.{extension}"\r\nContent-Type: {mime}\r\n\r\n'.encode() + audio + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    return HTTPRequest("openai", OPENAI_ENDPOINT, f"multipart/form-data; boundary={boundary}", b"".join(parts))


def native(raw, chunk, request_data=None):
    def timed(item):
        return (isinstance(item, dict) and type(item.get("start")) in (int, float)
                and type(item.get("end")) in (int, float) and 0 <= item["start"] <= item["end"]
                <= chunk.input_end - chunk.input_start + .1)
    def words(values):
        return [{"word": w.get("word", w.get("text", "")), "start": w["start"], "end": w["end"],
                 **{name: w[name] for name in ("speaker", "confidence", "probability") if name in w}}
                for w in values or [] if timed(w) and isinstance(w.get("word", w.get("text")), str)]
    segments = text_segments(raw)
    flat = words(raw.get("words"))
    output = [{"text": s["text"], "speaker": s.get("speaker"), "words": [], "word_joiner": " ",
               **({"start": s["start"], "end": s["end"]} if timed(s) else {})} for s in segments]
    reason = None
    try:
        if raw.get("segments") and (flat or any(s.get("words") for s in segments)):
            if not all(timed(s) for s in segments):
                raise WordAssignmentError("missing-segment-timing")
            segments = [{**s, **({"words": words(s["words"])} if s.get("words") else {})} for s in segments]
            groups = assign_words(segments, flat)
            for native, owned in zip(output, groups):
                native["words"] = owned
        elif flat:
            if len(output) != 1 or text_key(" ".join(w["word"] for w in flat)) != text_key(output[0]["text"]):
                raise WordAssignmentError("inconsistent-words-text")
            output[0]["words"] = flat
    except WordAssignmentError as exc:
        reason = str(exc)
    if request_data is not None:
        rule = ("explicit-segment-words-and-containment/1" if any(s.get("words") for s in segments)
                else "segment-text-order-and-midpoint/1")
        request_data["word_assignment"] = {"rule": rule, "reason": reason}
    return output



class OpenAIAdapter:
    backend = "openai"
    generation_url: str | None = None
    failed_transient_unbilled = False
    retry_edge_failures = False

    def media(self, candidate):
        return candidate.media_policy

    def source_format(self, candidate, facts):
        if facts.codec not in self.media(candidate).copy_codecs:
            return None
        if facts.container == "mp3" and facts.codec == "mp3":
            return "mp3"
        if "m4a" in facts.container.split(",") and facts.codec == "aac":
            return "m4a"
        return None

    def request(self, candidate, source, options):
        capabilities = candidate.capabilities
        kind = "diarized" if options.speakers and capabilities.diarization else (
            "verbose_segment" if options.timing == "segment" else "verbose_word"
        ) if capabilities.timestamps else "json"
        return multipart(candidate.model, kind, source.body, source.extension, languages=options.languages,
                         prompt=options.prompt, keywords=options.keywords)

    def plannable_layers(self, candidate, *, timing, speakers, mai_diarization):
        from ..catalog.features import AVAILABLE

        layers = set()
        diarized = speakers and candidate.capabilities.diarization
        if diarized and candidate.features["speakers"].status == "contract":
            layers.add("speakers")
        if candidate.features["timing"].status in AVAILABLE:
            if diarized or candidate.capabilities.timestamps:
                layers.add("segments")
            if not diarized and candidate.capabilities.timestamps and timing != "segment":
                layers.add("words")
        return layers

    def read(self, route, response, *, candidate, interval, request_data, context=None):
        evidence = {}
        segments = native(response, interval, evidence)
        mode = context.speakers if context else None
        wire = {"response_format": "diarized_json"} if mode and candidate is not None and candidate.capabilities.diarization else {}
        observed = speaker_evidence(response, mode, wire, "direct") if candidate is not None else None
        if observed:
            evidence["speakers"] = observed
        for item in segments:
            speaker_label(item, item.get("speaker"), interval, enabled=observed["exposed"] if observed else bool(mode))
        return observations(route, response, segments=segments, evidence=evidence)

    def refusal(self, candidate, status, options):
        return {}


OPENAI = OpenAIAdapter()
