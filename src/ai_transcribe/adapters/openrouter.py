"""OpenRouter transcription requests and qualified supplier readings."""
import base64
from dataclasses import replace

from ..cloud_turns import assemble, default_options
from ..domain import json_bytes
from ..stage_tools import invalid
from .contract import HTTPRequest
from .openrouter_speakers import forwarded_speaker_options, speakers
from .openrouter_timing import normalize, observation, structured_request
from .response import observations

BACKEND = "openrouter"
OPENROUTER_ENDPOINT = "https://openrouter.ai/api/v1/audio/transcriptions"


class OpenRouterAdapter:
    backend = BACKEND
    generation_url: str | None = "https://openrouter.ai/api/v1/generation"
    failed_transient_unbilled = True
    retry_edge_failures = True

    def media(self, candidate):
        return candidate.media_policy

    def source_format(self, candidate, facts):
        if facts.codec not in self.media(candidate).copy_codecs:
            return None
        return {("ogg", "opus"): "ogg", ("ogg", "vorbis"): "ogg",
                ("mp3", "mp3"): "mp3", ("flac", "flac"): "flac",
                ("wav", "pcm_s16le"): "wav"}.get((facts.container, facts.codec))

    def request(self, candidate, source, options):
        # The standard quote is valid only for the request without supplier hints.
        if options.prompt or options.keywords:
            raise invalid("request", "OpenRouter prompt and vocabulary require a qualified request and tariff")
        payload = {"model": candidate.model, "input_audio": {
            "data": base64.b64encode(source.body).decode("ascii"), "format": source.extension}, "temperature": 0}
        if options.languages:
            payload["language"] = options.languages[0]
        payload.update(structured_request(candidate, speakers=options.speakers,
                                          mai_diarization=options.policy.mai_diarization))
        if options.policy.require_zdr:
            payload.setdefault("provider", {})["zdr"] = True
        return HTTPRequest(BACKEND, OPENROUTER_ENDPOINT, "application/json", json_bytes(payload),
                           provider_options=payload.get("provider", {}).get("options", {}))

    def plannable_layers(self, candidate, *, timing, speakers, mai_diarization):
        from ..catalog.features import AVAILABLE

        payload = structured_request(candidate, speakers=speakers, mai_diarization=mai_diarization)
        options = payload.get("provider", {}).get("options", {})

        def qualified(name):
            return any(q.requested_model == candidate.model and q.matches(
                transport=self.backend, model=q.reported_model, provider=q.reported_provider, options=options,
                response_format=payload.get("response_format"), granularities=payload.get("timestamp_granularities", ()))
                for q in candidate.features[name].qualifications)

        layers = set()
        if candidate.features["timing"].status in AVAILABLE:
            if candidate.supports_timing("segment", options):
                layers.add("segments")
            if candidate.supports_timing("word", options):
                layers.update(("segments", "words"))
                if qualified("word_confidence"):
                    layers.add("confidence")
        if speakers and forwarded_speaker_options(options) and qualified("speakers"):
            layers.add("speakers")
        return layers

    def read(self, route, response, *, candidate, interval, request_data, context=None):
        identity = ({"model": request_data.get("reported_model"), "provider": request_data.get("reported_provider")}
                    if request_data.get("identity_source") == "generation-lookup" else {})
        segments, timing = normalize(candidate, response, interval, identity=identity,
                                     options=request_data.get("provider_options"))
        observed = speakers(candidate, response, request_data, mode=context.speakers if context else None,
                            identity=identity)
        options = context.policy.cloud_text if context else default_options()
        segments, assembly = assemble(response, interval, segments, timing, options,
                                      diarization=bool(observed and observed["exposed"]))
        evidence = {"text_assembly": assembly, "timing": timing.to_dict()}
        if observed:
            evidence["speakers"] = observed
        reading = observations(route, response, segments=segments, evidence=evidence)
        if identity:
            reading = replace(reading, reported_model=identity["model"], reported_provider=identity["provider"])
        return reading

    def refusal(self, candidate, status, options):
        timing = observation(candidate, {}, identity={}, reason=f"http-{status}", options=options)
        return {"timing": timing.to_dict()}


OPENROUTER = OpenRouterAdapter()


def generation_identity(metadata):
    return {field: value if isinstance(value, str) and value.strip() else None
            for field, value in (("reported_model", metadata.get("model")),
                                 ("reported_provider", metadata.get("provider_name")))}
