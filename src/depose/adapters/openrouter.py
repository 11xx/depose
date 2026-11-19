"""OpenRouter transcription requests and qualified supplier readings."""
import base64
from dataclasses import replace
from fractions import Fraction

from ..cloud_turns import assemble, default_options
from ..domain import TimingOrigin, json_bytes
from ..stage_tools import invalid
from .contract import HTTPRequest
from .openrouter_speakers import forwarded_speaker_options, speakers
from .openrouter_timing import matching_shape, normalize, observation, structured_request, timing_units, wire_contract
from .response import observations

BACKEND = "openrouter"
SCRIBE_V2 = "elevenlabs/scribe-v2"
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
        if facts.codec == "aac" and (facts.container == "m4a" or (
                "m4a" in facts.container.split(",") and facts.major_brand == "M4A ")):
            return "m4a"
        if facts.codec == "opus" and facts.container == "webm" and self.media(candidate).copy_webm_opus:
            return "webm"
        return {("ogg", "opus"): "ogg", ("ogg", "vorbis"): "ogg",
                ("mp3", "mp3"): "mp3", ("flac", "flac"): "flac",
                ("wav", "pcm_s16le"): "wav"}.get((facts.container, facts.codec))

    def dictionary_control(self, candidate):
        if candidate is None:
            return None
        vocabulary = candidate.features["vocabulary"]
        if vocabulary.status == "qualified" and vocabulary.qualifications[0].top_level.get("keyterms"):
            return "keywords"
        return None

    def effective_keywords(self, candidate, request):
        from ..dictionary import effective_keywords

        control = self.dictionary_control(candidate)
        if control and self.input_error(request, ("term",)):
            control = None
        return effective_keywords(candidate, request, control, deduplicate=True)

    def tariff(self, candidate, rate, duration, term_count):
        if not term_count or candidate.model != SCRIBE_V2:
            return rate, duration, {}
        from ..catalog.openrouter import sources

        quote = candidate.public_quote or {}
        endpoints = quote.get("endpoints", {})
        addon = quote.get("keyterms_per_second")
        details = {"keyterm_count": term_count, "minimum_billable_seconds": 0}
        if (quote.get("usd_per") != "second" or set(endpoints) != {"elevenlabs"} or not addon
                or candidate.price_sources != sources(candidate.model)):
            return None, duration, {**details, "reason": "uncorroborated-keyterm-tariff"}
        return 60 * (Fraction(endpoints["elevenlabs"]) + Fraction(addon)), duration, {
            **details, "base_usd_per_second": endpoints["elevenlabs"], "keyterms_usd_per_second": addon,
        }

    def input_error(self, request, keywords):
        if not keywords and request["features.text_policy"] is None:
            return None
        from ..feature_requests import requested, required

        features, speakers = requested(request)
        if keywords and (speakers or request["features.timestamps"] != "chunk" or required(features)
                         or request["hints.languages"] or request["hints.prompt"]):
            return "OpenRouter keyterms require the measured plain-text request shape"
        if speakers and "text_policy" in required(features):
            return "OpenRouter speakers and clean text have separate request shapes"
        return None

    def feature_compatible(self, candidate, name, spec, policy):
        if self.effective_keywords(candidate, policy.request):
            return False
        requested = policy.features or {}
        if name == "speakers" and spec.get("mode") != "require":
            return not (requested.get("text_policy", {}).get("mode") == "require" and candidate.clean_timing
                        or requested.get("word_confidence", {}).get("mode") == "require" and candidate.speaker_timing)
        if name == "text_policy":
            from ..feature_requests import supports

            speaker = requested.get("speakers")
            return not policy.diarization and (spec.get("mode") == "require" or speaker is None
                                               or not supports(candidate, "speakers", speaker, timing=policy.timing))
        if name == "word_confidence" and candidate.speaker_timing:
            speakers = requested.get("speakers", {})
            return not (policy.diarization or speakers and spec.get("mode") != "require")
        return True

    def structured(self, candidate, policy, *, speakers=None, keywords=(), timing="any"):
        if keywords:
            return {"keyterms": list(keywords)}
        spec = (getattr(policy, "features", None) or {}).get("text_policy", {})
        clean = candidate.clean_timing is not None and spec.get("value") == "clean" and not speakers
        return structured_request(candidate, speakers=speakers, timing=timing, clean=clean,
                                  mai_diarization=policy.mai_diarization)

    def request(self, candidate, source, options):
        if options.prompt or options.keywords and not self.dictionary_control(candidate):
            raise invalid("request", "OpenRouter prompt and vocabulary require a qualified request and tariff")
        structured = self.structured(candidate, options.policy, speakers=options.speakers,
                                     keywords=options.keywords, timing=getattr(options, "timing", "any"))
        controls = wire_contract(structured)
        shape = matching_shape(candidate, structured.get("provider", {}).get("options", {}), controls)
        payload = {"model": candidate.model, "input_audio": {
            "data": base64.b64encode(source.body).decode("ascii"), "format": source.extension}, **structured}
        if not options.keywords and (shape is None or shape is candidate.structured_timing and shape.provider_options):
            payload["temperature"] = 0
        if options.languages:
            payload["language"] = options.languages[0]
        if options.policy.require_zdr:
            payload.setdefault("provider", {})["zdr"] = True
        return HTTPRequest(BACKEND, OPENROUTER_ENDPOINT, "application/json", json_bytes(payload),
                           provider_options=payload.get("provider", {}).get("options", {}),
                           transcription_controls=wire_contract(payload) or None)

    def plannable_layers(self, candidate, *, timing, speakers, mai_diarization, policy=None):
        payload = (self.structured(candidate, policy, speakers=speakers,
                    keywords=self.effective_keywords(candidate, policy.request), timing=timing)
                   if policy is not None else structured_request(
                       candidate, speakers=speakers, timing=timing, mai_diarization=mai_diarization))
        options = payload.get("provider", {}).get("options", {})
        controls = wire_contract(payload)
        shape = matching_shape(candidate, options, controls)
        if shape is None:
            return set()
        layers = {"segments"}
        if "word" in shape.granularities:
            layers.add("words")
            if any(q.fixture == shape.fixture for q in candidate.features["word_confidence"].qualifications):
                layers.add("confidence")
        if speakers and forwarded_speaker_options(options, controls) and any(
                q.fixture == shape.fixture for q in candidate.features["speakers"].qualifications):
            layers.add("speakers")
        return layers

    def generation_can_change_reading(self, candidate, response, request_data, reading, chunk, plan):
        """Decide whether confirming native timing can change the deliverable text."""
        if not (response.get("segments") or response.get("words")):
            return False
        shape = matching_shape(candidate, request_data.get("provider_options"), request_data.get("transcription_controls"))
        if shape is None:
            return False
        timed, basis, _ = timing_units(response, chunk, shape)
        if basis is TimingOrigin.CHUNK_ONLY:
            return False
        # A continuation omits the prior route's completed windows from its plan.
        if "continuation_from_route" in plan.options or any(
                other.id != chunk.id and other.input_start < chunk.input_end and chunk.input_start < other.input_end
                for other in plan.chunks):
            return True
        if [s["text"] for s in timed] != [s["text"] for s in reading.segments]:
            return True
        offset = round(chunk.input_start * plan.sample_rate) / plan.sample_rate
        return any(not chunk.owns_word(offset + word["start"], offset + word["end"])
                   for segment in timed for word in segment["words"])

    def read(self, route, response, *, candidate, interval, request_data, context=None):
        identity = ({"model": request_data.get("reported_model"), "provider": request_data.get("reported_provider")}
                    if request_data.get("identity_source") == "generation-lookup" else {})
        controls = request_data.get("transcription_controls")
        segments, timing = normalize(candidate, response, interval, identity=identity,
                                     options=request_data.get("provider_options"), contract=controls)
        if controls and controls.get("diarize") is True and timing.status == "accepted":
            from .openrouter_speakers import segment_labels
            response = segment_labels(response, interval)
        observed = speakers(candidate, response, request_data, mode=context.speakers if context else None,
                            identity=identity, timing=timing)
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
