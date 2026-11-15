import json
from ai_transcribe.evidence import read_bytes
from ai_transcribe.cloud import HTTPResponse
from support.local_benchmark import manifest, no_gpu_sampler
from support.media_stages import FakeTools
import local_benchmark as bench
from local_corpus import load_corpus


class GenerationTransport:
    """Scribe responses whose generation lookups confirm a different charge than the POST usage."""

    def __init__(self, posted=b'{"cost":0.001}', confirmed=.2, *, generation_ids=None):
        self.posted, self.confirmed, self.generation_ids = posted, confirmed, generation_ids
        self.calls, self.lookups = [], []

    def __call__(self, request):
        self.calls.append(request)
        identifier = (self.generation_ids or {}).get(len(self.calls), f"gen-example-{len(self.calls)}")
        body = {"text": "Example", "usage": json.loads(self.posted)} if self.posted else {"text": "Example"}
        return HTTPResponse(200, json.dumps(body).encode(), headers={"x-generation-id": identifier})

    def generation(self, identifier, *, timeout):
        self.lookups.append(identifier)
        if self.confirmed is None:
            return HTTPResponse(404, b'{"error":{}}')
        return HTTPResponse(200, json.dumps({"data": {"id": identifier, "api_type": "stt", "model": "example-model",
            "provider_name": "example", "total_cost": self.confirmed}}).encode())


def config(route="openai:gpt-transcribe", *, repeats=1, passes=()):
    return {"profile": "cpu", "repeats": repeats,
            "arms": [{"id": "cloud", "route": route, "passes": list(passes)}]}


def corpus(tmp_path, *, duration=61.25):
    path, clip = manifest(tmp_path)
    clip["duration"] = duration
    clip["reference_segments"] = [{"start": 0, "end": duration, "text": "Example"}]
    manifest(tmp_path, [clip])
    return load_corpus(path, repository=tmp_path / "repository")


def run(tmp_path, settings=None, transport=None, **options):
    recordings = options.pop("corpus", None) or corpus(tmp_path)
    return bench.run_matrix(recordings, settings or config(), tmp_path / "results", budget_usd=.1,
        runner=FakeTools(duration=61.25), sampler_factory=no_gpu_sampler,
        http_transport=transport or (lambda r: HTTPResponse(200, b'{"text":"Example","usage":{"cost":0.001}}')),
        **options)


def spend_rows(tmp_path):
    return [json.loads(line) for line in read_bytes(tmp_path / "spend.jsonl").decode("utf-8").splitlines()]
