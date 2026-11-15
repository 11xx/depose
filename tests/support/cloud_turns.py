from ai_transcribe.cloud_turns import default_options
from ai_transcribe.evidence import read_bytes
from ai_transcribe.cloud import HTTPResponse
import support
import json




class ConfirmedMai:
    """Serves one recorded MAI body and confirms each generation as the qualified Azure supplier."""

    def __init__(self, body):
        self.body, self.calls = body, []

    def __call__(self, payload):
        self.calls.append(json.loads(payload.body))
        return HTTPResponse(200, self.body, headers={"x-generation-id": "gen-example"})

    def generation(self, identifier, *, timeout):
        return HTTPResponse(200, json.dumps({"data": {"id": identifier, "api_type": "stt",
            "model": "microsoft/mai-transcribe-2-20260903", "provider_name": "Azure"}}).encode())


FIXTURES = support.FIXTURES / "cloud"


def response(name="alternating-speakers"):
    return json.loads(read_bytes(FIXTURES / f"{name}.json"))


# The options of a request that sets none of them.
DEFAULTS = default_options()
