from ai_transcribe.cloud import HTTPResponse
from ai_transcribe.domain import Processing
from ai_transcribe.everyday import _records
from support.cloud_generation import Transport, execute, metadata


def records(directory):
    return _records(directory)[1]


def snapshot(directory):
    return {str(p.relative_to(directory)): p.read_bytes() for p in directory.rglob("*") if p.is_file()}


def source_bundle(context):
    transport = Transport([
        HTTPResponse(429, b'{"error":{}}', headers={"retry-after": "0"}),
        HTTPResponse(200, b'{"text":"Example"}', headers={"x-generation-id": "gen-known"}),
        HTTPResponse(200, b'{"text":"Other","usage":{"cost":0}}', headers={"x-generation-id": "gen-later"})],
        lambda identifier: metadata(identifier, .001) if identifier == "gen-known" else HTTPResponse(401, b'{"error":{}}'))
    result, directory = execute(context, transport, values={"routing.also": ("example/cheapest",)})
    assert result.status.processing is Processing.SUCCEEDED
    return directory
