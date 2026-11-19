"""Deterministic file uploads for providers using multipart form data."""
from ..domain import Sha256, json_bytes
from .contract import HTTPRequest


def multipart_request(backend, endpoint, fields, audio, extension):
    boundary = "ai-transcribe-" + str(Sha256.of(json_bytes(fields) + audio))
    parts = []
    for name, value in fields.items():
        for item in value if isinstance(value, list) else (value,):
            parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{item}\r\n'.encode())
    mime = {"m4a": "audio/mp4", "ogg": "audio/ogg", "wav": "audio/wav", "mp3": "audio/mpeg"}[extension]
    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="audio.{extension}"\r\nContent-Type: {mime}\r\n\r\n'.encode() + audio + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    return HTTPRequest(backend, endpoint, f"multipart/form-data; boundary={boundary}", b"".join(parts))
