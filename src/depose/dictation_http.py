"""A bounded subset of the OpenAI multipart transcription API."""
from __future__ import annotations

import hmac
import io
import json
import re
import socket
import threading
import wave
from contextlib import suppress
from email import policy
from email.parser import BytesHeaderParser
from http.server import BaseHTTPRequestHandler
from struct import unpack_from

from .acquire import MediaFacts
from .dictation_state import MAX_AUDIO
from .domain import Producer, Sha256
from .stage_tools import ByteObservation

ENDPOINT = "/v1/audio/transcriptions"
MAX_FORM = MAX_AUDIO + 32768
MAX_FIELD = 2048
MAX_SECONDS = 180
INTAKE_SECONDS = 5
_FIELDS = {"model", "language", "prompt", "response_format", "retention"}
_BOUNDARY = re.compile(r"[A-Za-z0-9'()+_,./:=?-]{1,70}")
PCM_PRODUCER = Producer("depose.dictation-pcm", "1")


class UploadLimit(ValueError):
    """An enforced size or duration limit with a fixed public diagnostic."""


def parse_form(content_type, body):
    parser = BytesHeaderParser(policy=policy.default)
    header = parser.parsebytes(b"Content-Type: " + content_type.encode("ascii") + b"\r\n\r\n")
    boundary = header.get_boundary() or ""
    if (header.get_content_type() != "multipart/form-data" or not _BOUNDARY.fullmatch(boundary)
            or header["Content-Type"].defects):
        raise ValueError("Expected multipart/form-data")
    delimiter = b"--" + boundary.encode("ascii")
    start = delimiter + b"\r\n"
    end = b"\r\n" + delimiter + b"--"
    body = body.removesuffix(b"\r\n")
    if not body.startswith(start) or not body.endswith(end):
        raise ValueError("Incomplete multipart body")
    parts = body[len(start):-len(end)].split(b"\r\n" + start, maxsplit=len(_FIELDS) + 1)
    if len(parts) > len(_FIELDS) + 1:
        raise ValueError("Too many multipart fields")
    form, audio = {}, None
    for part in parts:
        header_end = part.find(b"\r\n\r\n", 0, 4096)
        if header_end < 0:
            raise ValueError("Invalid multipart header")
        header = parser.parsebytes(part[:header_end] + b"\r\n\r\n")
        names = header.get_all("Content-Disposition", [])
        if (header.defects or len(names) != 1 or names[0].defects
                or header.get_content_disposition() != "form-data"
                or header.get("Content-Transfer-Encoding") is not None):
            raise ValueError("Invalid multipart field")
        name = header.get_param("name", header="Content-Disposition")
        value = part[header_end + 4:]
        if name == "file" and audio is None:
            audio = value
        elif name in _FIELDS and name not in form and len(value) <= MAX_FIELD:
            form[name] = value.decode("utf-8")
        else:
            raise ValueError("Unexpected or repeated multipart field")
    if form.get("response_format", "json") != "json" or form.get("retention", "receipt") not in ("none", "receipt"):
        raise ValueError("Unsupported response format or retention")
    if not audio:
        raise ValueError("Missing audio")
    if len(audio) > MAX_AUDIO:
        raise UploadLimit(f"Audio exceeds the {MAX_AUDIO // (1024 * 1024)} MiB upload limit")
    if (audio[:4] != b"RIFF" or audio[8:16] != b"WAVEfmt "
            or int.from_bytes(audio[4:8], "little") != len(audio) - 8
            or audio[16:20] != b"\x10\x00\x00\x00" or audio[36:40] != b"data"
            or int.from_bytes(audio[40:44], "little") != len(audio) - 44):
        raise ValueError("Expected a PCM WAV recording")
    with wave.open(io.BytesIO(audio), "rb") as sample:
        channels, width, rate, count, *_ = sample.getparams()
        if channels not in (1, 2) or width != 2 or not 8000 <= rate <= 96000 or count <= 0:
            raise ValueError("Expected bounded 16-bit PCM WAV")
        if count > rate * MAX_SECONDS:
            raise UploadLimit(f"HTTP dictation accepts at most {MAX_SECONDS} seconds of audio")
        tag, _, _, byte_rate, block_align, bits = unpack_from("<HHIIHH", audio, 20)
        frame_bytes = channels * width
        facts = None
        if (tag == 1 and bits == 16 and block_align == frame_bytes and byte_rate == rate * frame_bytes
                and len(audio) - 44 == count * frame_bytes):
            stream = {"index": 0, "codec_type": "audio", "codec_name": "pcm_s16le",
                      "sample_rate": str(rate), "channels": channels}
            # Match the six-decimal duration of the WAV stream observation.
            duration = ((count * 1_000_000 + rate // 2) // rate) / 1_000_000
            facts = MediaFacts(ByteObservation(Sha256.of(audio), len(audio)), duration, "wav",
                               stream, (stream,), PCM_PRODUCER, (), None, "pcm-header")
        elif len(sample.readframes(count)) != frame_bytes * count:
            raise ValueError("Expected bounded 16-bit PCM WAV")
    return form, audio, facts


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"
    server_version = "depose"
    sys_version = ""

    def log_message(self, *_):
        pass

    def handle(self):
        self.expired = threading.Event()

        def expire():
            self.expired.set()
            with suppress(OSError):
                self.connection.shutdown(socket.SHUT_RD)

        self.connection.settimeout(INTAKE_SECONDS)
        self.intake = threading.Timer(INTAKE_SECONDS, expire)
        self.intake.daemon = True
        self.intake.start()
        try:
            super().handle()
        finally:
            self.intake.cancel()

    def send_error(self, code, message=None, explain=None):
        self.reply(code, {"error": "Invalid HTTP request"})

    def reply(self, code, value):
        payload = json.dumps(value).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Connection", "close")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)
        self.wfile.flush()

    def do_POST(self):
        if self.headers.get_all("Origin") is not None:
            self.reply(403, {"error": "Origin is forbidden"})
            return
        auth = self.headers.get_all("Authorization", [])
        scheme, _, credential = auth[0].partition(" ") if len(auth) == 1 else ("", "", "")
        if scheme.lower() != "bearer" or not hmac.compare_digest(credential.encode("latin-1"), self.server.token):
            self.reply(401, {"error": "Local bearer required"})
            return
        if self.path != ENDPOINT:
            self.reply(404, {"error": "Unknown endpoint"})
            return
        lengths = self.headers.get_all("Content-Length", [])
        types = self.headers.get_all("Content-Type", [])
        if (len(lengths) != 1 or len(types) != 1 or not re.fullmatch(r"[0-9]{1,9}", lengths[0])
                or self.headers.get_all("Transfer-Encoding") is not None
                or self.headers.get_all("Expect") is not None or "\n" in types[0] or "\r" in types[0]
                or len(types[0]) > 256):
            self.reply(400, {"error": "Expected a bounded multipart body"})
            return
        length = int(lengths[0])
        if length > MAX_FORM:
            self.reply(413, {"error": f"Multipart upload exceeds {MAX_FORM} bytes"})
            return
        try:
            body = self.rfile.read(length)
            if len(body) != length:
                raise ValueError("Incomplete request")
            form, audio, facts = parse_form(types[0], body)
        except UploadLimit as exc:
            self.reply(413, {"error": str(exc)})
            return
        except (OSError, ValueError, wave.Error, EOFError, RecursionError) as exc:
            if self.expired.is_set() or isinstance(exc, TimeoutError):
                self.reply(408, {"error": f"Dictation upload timed out after {INTAKE_SECONDS} seconds"})
            else:
                self.reply(400, {"error": "Invalid dictation upload"})
            return
        finally:
            self.intake.cancel()
        del body
        self.server.transcribe(form, audio, self.reply, facts)
