"""Record tone-bursts.webm with Chromium's MediaRecorder from synthetic tone bursts.

Usage: python record.py BROWSER [OUTPUT]

BROWSER is a Chromium-based executable. It runs headless with a fake capture
device that plays a generated WAV of 1 kHz bursts on silence. A local page
downmixes that microphone to one channel through Web Audio, as a phone
microphone is mono, records it with `audio/webm;codecs=opus` at 16000 bps and
posts the blob back. The output is the browser's bytes, unmodified: a WebM
without a Duration element whose packet timestamps jitter by several
milliseconds around the 60 ms packet grid.
"""
from __future__ import annotations

import math
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

RATE = 48000
LENGTH_SECONDS = 8.0
BURST_STARTS = (0.15, 0.5, 1.3, 2.4, 3.2, 4.5, 5.9, 7.0)
BURST_SECONDS = 0.12
EDGE_SECONDS = 0.005
RECORD_MILLISECONDS = 4500

PAGE = f"""<!doctype html>
<meta charset="utf-8">
<script>
(async () => {{
  const stream = await navigator.mediaDevices.getUserMedia({{audio: {{
    echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: 1}}}});
  const context = new AudioContext();
  const mono = context.createMediaStreamDestination();
  mono.channelCount = 1;
  mono.channelCountMode = "explicit";
  context.createMediaStreamSource(stream).connect(mono);
  const recorder = new MediaRecorder(mono.stream, {{mimeType: "audio/webm;codecs=opus", audioBitsPerSecond: 16000}});
  const parts = [];
  recorder.ondataavailable = event => parts.push(event.data);
  recorder.onstop = async () => {{
    await fetch("/upload", {{method: "POST", body: new Blob(parts, {{type: recorder.mimeType}})}});
  }};
  recorder.start(1000);
  setTimeout(() => recorder.stop(), {RECORD_MILLISECONDS});
}})().catch(error => fetch("/error", {{method: "POST", body: String(error)}}));
</script>
"""


def synthetic_wav(path: Path) -> None:
    samples = [0.0] * round(LENGTH_SECONDS * RATE)
    burst, edge = round(BURST_SECONDS * RATE), round(EDGE_SECONDS * RATE)
    for start in BURST_STARTS:
        first = round(start * RATE)
        for index in range(burst):
            ramp = min(1.0, index / edge, (burst - 1 - index) / edge)
            gain = 0.5 - 0.5 * math.cos(math.pi * ramp)
            samples[first + index] = 0.5 * gain * math.sin(2 * math.pi * 1000 * index / RATE)
    with wave.open(str(path), "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(RATE)
        target.writeframes(b"".join(struct.pack("<h", round(value * 32767)) for value in samples))


def record(browser: str, output: Path, timeout: float = 60) -> None:
    received: dict[str, bytes] = {}
    done = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = PAGE.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            received[self.path] = self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(204)
            self.end_headers()
            done.set()

        def log_message(self, *args):
            pass

    with tempfile.TemporaryDirectory(prefix="mediarecorder-") as work:
        audio = Path(work) / "bursts.wav"
        synthetic_wav(audio)
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        argv = [browser, "--headless=new", f"--user-data-dir={work}/profile", "--no-first-run",
                "--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream",
                "--autoplay-policy=no-user-gesture-required",
                f"--use-file-for-fake-audio-capture={audio}", f"http://127.0.0.1:{server.server_port}/"]
        process = subprocess.Popen(argv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            if not done.wait(timeout):
                raise SystemExit("the browser did not post a recording")
        finally:
            process.terminate()
            try:
                process.wait(10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            server.shutdown()
    if "/upload" not in received:
        raise SystemExit("the page failed: " + received.get("/error", b"").decode(errors="replace"))
    output.write_bytes(received["/upload"])


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        raise SystemExit(__doc__)
    browser = shutil.which(sys.argv[1]) or sys.argv[1]
    record(browser, Path(sys.argv[2] if len(sys.argv) == 3 else Path(__file__).with_name("tone-bursts.webm")))
