"""Derive tone-bursts-gap.webm from tone-bursts.webm with a forward timestamp gap.

Usage: python derive_gap.py [SOURCE] [OUTPUT]

A stream-copy remux delays every packet from the eighth on by GAP_SECONDS
with ffmpeg's `setts` bitstream filter, as a browser that starts its recording
clock before the microphone delivers leaves a hole after its first packets.
The Opus payloads are unchanged. The WebM is written to a pipe, so the muxer
cannot seek back to add a Duration element, and the result keeps the
duration-less container of MediaRecorder output.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

FIRST_DELAYED_PACKET = 7
GAP_SECONDS = 0.6


def derive(source: Path, output: Path, timeout: float = 60) -> None:
    shift = f"setts=ts=if(gte(N\\,{FIRST_DELAYED_PACKET})\\,TS+{GAP_SECONDS}/TB\\,TS)"
    argv = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-i", str(source),
            "-map", "0:a:0", "-c", "copy", "-bsf:a", shift, "-bitexact", "-fflags", "+bitexact",
            "-f", "webm", "pipe:1"]
    result = subprocess.run(argv, check=True, capture_output=True, timeout=timeout)
    output.write_bytes(result.stdout)


if __name__ == "__main__":
    here = Path(__file__).parent
    if len(sys.argv) > 3:
        raise SystemExit(__doc__)
    derive(Path(sys.argv[1]) if len(sys.argv) > 1 else here / "tone-bursts.webm",
           Path(sys.argv[2]) if len(sys.argv) > 2 else here / "tone-bursts-gap.webm")
