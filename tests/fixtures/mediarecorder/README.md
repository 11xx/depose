# MediaRecorder fixtures

`tone-bursts.webm` is unmodified output of Chromium's MediaRecorder
(`audio/webm;codecs=opus`, 16000 bps, mono, 60 ms Opus packets), recorded
headless from a fake microphone playing synthetic 1 kHz bursts on silence.
It contains no speech. Like phone recordings from the same API, it has no
Duration element, and its packet timestamps sit up to about 5 ms off the
60 ms grid, from the Web Audio downmix to one channel.

`record.py BROWSER` regenerates it: it writes the burst WAV, serves the
recording page on a loopback port, runs the browser headless with
`--use-fake-device-for-media-stream`, `--use-fake-ui-for-media-stream` and
`--use-file-for-fake-audio-capture`, and saves the posted recording. Bursts
start at 0.15, 0.5, 1.3, 2.4 and 3.2 seconds of the WAV; the recording
starts with the WAV, so they land near those source times. Recordings differ
from run to run in their jitter.

`tone-bursts-gap.webm` is derived by `derive_gap.py`: a stream-copy remux
whose `setts` bitstream filter delays packets from the eighth on by 0.6 s, as
a browser does when its recording clock starts before the microphone delivers.
The Opus payloads are unchanged, and the output is written to a pipe so it
keeps the duration-less container. The derivation is deterministic.
