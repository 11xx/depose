import json
import subprocess
import wave
from pathlib import Path




def audio_format(identifier, codec, *, language="en", original=True):
    return {"format_id": identifier, "acodec": codec, "vcodec": "none", "language": language,
            "format_note": "original" if original else "dubbed",
            "language_preference": 10 if original else -1}


class FakeTools:
    def __init__(self, formats=None, codec="opus", duration=121.25):
        self.formats = formats if formats is not None else [audio_format("251", "opus")]
        self.codec = codec
        self.duration = duration
        self.argv = []
        self.download_bytes = b"native downloaded audio\x00\xff"
        self.actual_info = None
        self.failed_tool = None
        self.actual_override = {}
        self.transcode_offset = 0.0
        self.decode_offset = 0.0
        self.no_timestamps = False
        self.discontinuous = False
        self.bad_wav = False
        self.packets = ()

    def __call__(self, argv):
        self.argv.append(list(argv))
        if argv[0] == self.failed_tool:
            raise subprocess.CalledProcessError(1, argv, stderr=b"fixture failure")
        output = b""
        if argv[1] in ("--version", "-version"):
            output = f"{argv[0]} fixture version 1\nconfiguration: fixture\n".encode()
        elif argv[0] == "yt-dlp" and "--dump-single-json" in argv:
            output = json.dumps({"id": "public-example", "formats": self.formats}).encode()
        elif argv[0] == "yt-dlp":
            identifier = argv[argv.index("-f") + 1]
            selected = next(fmt for fmt in self.formats if fmt["format_id"] == identifier)
            path = Path(argv[argv.index("-o") + 1].replace("%(ext)s", "webm" if selected["acodec"] == "opus" else "m4a"))
            path.write_bytes(self.download_bytes)
            self.actual_info = (json.dumps({**selected, **self.actual_override, "title": "Public example"},
                                          indent=3) + " \n").encode()
            path.with_suffix(".info.json").write_bytes(self.actual_info)
            self.codec = selected["acodec"]
            output = (str(path) + "\n").encode()
        elif argv[0] == "ffprobe" and "-show_entries" in argv:
            output = "".join(f"{pts},{duration}\n" for pts, duration in self.packets).encode()
        elif argv[0] == "ffprobe":
            codec = "opus" if Path(argv[-1]).suffix == ".opus" else self.codec
            output = json.dumps({"format": {"format_name": "matroska,webm", "duration": str(self.duration)},
                                 "streams": [{"index": 0, "codec_type": "audio", "codec_name": codec,
                                              "sample_rate": "48000", "channels": 2, "time_base": "1/1000"}]}).encode()
        elif argv[0] == "ffmpeg":
            path = Path(argv[-1])
            pcm = path.suffix == ".wav"
            rate = 16000 if pcm else 48000
            offset = self.decode_offset if pcm else self.transcode_offset
            samples = round(self.duration * rate)
            if pcm:
                with wave.open(str(path), "wb") as target:
                    target.setnchannels(2 if self.bad_wav else 1)
                    target.setsampwidth(2)
                    target.setframerate(rate)
                    target.writeframes(b"\x00\x00" * samples)
            else:
                path.write_bytes(b"derived opus audio")
            pts = round(offset * rate)
            stderr = (f"[Parsed_ashowinfo_0 @ fixture] n:0 pts:{pts} pts_time:{offset} "
                      f"fmt:s16 channels:1 rate:{rate} nb_samples:{samples}\n"
                      "[opus @ fixture] skip 312 / discard 0 samples due to side data\n").encode()
            if self.no_timestamps:
                stderr = b"no timestamp evidence\n"
            if self.discontinuous:
                stderr += (f"[Parsed_ashowinfo_0 @ fixture] n:1 pts:{pts + samples + rate} pts_time:999 "
                           f"fmt:s16 channels:1 rate:{rate} nb_samples:100\n").encode()
            return subprocess.CompletedProcess(argv, 0, b"", stderr)
        else:
            raise AssertionError(argv)
        return subprocess.CompletedProcess(argv, 0, output, b"")
