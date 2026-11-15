from dataclasses import replace
from pathlib import Path


from support.media_stages import FakeTools


class TransportTools(FakeTools):
    def __call__(self, argv):
        if argv[0] == "ffmpeg" and "-af" in argv and argv[argv.index("-af") + 1].startswith("atrim="):
            import re
            import subprocess
            import wave
            self.argv.append(argv)
            start, end = map(int, re.search(r'start_sample=(\d+):end_sample=(\d+)', argv[argv.index("-af") + 1]).groups())
            output = Path(argv[-1])
            if output.suffix == ".wav":
                with wave.open(argv[argv.index("-i") + 1], "rb") as source:
                    source.setpos(start)
                    audio = source.readframes(end - start)
                with wave.open(str(output), "wb") as target:
                    target.setnchannels(1)
                    target.setsampwidth(2)
                    target.setframerate(16000)
                    target.writeframes(audio)
            else:
                output.write_bytes(f"encoded {start}:{end}".encode())
            return subprocess.CompletedProcess(argv, 0, b"", b"example transport log")
        return super().__call__(argv)


def cloud_request(request, model="gpt-transcribe"):
    return replace(request, engine="openai", model=model)
