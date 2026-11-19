"""Render inference progress on stderr without mixing it with the result."""
import re

_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")


def _clean(value):
    return _CONTROL.sub("?", str(value))


class Progress:
    def __init__(self, stream):
        self.stream = stream
        self.tty = stream.isatty()
        self.width = 0
        self.route = None

    def finish(self):
        if self.width:
            try:
                print(file=self.stream, flush=True)
            except OSError:
                pass
            self.width = 0

    def __call__(self, phase, **detail):
        if phase == "fallback":
            self.finish()
            print(f"Fallback: {_clean(detail['previous'])} -> {_clean(detail['route'])} ({_clean(detail['reason'])})",
                  file=self.stream, flush=True)
        if not self.tty:
            return
        if phase != "chunk":
            self.finish()
            if phase != "fallback":
                print(" ".join(("Phase:", phase, *map(_clean, detail.values()))), file=self.stream, flush=True)
        else:
            route = _clean(detail["route"])
            if self.route != route:
                self.finish()
                self.route = route
            line = f"Chunk {detail['chunk']}/{detail['chunks']}: {route}"
            print("\r" + line.ljust(self.width), end="", file=self.stream, flush=True)
            self.width = len(line)
