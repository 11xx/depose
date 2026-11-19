"""Private writable paths for a call that retains no evidence."""
import os
import shutil
import sys
import tempfile
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from ..local.assets import verification_scratch
from ..request import RETENTION

_work = ContextVar("transcription_scratch", default=None)


def current():
    return _work.get()


@contextmanager
def scoped(request):
    work = current()
    if work is not None or request[RETENTION] == "evidence":
        yield work
        return
    with tempfile.TemporaryDirectory(prefix="ai-transcribe-") as directory:
        work = Path(directory).absolute()
        token = _work.set(work)
        verification = verification_scratch.set(work / "verification")
        try:
            yield work
        finally:
            verification_scratch.reset(verification)
            _work.reset(token)


@contextmanager
def spooled_source(request, stdin=None):
    """Keep streamed audio private for as long as a plan or a run needs it."""
    if request["source.location"] != "-":
        yield request
        return
    with tempfile.TemporaryDirectory(prefix="ai-transcribe-stdin-", dir=current()) as directory:
        path = Path(directory) / "standard-input"
        with path.open("wb") as stream:
            shutil.copyfileobj(stdin or sys.stdin.buffer, stream, length=64 * 1024)
        yield request.with_values({"source.location": str(path)})


def child_environment(environment=None, *, private_home=False):
    """Keep subprocess caches and temporary files within the current call."""
    work = current()
    if work is None:
        return environment
    paths = {"HOME": str(work), "XDG_CONFIG_HOME": str(work / "config"),
             "XDG_DATA_HOME": str(work / "data"), "XDG_STATE_HOME": str(work / "state")} if private_home else {}
    return {**(os.environ if environment is None else environment), **paths,
            "TMPDIR": str(work), "TMP": str(work), "TEMP": str(work),
            "XDG_CACHE_HOME": str(work), "CUDA_CACHE_PATH": str(work / "cuda"),
            "PYTHONDONTWRITEBYTECODE": "1"}
