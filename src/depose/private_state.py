"""Open private per-user state through verified directory descriptors."""
import os
import stat
from contextlib import contextmanager

from . import _durability


def check_private(fd, *, directory=False, linked=False):
    """Refuse state not privately owned. `linked` accepts a regular file with further hard links."""
    info = os.fstat(fd)
    kind = stat.S_ISDIR if directory else stat.S_ISREG
    if (not kind(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077
            or not directory and not linked and info.st_nlink != 1):
        raise OSError("Unsafe dictation state")


@contextmanager
def private_directory(path, *, create=False):
    fd = _durability.open_directory(path, create=create)
    try:
        check_private(fd, directory=True)
        yield fd
    finally:
        os.close(fd)
