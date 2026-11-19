"""The one-off key variables, and their removal from a process environment.

This module imports nothing but the standard library and sits beside the workers, which an owned
runtime carries without the rest of the package, so a worker can call `remove` before it loads
anything else.
"""
from __future__ import annotations

import os

BACKENDS = ("openai", "openrouter", "elevenlabs")


def variable(backend: str) -> str:
    return f"DEPOSE_{backend.upper()}_API_KEY"


def legacy_variable(backend: str) -> str:
    return f"AI_TRANSCRIBE_{backend.upper()}_API_KEY"


def remove() -> dict[str, str]:
    """Take every backend's one-off variable out of this process's environment and return what was set.

    No child started afterwards inherits a key.
    """
    values = {}
    for backend in BACKENDS:
        legacy = os.environ.pop(legacy_variable(backend), None)
        value = os.environ.pop(variable(backend), legacy)
        if value is not None:
            values[backend] = value
    return values
