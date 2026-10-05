"""Compatibility imports for the library-owned cloud presets."""
from .catalog import presets as _presets

__all__ = [name for name in dir(_presets) if not name.startswith("_")]


def __getattr__(name):
    return getattr(_presets, name)


def __dir__():
    return dir(_presets)
