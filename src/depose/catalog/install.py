"""Public model releases bundled with this version of Depose."""
from pathlib import Path
import tomllib

from ..local.families import MODEL_PINS

with Path(__file__).with_suffix(".toml").open("rb") as stream:
    _data = tomllib.load(stream)


def _release(row):
    engine = row["engine"]
    if engine in MODEL_PINS:
        return engine, *MODEL_PINS[engine]
    return engine, row["repo"], row["revision"]


RELEASES = {name: _release(row) for name, row in _data["releases"].items()}
WEIGHT_BYTES = {name: row["bytes"] for name, row in _data["releases"].items()}
BENCHMARKS = _data["benchmarks"]
