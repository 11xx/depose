"""The per-user overlay of verified OpenRouter duration prices."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import sys
from datetime import datetime

from . import cloud_candidates
from . import openrouter
from .. import _durability as disk
from ..domain import json_bytes
from ..jobs import default_job_directory
from ..keys import adopt_environment

_FILE = "openrouter-prices.json"


def _read(root):
    try:
        data = json.loads(disk.read_regular(root, _FILE))
    except FileNotFoundError:
        return {}
    if data["schema"] != 1:
        raise ValueError("unknown price overlay schema")
    return {model: openrouter.PublicPrice.from_dict(value) for model, value in data["prices"].items()}


def _eligible(row):
    return row.backend == "openrouter" and row.promotion is None


def _applies(observation, row):
    return _eligible(row) and observation is not None and observation.observed_on >= row.price_observed_on


def effective_rows(rows):
    """Read a complete committed overlay, falling back to dated packaged rows if unavailable."""
    try:
        root = disk.open_directory(default_job_directory().parent)
        try:
            prices = _read(root)
        finally:
            os.close(root)
    except (OSError, ValueError, TypeError, KeyError, RecursionError, AttributeError):
        return rows
    return tuple(prices[row.model].apply(row) if _applies(prices.get(row.model), row) else row for row in rows)


def _merge(observations, baseline):
    """Keep distinct updates and let the later-started read win on overlap."""
    root = disk.open_directory(default_job_directory().parent, create=True)
    try:
        fcntl.flock(root, fcntl.LOCK_EX)
        prices = _read(root)
        accepted = {}
        for model, quote in observations.items():
            prior = prices.get(model)
            if prior is not None and prior.observed_on < baseline[model].price_observed_on:
                prior = None
            if prior is not None and datetime.fromisoformat(prior.observed_at) >= datetime.fromisoformat(quote.observed_at):
                accepted[model] = ("superseded by a newer observation", prior)
                continue
            old_rate = prior.rate if prior else baseline[model].usd_per_1000min
            status = "verified (rate unchanged)" if old_rate == quote.rate else "rate updated"
            accepted[model] = (status, quote)
            prices[model] = quote
        disk.replace_bytes_at(root, _FILE, json_bytes(
            {"schema": 1, "prices": {model: price.to_dict() for model, price in prices.items()}}))
        return accepted
    finally:
        os.close(root)


def _refresh():
    rows = cloud_candidates()
    observations, refused = {}, {}
    for row in rows:
        route = f"{row.backend}:{row.model}"
        if not _eligible(row):
            refused[route] = "uses a manually sourced rate"
            continue
        try:
            observations[row.model] = openrouter.quote(row.model)
        except openrouter.PriceUnavailable as exc:
            refused[route] = str(exc)
    if observations:
        try:
            accepted = _merge(observations, {row.model: row for row in rows if _eligible(row)})
        except (OSError, ValueError, TypeError, KeyError, RecursionError, AttributeError):
            print("model refresh: could not read or update the price overlay", file=sys.stderr)
            for model in observations:
                refused[f"openrouter:{model}"] = "could not commit the verified price"
            observations.clear()
        else:
            for model, (status, quote) in accepted.items():
                print(f"openrouter:{model}  {status}  {quote.rate:g} USD/1,000 min ({quote.observed_on})")
    for route, reason in refused.items():
        print(f"{route}  not refreshed: {reason}")
    return 0 if observations else 1


def main(argv):
    adopt_environment()
    parser = argparse.ArgumentParser(prog="ai-transcribe model", description="Transcription models and public prices.")
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("refresh", help="Verify public OpenRouter duration prices and update local state")
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    return _refresh()
