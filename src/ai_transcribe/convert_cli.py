"""Command shell for deterministic transcript conversions."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .convert import FORMATS, convert, descriptor_path
from .domain import ErrorCode, Processing, ProviderEnvelope, ProviderFailure, Status


class Parser(argparse.ArgumentParser):
    def error(self, message):
        from .convert import _request_error
        raise _request_error("arguments", message)


def main(argv, *, prog="ai-transcribe convert"):
    from . import keys
    keys.adopt_environment()
    parser = Parser(prog=prog)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--projection", help="Projection ID; defaults to the primary or latest contribution")
    parser.add_argument("--format", choices=FORMATS, required=True)
    parser.add_argument("--compare", action="append", default=[], help="Additional projection ID for diff-md")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--json", action="store_true")
    try:
        args = parser.parse_args(argv)
        result = convert(args.bundle, projection=args.projection, format=args.format, output=args.output, comparisons=tuple(args.compare))
    except ProviderFailure as exc:
        if "--json" in argv:
            envelope = ProviderEnvelope("convert", status=Status(Processing.FAILED), problems=(exc.problem,))
            print(envelope.to_bytes().decode("utf-8"), end="")
        else:
            print(f"ai-transcribe convert: {exc.problem.code.value}: {exc}", file=sys.stderr)
        return 2 if exc.problem.code is ErrorCode.INVALID_REQUEST else 1
    if result.converter.options.get("chunk_only") and not args.json:
        print("Timing: chunk-only inference-window intervals are present", file=sys.stderr)
    if args.json:
        print(result.to_bytes().decode("utf-8"), end="")
    else:
        print(f"Wrote {args.output} and {descriptor_path(args.output)}")
    return 0
