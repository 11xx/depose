"""Command shell for deterministic transcript conversions."""
from __future__ import annotations

import sys
from pathlib import Path

from .commands import Parser
from .request import add_flags, flag_values
from .stage_tools import invalid

from .convert import FORMATS, convert, descriptor_path
from .domain import ErrorCode, Processing, ProviderEnvelope, ProviderFailure, Status


def main(argv, *, prog="depose evidence export"):
    from . import keys
    keys.adopt_environment()
    parser = Parser(prog=prog)
    parser.description = "Convert a retained projection or regenerate the transcript directory's exports."
    add_flags(parser, only={"source.location", "source.info_json", "output.dir", "output.primary"})
    parser.add_argument("--projection", help="Projection ID; defaults to the primary or latest contribution")
    parser.add_argument("--synthesis", nargs="?", const="authoritative", default=None, metavar="ID",
                        help="Export a verified transcript synthesis (defaults to latest authoritative synthesis)")
    parser.add_argument("--format", choices=FORMATS)
    parser.add_argument("--compare", action="append", default=[], help="Additional projection ID for diff-md")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--json", action="store_true")
    try:
        args = parser.parse_args(argv)
        flags = flag_values(args)
        source = flags.get("source.location")
        if args.format is None:
            if args.output or args.compare or args.projection or args.synthesis or args.json:
                raise invalid("arguments", "Conversion needs --format and --output")
            from . import settings, setups
            from .everyday import render_only, transcripts_directory

            loaded = settings.read()
            default_setup = loaded.setups.get(setups.DEFAULT, {})
            configured_dir = default_setup["output.dir"] if "output.dir" in default_setup else loaded.values.get("output.dir")
            output_dir = flags.get("output.dir") or configured_dir or transcripts_directory()
            return render_only(source, output_dir=output_dir,
                               info_json=flags.get("source.info_json"), promote=flags.get("output.primary", False))
        if args.output is None or not source or set(flags) != {"source.location"}:
            raise invalid("arguments", "Conversion needs a bundle and --output")
        if args.synthesis is not None:
            if args.projection or args.compare:
                raise invalid("arguments", "--synthesis cannot be combined with --projection or --compare")
            from .domain import json_bytes
            from .synthesis import export_synthesis

            descriptor = export_synthesis(Path(source), selector=args.synthesis, format=args.format, output=args.output)
            if args.json:
                print(json_bytes(descriptor).decode("utf-8"), end="")
            else:
                print(f"Wrote {args.output} and {descriptor_path(args.output)}")
            return 0
        result = convert(Path(source), projection=args.projection, format=args.format, output=args.output,
                         comparisons=tuple(args.compare))
    except ProviderFailure as exc:
        if "--json" in argv:
            envelope = ProviderEnvelope("convert", status=Status(Processing.FAILED), problems=(exc.problem,))
            print(envelope.to_bytes().decode("utf-8"), end="")
        else:
            print(f"{prog}: {exc.problem.code.value}: {exc}", file=sys.stderr)
        return 2 if exc.problem.code is ErrorCode.INVALID_REQUEST else 1
    if result.converter.options.get("chunk_only") and not args.json:
        print("Timing: chunk-only inference-window intervals are present", file=sys.stderr)
    if args.json:
        print(result.to_bytes().decode("utf-8"), end="")
    else:
        print(f"Wrote {args.output} and {descriptor_path(args.output)}")
    return 0
