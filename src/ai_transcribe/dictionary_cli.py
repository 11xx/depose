"""Inspect and edit the user's personal dictionary."""
import sys

from . import dictionary, keys
from .commands import Parser, interruptible
from .domain import ProviderFailure


def main(argv):
    keys.adopt_environment()
    parser = Parser(prog="ai-transcribe dictionary", description=__doc__)
    commands = parser.add_subparsers(dest="verb")
    commands.add_parser("list", help="Print the dictionary document")
    commands.add_parser("check", help="Validate the dictionary")
    add = commands.add_parser("add", help="Add a canonical term")
    add.add_argument("term")
    add.add_argument("--setup", action="append", default=[], help="Restrict the entry to this setup; repeatable")
    add.add_argument("--recipient", action="append", default=[], help="Restrict hints to this exact route; repeatable")
    add.add_argument("--language", type=str.lower, help="Restrict the entry to this language tag")
    add.add_argument("--unambiguous", action="append", default=[], help="Literal mishearing to correct; repeatable")
    add.add_argument("--mishearing", action="append", default=[], help="Suggest a correction for this literal; repeatable")
    commands.add_parser("remove", help="Remove an exact canonical term").add_argument("term")
    try:
        with interruptible():
            args = parser.parse_args(argv)
            if args.verb is None:
                parser.print_help()
            elif args.verb == "list":
                print(dictionary.read().to_bytes().decode(), end="")
            elif args.verb == "check":
                print(f"Valid dictionary ({len(dictionary.read().entries)} entries)")
            elif args.verb == "add":
                dictionary.update(args.term, entry=dictionary.Entry(
                    args.term, tuple(args.setup), tuple(args.recipient), args.language,
                    tuple(args.unambiguous), tuple(args.mishearing)))
            else:
                dictionary.update(args.term)
    except ProviderFailure as exc:
        print(f"ai-transcribe: {exc.problem.code.value}: {exc.problem.message}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"ai-transcribe: invalid-request: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
    return 0
