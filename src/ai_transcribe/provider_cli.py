"""JSON command shell for durable provider operations."""
from __future__ import annotations

import sys
from pathlib import Path

from .commands import Parser, call_request, interruptible, parse, request_parser
from .domain import ErrorCode, Problem, Processing, ProviderEnvelope, ProviderFailure, Status
from .provider import job_status, enrich
from .request import flag_values
from .result import envelope_exit_code as exit_code
from .model_cli import add_listing_flags, listing
from .stage_tools import invalid

def warn_explicit_language_hints(request):
    from .catalog import presets
    from .surface import named_route, route_selector
    engine, model, _ = named_route(request)
    selectors = [(engine, model)] if engine else []
    selectors.extend(route_selector(spec)[:2] for spec in request["routing.also"])
    for engine, model in dict.fromkeys(selectors):
        candidate = presets.builtin_candidate(model)
        if (candidate and candidate.backend == engine and candidate.auto_requires_language_hint
                and not any(hint.strip() for hint in request["hints.languages"])):
            print(f"{engine}:{model}: language-hint-required: unhinted output may translate the speech", file=sys.stderr)


def provide_request(argv):
    """The request `provide SOURCE --bundle-dir DIR` names: its flags as request fields over the `evidence` setup."""
    parser = request_parser("ai-transcribe provide", "Write an evidence bundle for a source and print the job's envelope.")
    parser.add_argument("--engine", help="Engine or backend of the model --model names")
    arguments = parse(parser, argv)
    flags = flag_values(arguments)
    if arguments.engine is not None:
        if "routing.model" not in flags or "routing.preset" in flags:
            raise invalid("arguments", "select --engine and --model together, or a --preset")
        setattr(arguments, "routing.model", f"{arguments.engine}:{flags['routing.model']}")
    request = call_request(arguments, default_setup="evidence")
    if request["source.location"] is None or request["output.bundle_dir"] is None:
        raise invalid("arguments", "provide takes a SOURCE and --bundle-dir")
    return request


def main(argv, *, prog="ai-transcribe"):
    from . import keys
    keys.adopt_environment()
    parser = Parser(prog=prog)
    commands = parser.add_subparsers(dest="command", required=True)
    provider = commands.add_parser("provider")
    add_listing_flags(provider.add_subparsers(dest="operation", required=True).add_parser("list"))
    jobs = commands.add_parser("jobs")
    job_commands = jobs.add_subparsers(dest="operation", required=True)
    status = job_commands.add_parser("status")
    status.add_argument("job")
    status.add_argument("--json", action="store_true")
    compaction = job_commands.add_parser("compact", help="Explicitly discard embedded cloud payload audio")
    compaction.add_argument("--store-dir", type=Path, help="Job-store directory; defaults to the configured state directory")
    compaction.add_argument("--vacuum", action="store_true", help="Return free database pages to the filesystem")
    compaction.add_argument("--json", action="store_true")
    commands.add_parser("provide", add_help=False)
    enrichment = commands.add_parser("enrich")
    enrichment.add_argument("source")
    enrichment.add_argument("--source-path", help="Candidate source media; SHA-256 must match acquisition")
    enrichment.add_argument("--align", action="store_true")
    enrichment.add_argument("--identify-language", action="store_true")
    enrichment.add_argument("--language")
    enrichment.add_argument("--route")
    enrichment.add_argument("--profile", choices=("cpu", "cuda"))
    enrichment.add_argument("--projection")
    enrichment.add_argument("--bundle-dir")
    enrichment.add_argument("--operation-key")
    enrichment.add_argument("--json", action="store_true")
    correction = commands.add_parser("correct", help="Publish a literal-rule correction of a complete projection")
    correction.add_argument("source", help="Job handle or evidence bundle")
    rule_source = correction.add_mutually_exclusive_group(required=True)
    rule_source.add_argument("--rules", type=Path, help="ai-transcribe-correction-rules/1 JSON document")
    rule_source.add_argument("--dictionary", action="store_true", help="Use the personal dictionary")
    correction.add_argument("--setup", help="Scope for dictionary rules (default: evidence)")
    correction.add_argument("--projection", help="Projection ID; defaults to the primary or latest contribution")
    correction.add_argument("--bundle-dir")
    correction.add_argument("--operation-key")
    correction.add_argument("--json", action="store_true")
    try:
        with interruptible():
            if argv[0] == "provide":
                from . import engine
                request = provide_request(argv[1:])
                warn_explicit_language_hints(request)
                result = engine.execute(request, surface="provide").envelope
            else:
                args = parser.parse_args(argv)
                if args.command == "provider":
                    result = listing(args, operation="provider list")
                elif args.command == "enrich":
                    result = enrich(args.source, align=args.align, identify_language=args.identify_language,
                                    language=args.language, route=args.route, profile=args.profile,
                                    projection=args.projection, bundle_dir=args.bundle_dir, operation_key=args.operation_key,
                                    source_path=args.source_path)
                elif args.command == "correct":
                    from .correct import correct
                    if args.dictionary:
                        from .dictionary import correction_rules
                        rules = correction_rules(args.setup or "evidence")
                    elif args.setup:
                        raise invalid("setup", "--setup requires --dictionary")
                    else:
                        rules = args.rules
                    result = correct(args.source, rules, projection=args.projection, bundle_dir=args.bundle_dir,
                                     operation_key=args.operation_key)
                elif args.operation == "compact":
                    from .jobs import JobStore
                    with JobStore(args.store_dir, create=False) as store:
                        report = store.compact_payloads(vacuum=args.vacuum)
                    result = ProviderEnvelope("jobs compact", status=Status(Processing.SUCCEEDED), data=report)
                else:
                    result = job_status(args.job)
    except ProviderFailure as exc:
        result = ProviderEnvelope(argv[0], status=Status(Processing.FAILED), problems=(exc.problem,))
    except (ValueError, TypeError) as exc:
        result = ProviderEnvelope(argv[0], status=Status(Processing.FAILED),
            problems=(Problem.make(ErrorCode.INVALID_REQUEST, str(exc), arguments={"operation": argv[0]}),))
    except KeyboardInterrupt:
        result = ProviderEnvelope(argv[0], status=Status(Processing.CANCELLED))
    print(result.to_bytes().decode(), end="")
    return exit_code(result)
