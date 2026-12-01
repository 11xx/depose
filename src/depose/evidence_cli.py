"""Commands over retained evidence and its contributions."""
from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

from . import keys
from .commands import Parser, emit_envelope, interruptible
from .domain import ErrorCode, Processing, ProviderEnvelope, ProviderFailure, Sha256, Status, json_bytes
from .evidence import inspect_bundle
from .stage_tools import invalid

OPERATIONS = {
    "export": "Convert a verified projection",
    "correct": "Publish a literal-rule correction",
    "enrich": "Run an explicit alignment or language pass",
    "reconcile": "Look up unresolved generations",
    "custody": "Manage custody evidence for a bundle",
}


def _delegate(operation, argv):
    prog = f"depose evidence {operation}"
    if operation in ("correct", "enrich"):
        return _contribute(operation, argv, prog)
    if operation == "export":
        from .export_cli import main
    elif operation == "reconcile":
        from .generation_reconcile import main
    else:
        from .custody import main
    return main(argv, prog=prog)


def _add_store_selector(parser, *, include_setup=True):
    if include_setup:
        parser.add_argument("--setup", metavar="NAME",
                            help="Named setup whose state.jobs_dir selects the job store (default: cli)")
    parser.add_argument("--jobs-dir", metavar="PATH",
                        help="Job-store directory, overriding config and setup state.jobs_dir")


def _contribute(operation, argv, prog):
    parser = Parser(prog=prog, description=OPERATIONS[operation])
    parser.add_argument("source", help="Job handle or evidence bundle")
    parser.add_argument("--projection", help="Projection ID; defaults to the primary or latest contribution")
    parser.add_argument("--bundle-dir", help="Separate destination for the contribution")
    parser.add_argument("--operation-key")
    parser.add_argument("--json", action="store_true", help="Print the contribution envelope")
    if operation == "correct":
        rules = parser.add_mutually_exclusive_group(required=True)
        rules.add_argument("--rules", type=Path, help="ai-transcribe-correction-rules/1 JSON document")
        rules.add_argument("--dictionary", action="store_true", help="Use the personal dictionary")
        parser.add_argument("--setup", metavar="NAME",
                            help="Named setup for the job store (default: cli) and, with --dictionary, dictionary rules (default: evidence)")
        _add_store_selector(parser, include_setup=False)
    else:
        parser.add_argument("--source-path", help="Candidate source media; SHA-256 must match acquisition")
        parser.add_argument("--align", action="store_true")
        parser.add_argument("--identify-language", action="store_true")
        parser.add_argument("--language")
        parser.add_argument("--route")
        parser.add_argument("--profile", choices=("cpu", "cuda"))
        _add_store_selector(parser)

    try:
        with interruptible():
            args = parser.parse_args(argv)
            common = dict(projection=args.projection, bundle_dir=args.bundle_dir, operation_key=args.operation_key,
                          setup=args.setup, jobs_dir=args.jobs_dir)
            if operation == "correct":
                from .correct import correct
                from .dictionary import correction_rules

                rules = correction_rules(args.setup or "evidence") if args.dictionary else args.rules
                result = correct(args.source, rules, **common)
            else:
                from .enrich import enrich

                result = enrich(args.source, align=args.align, identify_language=args.identify_language,
                                language=args.language, route=args.route, profile=args.profile,
                                source_path=args.source_path, **common)
    except ProviderFailure as exc:
        result = ProviderEnvelope(operation, status=Status(Processing.FAILED), problems=(exc.problem,))
    except (OSError, ValueError, TypeError):
        problem = invalid(operation, "Contribution requires readable evidence and valid options").problem
        result = ProviderEnvelope(operation, status=Status(Processing.FAILED), problems=(problem,))
    except KeyboardInterrupt:
        result = ProviderEnvelope(operation, status=Status(Processing.CANCELLED))
    return emit_envelope(result, "--json" in argv)


def _job_result(job, *, setup=None, jobs_dir=None):
    from .jobs import JobStore, default_job_directory
    from .provider import job_result

    with JobStore(default_job_directory(setup=setup, jobs_dir=jobs_dir), create=False) as store:
        result = job_result(job, store=store)
    return result


def bundle_argument(value, *, setup=None, jobs_dir=None):
    """Resolve a job handle through verified store evidence, or use the supplied path."""
    if value.startswith("job-") and "/" not in value:
        job = _job_result(value, setup=setup, jobs_dir=jobs_dir)
        digest = (job.data or {}).get("manifest_sha256")
        if not digest:
            if job.problems:
                raise ProviderFailure(job.problems[0])
            raise invalid("bundle", "Job has no verified retained bundle")
        return Path(job.data["bundle_dir"]), Sha256.parse(digest)
    return Path(value), None


def _path_parser(commands, operation, help_text):
    command = commands.add_parser(operation, help=help_text)
    command.add_argument("bundle")
    return command


def _bound_bundle(args):
    bundle, digest = bundle_argument(args.bundle, setup=args.setup, jobs_dir=args.jobs_dir)
    if digest is not None and args.manifest_sha256 is not None and digest != args.manifest_sha256:
        raise invalid("manifest_sha256", "Digest does not match the stored job")
    return bundle, digest or args.manifest_sha256


def _digest(value):
    try:
        return Sha256.parse(value)
    except ValueError as exc:
        raise invalid("manifest_sha256", "Expected a lowercase SHA-256 digest") from exc


def _synthesize(args):
    from .synthesis import Synthesis, publish_synthesis

    try:
        limit = 8 * 1024 * 1024
        with args.input.open("rb") as source:
            body = source.read(limit + 1)
        if len(body) > limit:
            raise ValueError("Document exceeds 8 MiB")
        synthesis = Synthesis.from_bytes(body)
        return publish_synthesis(Path(args.bundle), args.bundle_dir, synthesis,
                                 extra_sources=tuple(args.source))
    except ValueError as exc:
        raise invalid("synthesis", str(exc)) from exc


def main(argv):
    keys.adopt_environment()
    if argv and argv[0] in OPERATIONS:
        return _delegate(argv[0], argv[1:])

    parser = Parser(prog="depose evidence")
    commands = parser.add_subparsers(dest="operation")
    for operation, description in OPERATIONS.items():
        commands.add_parser(operation, help=description)
    verify = _path_parser(commands, "verify", "Verify logical closure")
    verify.add_argument("--json", action="store_true", help="Print the verified bundle identity and status")
    view = _path_parser(commands, "view", "Print the verified consumer document for a bundle or job")
    view.add_argument("--status", action="store_true", help="Print retained job status and attempt counts")
    read = _path_parser(commands, "read", "Write one verified member's logical bytes")
    read.add_argument("path", help="Logical bundle-relative member path or manifest.json")
    for command in (verify, view, read):
        command.add_argument("--manifest-sha256", type=_digest, help="Require this logical manifest digest")
        _add_store_selector(command)
    synthesis = _path_parser(commands, "synthesize", "Publish a supplied external synthesis")
    synthesis.add_argument("--source", type=Path, action="append", default=[],
                           help="Additional verified source bundle sharing the same input audio SHA-256 (repeatable)")
    synthesis.add_argument("--input", type=Path, required=True,
                           help="ai-transcribe-synthesis/2 (or legacy /1) JSON document")
    synthesis.add_argument("--bundle-dir", type=Path, required=True, help="Separate destination for the contribution")

    try:
        args = parser.parse_args(argv)
        if args.operation is None:
            parser.print_help()
        elif args.operation == "view" and args.status:
            from .jobs import JobStore, default_job_directory
            from .provider import job_status
            from .result import envelope_exit_code

            if args.manifest_sha256 is not None:
                raise invalid("manifest_sha256", "--manifest-sha256 applies to the bundle view")
            with JobStore(default_job_directory(setup=args.setup, jobs_dir=args.jobs_dir), create=False) as store:
                result = job_status(args.bundle, store=store)
            sys.stdout.buffer.write(result.to_bytes())
            return envelope_exit_code(result)
        elif args.operation == "read":
            with tempfile.SpooledTemporaryFile(max_size=1024 * 1024) as spool:
                bundle, pin = _bound_bundle(args)
                inspect_bundle(bundle, member=(args.path, spool), manifest_sha256=pin)
                spool.seek(0)
                shutil.copyfileobj(spool, sys.stdout.buffer)
        elif args.operation == "view":
            from .evidence_view import view
            bundle, pin = _bound_bundle(args)
            sys.stdout.buffer.write(json_bytes(view(bundle, manifest_sha256=pin)))
        elif args.operation == "synthesize":
            sys.stdout.buffer.write(json_bytes(_synthesize(args)))
        else:
            bundle, pin = _bound_bundle(args)
            body, manifest = inspect_bundle(bundle, manifest_sha256=pin)
            if args.json:
                sys.stdout.buffer.write(json_bytes({"bundle_id": str(manifest.id), "job_id": str(manifest.job_id),
                    "manifest_sha256": str(Sha256.of(body)), "status": manifest.status.to_dict()}))
            else:
                print("Bundle verified")
    except ProviderFailure as exc:
        # Older evidence readers distinguish corrupt bundles from unavailable readers by this prefix.
        program = "ai-transcribe" if exc.problem.code is ErrorCode.BUNDLE_INVALID else "depose"
        print(f"{program} evidence: {exc.problem.code.value}: {exc.problem.message}", file=sys.stderr)
        return 2 if exc.problem.code is ErrorCode.INVALID_REQUEST else 1
    except (OSError, ValueError) as exc:
        print(f"depose evidence: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0
