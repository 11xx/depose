"""Commands over retained evidence and its contributions."""
from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

from . import keys
from .commands import Parser
from .domain import ErrorCode, ProviderFailure, Sha256, json_bytes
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
    prog = f"ai-transcribe evidence {operation}"
    if operation in ("correct", "enrich"):
        from .provider_cli import main
        return main([operation, *argv], prog="ai-transcribe evidence")
    if operation == "export":
        from .convert_cli import main
    elif operation == "reconcile":
        from .generation_reconcile import main
    else:
        from .custody import main
    return main(argv, prog=prog)


def _job_result(job):
    from .jobs import JobStore
    from .provider import job_result

    with JobStore(create=False) as store:
        result = job_result(job, store=store)
    if result.problems:
        raise ProviderFailure(result.problems[0])
    return result


def bundle_argument(value):
    """Resolve a job handle through verified store evidence, or use the supplied path."""
    if value.startswith("job-") and "/" not in value:
        job = _job_result(value)
        digest = (job.data or {}).get("manifest_sha256")
        if not digest:
            raise invalid("bundle", "Job has no verified retained bundle")
        return Path(job.data["bundle_dir"]), Sha256.parse(digest)
    return Path(value), None


def _path_parser(commands, operation, help_text):
    command = commands.add_parser(operation, help=help_text)
    command.add_argument("bundle")
    return command


def _bound_bundle(args):
    bundle, digest = bundle_argument(args.bundle)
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
        return publish_synthesis(Path(args.bundle), args.bundle_dir, synthesis)
    except ValueError as exc:
        raise invalid("synthesis", str(exc)) from exc


def main(argv):
    keys.adopt_environment()
    if argv and argv[0] in OPERATIONS:
        return _delegate(argv[0], argv[1:])

    parser = Parser(prog="ai-transcribe evidence")
    commands = parser.add_subparsers(dest="operation")
    for operation, description in OPERATIONS.items():
        commands.add_parser(operation, help=description)
    verify = _path_parser(commands, "verify", "Verify logical closure")
    verify.add_argument("--json", action="store_true", help="Print the verified bundle identity and status")
    view = _path_parser(commands, "view", "Print the verified consumer document for a bundle or job")
    view.add_argument("--status", action="store_true", help="Print retained job status and attempt counts")
    read = _path_parser(commands, "read", "Write one verified member's logical bytes")
    cat = _path_parser(commands, "cat", "Alias for read")
    for command in (read, cat):
        command.add_argument("path", help="Logical bundle-relative member path or manifest.json")
    for command in (verify, view, read, cat):
        command.add_argument("--manifest-sha256", type=_digest, help="Require this logical manifest digest")
    synthesis = _path_parser(commands, "synthesize", "Publish a supplied external synthesis")
    synthesis.add_argument("--input", type=Path, required=True, help="ai-transcribe-synthesis/1 JSON document")
    synthesis.add_argument("--bundle-dir", type=Path, required=True, help="Separate destination for the contribution")

    try:
        args = parser.parse_args(argv)
        if args.operation is None:
            parser.print_help()
        elif args.operation == "view" and args.status:
            from .jobs import JobStore
            from .provider import job_status
            from .result import envelope_exit_code

            if args.manifest_sha256 is not None:
                raise invalid("manifest_sha256", "--manifest-sha256 applies to the bundle view")
            with JobStore(create=False) as store:
                result = job_status(args.bundle, store=store)
            sys.stdout.buffer.write(result.to_bytes())
            return envelope_exit_code(result)
        elif args.operation in ("read", "cat"):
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
        print(f"ai-transcribe evidence: {exc.problem.code.value}: {exc.problem.message}", file=sys.stderr)
        return 2 if exc.problem.code is ErrorCode.INVALID_REQUEST else 1
    except (OSError, ValueError) as exc:
        print(f"ai-transcribe evidence: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0
