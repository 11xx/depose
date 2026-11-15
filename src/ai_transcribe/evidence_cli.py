"""Inspect logical evidence bytes without inference or credential lookup."""
from __future__ import annotations

import sys
from pathlib import Path

from .domain import ErrorCode, EvidenceManifest, ProviderFailure
from .evidence import read_bytes, verify_bundle
from .everyday import _artifact_bytes
from .provider_cli import Parser


def main(argv):
    from . import keys
    keys.adopt_environment()
    parser = Parser(prog="ai-transcribe evidence")
    commands = parser.add_subparsers(dest="operation", required=True)
    cat = commands.add_parser("cat", help="Write a verified member's logical bytes to stdout")
    cat.add_argument("bundle", type=Path)
    cat.add_argument("path", help="Logical bundle-relative member path")
    verify = commands.add_parser("verify", help="Verify logical closure without inference")
    verify.add_argument("bundle", type=Path)
    try:
        args = parser.parse_args(argv)
        manifest_bytes = read_bytes(args.bundle / "manifest.json")
        problems = verify_bundle(args.bundle)
        if problems:
            raise ProviderFailure(problems[0])
        if read_bytes(args.bundle / "manifest.json") != manifest_bytes:
            raise OSError("Manifest changed during inspection")
        if args.operation == "verify":
            print("Bundle verified")
        else:
            manifest = EvidenceManifest.from_bytes(manifest_bytes)
            body = manifest_bytes if args.path == "manifest.json" else _artifact_bytes(args.bundle, manifest, args.path)
            sys.stdout.buffer.write(body)
    except ProviderFailure as exc:
        print(f"ai-transcribe evidence: {exc.problem.code.value}: {exc.problem.message}", file=sys.stderr)
        return 2 if exc.problem.code is ErrorCode.INVALID_REQUEST else 1
    except (OSError, ValueError) as exc:
        print(f"ai-transcribe evidence: {exc}", file=sys.stderr)
        return 1
    return 0
