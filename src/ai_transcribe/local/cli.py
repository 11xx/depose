from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .assets import LocalError, LocalPaths
from .models import fetch_model, import_model, model_status, verify_model
from .runtime import install_runtime, prune_runtimes, runtime_status
from .snapshot import borrow_snapshot
from .families import ENGINES
from .executable import executable_status, register_executable


def main(argv: list[str]) -> int:
    from .. import keys
    keys.adopt_environment()
    parser = argparse.ArgumentParser(prog="ai-transcribe")
    groups = parser.add_subparsers(dest="group", required=True)
    local = groups.add_parser("local", help="Manage owned engine runtimes")
    commands = local.add_subparsers(dest="command", required=True)
    register = commands.add_parser("register", help="Pin an external executable and its reported version")
    register.add_argument("provider")
    register.add_argument("executable", type=Path)
    install = commands.add_parser("install")
    install.add_argument("engine", choices=ENGINES)
    install.add_argument("--profile", choices=("cuda", "cpu"), required=True)
    install.add_argument("--json", action="store_true", help="Emit the full runtime.json identity")
    status = commands.add_parser("status")
    status.add_argument("--verify", action="store_true", help="Rehash every installed runtime and model")
    prune = commands.add_parser("prune", help="Remove runtimes selected by no current lock")
    prune.add_argument("--yes", action="store_true", help="Remove candidates; otherwise only list them")
    prune.add_argument("--engine", choices=ENGINES, default="faster-whisper")
    models = groups.add_parser("models", help="Manage pinned model manifests")
    commands = models.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch")
    fetch.add_argument("--engine", choices=ENGINES, required=True)
    fetch.add_argument("--repo", required=True)
    fetch.add_argument("--revision", required=True)
    fetch.add_argument("--name")
    borrow = commands.add_parser("borrow", help="Register a verified shared Hugging Face snapshot without copying weights")
    borrow.add_argument("--engine", choices=("cohere-transcribe", "qwen3-align"), required=True)
    borrow.add_argument("--repo", required=True)
    borrow.add_argument("--revision", required=True)
    borrow.add_argument("--name")
    importing = commands.add_parser("import")
    importing.add_argument("directory", type=Path)
    importing.add_argument("--name")
    verify = commands.add_parser("verify")
    verify.add_argument("model", nargs="?", help="Pinned manifest digest or friendly name; omitted verifies all")
    args = parser.parse_args(argv)
    try:
        paths = LocalPaths()
        if args.group == "local":
            if args.command == "register":
                result = register_executable(args.provider, args.executable, paths=paths).identity
            elif args.command == "install":
                runtime = install_runtime(args.profile, paths=paths, engine=args.engine)
                record = runtime["record"]
                result = record if args.json else {
                    "engine": record["lock"]["engine"], "profile": record["lock"]["profile"],
                    "lock_digest": record["lock_digest"], "path": runtime["path"], "verified": True,
                }
            elif args.command == "prune":
                result = prune_runtimes(paths=paths, yes=args.yes, engine=args.engine)
            else:
                result = {"runtimes": runtime_status(paths, force=args.verify), "models": model_status(paths, force=args.verify),
                          "executables": executable_status(paths, force=args.verify)}
        elif args.command == "fetch":
            result = fetch_model(args.repo, args.revision, paths=paths, name=args.name, engine=args.engine)
        elif args.command == "borrow":
            result = borrow_snapshot(args.repo, args.revision, engine=args.engine, paths=paths, name=args.name)
        elif args.command == "import":
            result = import_model(args.directory, paths=paths, name=args.name)
        else:
            result = verify_model(args.model, paths=paths) if args.model else model_status(paths, force=True)
        print(json.dumps(result, ensure_ascii=False, sort_keys=True))
        if isinstance(result, list) and any(not record["verified"] for record in result):
            return 1
        return 0
    except LocalError as exc:
        print(json.dumps({"error": exc.as_dict()}, sort_keys=True), file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"ai-transcribe: error: {exc}", file=sys.stderr)
        return 1
