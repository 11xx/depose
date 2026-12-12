"""Plan, check and install a named model and its owned runtime together."""
from __future__ import annotations

import json
import sys

from ..catalog.install import RELEASES, WEIGHT_BYTES
from ..progress import Progress
from .assets import HEX_DIGEST, MODEL_SCHEMA, LocalError, LocalPaths, read_json
from .download import PublicFetcher
from .families import FAST_MODEL, profiles
from .models import _set_name, fetch_model, verify_model
from .runtime import install_runtime, verify_runtime


def add_commands(commands):
    for verb, description in (
        ("local", "Show local models, download sizes and readiness without network access"),
        ("install", "Install a pinned model and runtime, or repair missing assets"),
        ("update", "Apply the model revision and runtime shipped with this version of Depose"),
    ):
        parser = commands.add_parser(verb, help=description, description=description)
        if verb != "local":
            parser.add_argument("name", choices=("fast", *RELEASES), help="fast selects Parakeet TDT v3")
            parser.add_argument("--dry-run", action="store_true", help="Show the plan without downloading")
        parser.add_argument("--profile", choices=("cuda", "cpu"), default="cuda", help="Device profile (default cuda)")
        parser.add_argument("--json", action="store_true", help="Print the installation state as JSON")


def inspect(name, profile, paths, runtimes):
    engine, repo, revision = RELEASES[name]
    model = None
    registry = read_json(paths.names) if paths.names.exists() else {"schema": MODEL_SCHEMA, "names": {}}
    if registry.get("schema") != MODEL_SCHEMA or not isinstance(registry.get("names"), dict):
        raise ValueError("Invalid model name map")
    selected = registry["names"].get(name)
    if selected is not None:
        if not HEX_DIGEST.fullmatch(selected):
            raise ValueError("Invalid model digest")
        try:
            model = verify_model(name, paths=paths, force=False)
        except LocalError:
            state = "repair"
        else:
            manifest = model["manifest"]
            state = "ready" if (manifest["engine"], manifest["repo"], manifest["revision"]) == RELEASES[name] else "different"
    else:
        state = "missing"
    if engine not in runtimes:
        try:
            runtime = verify_runtime(profile, engine=engine, paths=paths)
            runtimes[engine] = runtime["record"]["identity_digest"]
        except LocalError:
            runtimes[engine] = None
    ready = state == "ready" and runtimes[engine] is not None
    command = "update" if state == "different" else "install"
    return {"name": name, "profile": profile, "engine": engine, "repo": repo, "revision": revision,
            "installed_revision": model["manifest"]["revision"] if model else None,
            "manifest_digest": selected,
            "runtime_digest": runtimes[engine], "model_state": state, "ready": ready,
            "model_bytes": WEIGHT_BYTES[name], "download_bytes": 0 if state == "ready" else WEIGHT_BYTES[name],
            "action": None if ready else f"depose model {command} {name} --profile {profile}"}


def ensure(row, paths, update, progress):
    if row["ready"]:
        return row
    name, profile, engine = row["name"], row["profile"], row["engine"]
    if row["model_state"] == "different" and not update:
        raise LocalError("model-conflict", f"{name} already points to a different verified model. "
                         "Updating changes the name and keeps the previous files.", row["action"])
    if not row["runtime_digest"]:
        if progress:
            progress("install runtime", engine=engine, profile=profile)
        install_runtime(profile, engine=engine, paths=paths)
    if row["model_state"] != "ready":
        fetched = fetch_model(row["repo"], row["revision"], paths=paths, engine=engine,
                              fetcher=PublicFetcher(paths, progress), progress=progress)
        _set_name(paths, name, fetched["manifest_digest"], expected=row["manifest_digest"])
    checked = inspect(name, profile, paths, {})
    if not checked["ready"]:
        raise LocalError("model-not-verified", "Installed assets failed verification", row["action"])
    return checked


def describe(row):
    model = row["name"]
    runtime = "ready" if row["runtime_digest"] else "install or repair"
    state = "ready" if row["ready"] else f"model {row['model_state']}, runtime {runtime}"
    alias = " (fast)" if model == FAST_MODEL else ""
    size = row["model_bytes"] / 1e9
    print(f"{model + alias:24} {size:.2f} GB  {state}")
    if row["model_state"] == "different":
        print(f"  {row['installed_revision'][:10]} -> {row['repo']} @ {row['revision'][:10]}")
    if row["action"]:
        print(f"  {row['action']}")


def manage(args, *, paths=None):
    listing = args.command == "local"
    name = None if listing else FAST_MODEL if args.name == "fast" else args.name
    progress = None if args.json or listing or args.dry_run else Progress(sys.stderr)
    try:
        paths = paths or LocalPaths()
        if name and args.profile not in profiles(RELEASES[name][0]):
            raise LocalError("invalid-profile", f"{name} requires CUDA", "depose model local --profile cpu")
        runtimes = {}
        rows = [inspect(key, args.profile, paths, runtimes) for key, (engine, *_) in RELEASES.items()
                if (name is None or key == name) and args.profile in profiles(engine)]
        if not listing and not args.dry_run:
            try:
                rows = [ensure(rows[0], paths, args.command == "update", progress)]
            except LocalError as exc:
                if rows[0]["action"] and exc.code in ("model-not-verified", "engine-not-installed"):
                    raise LocalError(exc.code, exc.detail, rows[0]["action"]) from exc
                raise
            finally:
                if progress:
                    progress.finish()
    except (LocalError, OSError, ValueError, TypeError, KeyError) as exc:
        problem = exc.as_dict() if isinstance(exc, LocalError) else {
            "code": "local-state", "detail": str(exc), "recovery": "Check local storage and model-names.json"}
        if args.json:
            print(json.dumps({"error": problem}))
        else:
            print(f"depose: {problem['detail']}\n  {problem['recovery']}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps({"profile": args.profile, "models": rows}))
    else:
        print(f"Local models for {args.profile.upper()} (sizes exclude the runtime)")
        for row in rows:
            describe(row)
        if args.profile == "cuda" and (listing or name == FAST_MODEL):
            print("Quick text: depose --setup fast FILE\nSaved runs: depose batch FILE ...")
    return 0
