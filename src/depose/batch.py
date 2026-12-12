"""Run an offline file queue through the normal per-source evidence pipeline."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from contextlib import closing, nullcontext
from pathlib import Path

from . import engine, settings, setups
from .commands import Parser, emit, respond
from .inputs import MEDIA_EXTENSIONS
from .local.launch import WarmWorker
from .progress import Progress
from .request import RETENTION, add_flags, flag_values, refusal
from .result import Result


def _paths(args):
    yield from args.sources
    if args.files_from:
        with (nullcontext(sys.stdin) if args.files_from == "-" else
              Path(args.files_from).expanduser().open(encoding="utf-8")) as stream:
            for line in stream:
                if path := line.rstrip("\r\n"):
                    yield path


def _sources(args):
    def failed(exc):
        raise exc

    for name in _paths(args):
        if name == "-":
            raise refusal("source", "Pass files or directories. Use --files-from - for a list on stdin.")
        path = Path(name).expanduser()
        if path.is_dir():
            for root, dirs, files in os.walk(path, onerror=failed):
                dirs.sort()
                for item in sorted(files):
                    if Path(item).suffix.lower() in MEDIA_EXTENSIONS:
                        yield str(Path(root) / item)
        else:
            yield name


def _report(index, source, result, as_json):
    if as_json:
        print(json.dumps({"index": index, "source": source, "result": result.to_dict()},
                         ensure_ascii=False, allow_nan=False), flush=True)
        return
    state = "reused" if result.reused and result.status == "succeeded" else result.status
    location = result.export_path or (result.bundle.path if result.bundle else None)
    suffix = f" -> {location}" if location else ""
    print(f"[{index}] {state}  {source}{suffix}", file=sys.stderr, flush=True)
    for problem in result.problems:
        print(f"  {problem.message}", file=sys.stderr)
    if not result.bundle and result.text:
        print(result.text, flush=True)


def _run(args):
    configured = settings.read()
    options = flag_values(args)
    options.setdefault(RETENTION, "evidence")
    options.update({"output.bundle_dir": None, "output.operation_key": None,
                    "source.info_json": None, "source.hold": None})
    progress = None if args.json else Progress(sys.stderr)
    start = time.monotonic()
    count = failed = reused = 0
    seconds = 0
    private = tempfile.TemporaryDirectory(prefix="depose-batch-") if options[RETENTION] == "none" else nullcontext()
    with private as directory, closing(WarmWorker(None, cache_root=Path(directory) if directory else None)) as worker:
        for count, source in enumerate(_sources(args), 1):
            def transcribe():
                request = setups.resolve(setup="fast", settings=configured, call={**options, "source.location": source})
                if request["routing.also"] or request["readings"] or request["layers"]:
                    raise refusal("layers", "Batch accepts one fast reading per file")
                result = engine.result("run", engine.execute(request, worker=worker, progress=progress))
                if result.reused and result.status in ("partial", "failed", "unavailable", "cancelled", "refused"):
                    request = request.with_values({"output.force": True})
                    result = engine.result("run", engine.execute(request, worker=worker, progress=progress))
                return result

            if progress:
                progress("batch", index=count, item=Path(source).name)
            try:
                result = respond("run", transcribe)
            finally:
                if progress:
                    progress.finish()
            _report(count, source, result, args.json)
            if result.status == "cancelled":
                return result.exit_code
            if result.exit_code:
                failed += 1
                if any(p.code.value in ("engine-not-installed", "model-not-verified", "local-resources-unavailable",
                                        "route-exhausted", "language-required")
                       for p in result.problems):
                    break
            elif result.reused:
                reused += 1
            else:
                seconds += result.duration_seconds or 0
    if not count:
        raise refusal("source", "No media files found")
    if not args.json:
        elapsed = time.monotonic() - start
        print(f"{count} files, {reused} reused, {failed} failed. "
              f"{seconds / 3600:.2f} audio hours processed in {elapsed:.1f}s.", file=sys.stderr)
    return int(bool(failed))


def main(argv):
    from .keys import adopt_environment
    adopt_environment()
    parser = Parser(prog="depose batch", description=(
        "Transcribe local files or directory trees offline with Parakeet v3. Run depose model install fast once. "
        "Evidence is saved per source by default. Repeat to reuse completed jobs and retry incomplete ones."))
    parser.add_argument("sources", nargs="*", metavar="PATH")
    parser.add_argument("--files-from", metavar="LIST", help="Read one path per line relative to the working directory, or - for stdin")
    parser.add_argument("--json", action="store_true", help="Stream one JSON object per input with its path and full result")
    add_flags(parser, only={RETENTION, "output.dir", "output.force", "state.jobs_dir", "hints.languages",
                             "hints.dictionary", "local.gpu_memory_margin_mb", "features.timestamps"})
    if not argv:
        parser.print_help()
        return 0
    result = respond("batch", lambda: _run(parser.parse_args(argv)))
    return emit(result, "--json" in argv) if isinstance(result, Result) else result
