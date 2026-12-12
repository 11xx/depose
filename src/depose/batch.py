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
from .domain import _invalid_constant, _json_value, _unique_object, json_bytes
from .inputs import MEDIA_EXTENSIONS
from .local.launch import WarmWorker
from .progress import Progress
from .request import RETENTION, add_flags, flag_values, flatten, refusal
from .result import Result

MAX_REQUEST_BYTES = 4 * 1024 * 1024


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
        if args.hold is not None:
            yield name
            continue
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


def _transcribe(configured, options, worker, progress=None):
    request = setups.resolve(setup="fast", settings=configured, call=options)
    if request["routing.also"] or request["readings"] or request["layers"]:
        raise refusal("layers", "Batch accepts one fast reading per input")
    if request["source.location"] == "-":
        raise refusal("source", "Batch standard input carries requests or paths, never audio")
    if hold := request["source.hold"]:
        from .everyday import transcripts_directory
        root = Path(hold[0]).expanduser().resolve()
        if request[RETENTION] == "evidence":
            destination = request["output.bundle_dir"] or request["output.dir"] or transcripts_directory()
            for path in (destination, request["state.jobs_dir"]):
                if path and Path(path).expanduser().resolve().is_relative_to(root):
                    raise refusal("output", "Keep batch evidence and job state outside the source archive")
    result = engine.result("run", engine.execute(request, worker=worker, progress=progress))
    if result.reused and result.status != "succeeded" and request["output.bundle_dir"] is None:
        request = request.with_values({"output.force": True})
        result = engine.result("run", engine.execute(request, worker=worker, progress=progress))
    return result


def _evidence(configured, document, worker):
    options = flatten(document, "batch request")
    if options.get(RETENTION, "evidence") != "evidence":
        raise refusal(RETENTION, "Streamed jobs require evidence retention")
    options[RETENTION] = "evidence"
    if not (options.get("source.location") or options.get("source.hold")):
        raise refusal("source", "Each request must name its own source")
    # A caller's job must never inherit a different source or another job's destination.
    for field in ("source.hold", "source.location", "source.info_json", "source.observations",
                  "source.observations_sha256", "output.bundle_dir", "output.operation_key"):
        options.setdefault(field, None)
    if options["source.hold"]:
        if options.get("custody.retain_source") or options.get("custody.hold_only"):
            raise refusal("custody", "Held batches cite their source and cannot redeposit it")
        options.update({"custody.retain_source": False, "custody.hold_only": False})
    return _transcribe(configured, options, worker)


def stream(configured, reader, writer):
    """Acknowledge one numbered input at a time, leaving job status in its own frame."""
    with closing(WarmWorker(None)) as worker:
        index = 0
        while line := reader.readline(MAX_REQUEST_BYTES + 1):
            index += 1
            try:
                frame = json.loads(line.decode("utf-8"), object_pairs_hook=_unique_object,
                                   parse_constant=_invalid_constant)
                _json_value(frame)
            except (ValueError, RecursionError):
                frame = None
            if (not line.endswith(b"\n") or len(line) > MAX_REQUEST_BYTES
                    or not isinstance(frame, dict) or frame.keys() != {"schema", "id", "request"}
                    or frame["schema"] != "depose-batch-request/1" or type(frame["id"]) is not int
                    or frame["id"] != index):
                print(f"depose: invalid batch frame {index}", file=sys.stderr)
                return 2
            result = respond("run", lambda: _evidence(configured, frame["request"], worker))
            writer.write(json_bytes({"schema": "depose-batch-result/1", "id": index,
                                     "exit_code": result.exit_code, "result": result.to_dict()}))
            writer.flush()
            if result.status == "cancelled":
                return result.exit_code
    return 0


def _run(args):
    configured = settings.read()
    if args.requests:
        if args.sources or args.hold is not None or args.files_from is not None or flag_values(args):
            raise refusal("arguments", "--requests accepts only per-item request fields on standard input")
        return stream(configured, sys.stdin.buffer, sys.stdout.buffer)
    archive = None
    if args.hold is not None:
        from .mediahold import read_archive
        root, archive = read_archive(args.hold)

    options = flag_values(args)
    options.setdefault(RETENTION, "evidence")
    options.update({"output.bundle_dir": None, "output.operation_key": None,
                    "source.info_json": None, "source.hold": None})
    if archive:
        options.update({"source.location": None, "custody.retain_source": False, "custody.hold_only": False})
    progress = None if args.json else Progress(sys.stderr)
    start = time.monotonic()
    count = failed = reused = 0
    seconds = 0
    private = tempfile.TemporaryDirectory(prefix="depose-batch-") if options[RETENTION] == "none" else nullcontext()
    with private as directory, closing(WarmWorker(None, cache_root=Path(directory) if directory else None)) as worker:
        for count, source in enumerate(_sources(args), 1):
            item = ({"source.hold": (str(root), source, archive["archive_id"])} if archive else
                    {"source.location": source})
            if progress:
                progress("batch", index=count, item=Path(source).name)
            try:
                result = respond("run", lambda: _transcribe(configured, {**options, **item}, worker, progress))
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
        raise refusal("source", "No subjects supplied" if archive else "No media files found")
    if not args.json:
        elapsed = time.monotonic() - start
        print(f"{count} files, {reused} reused, {failed} failed. "
              f"{seconds / 3600:.2f} audio hours processed in {elapsed:.1f}s.", file=sys.stderr)
    return int(bool(failed))


def main(argv):
    from .keys import adopt_environment
    adopt_environment()
    parser = Parser(prog="depose batch", description=(
        "Transcribe files, directory trees or MediaHold subjects offline with Parakeet v3. Run depose model install fast once. "
        "Evidence is saved per source by default. Repeat to reuse completed jobs and retry incomplete ones."))
    parser.add_argument("sources", nargs="*", metavar="PATH_OR_SUBJECT")
    parser.add_argument("--hold", metavar="ROOT", help="Resolve inputs as platform/kind/native_id in one MediaHold archive")
    parser.add_argument("--requests", action="store_true", help="Serve numbered fast evidence requests on stdin and stdout (JSON Lines)")
    parser.add_argument("--files-from", metavar="LIST", help="Read one path or held subject per line relative to the working directory, or - for stdin")
    parser.add_argument("--json", action="store_true", help="Stream one JSON object per input with its path and full result")
    add_flags(parser, only={RETENTION, "output.dir", "output.force", "state.jobs_dir", "hints.languages",
                             "hints.dictionary", "local.gpu_memory_margin_mb", "features.timestamps"})
    if not argv:
        parser.print_help()
        return 0
    result = respond("batch", lambda: _run(parser.parse_args(argv)))
    return emit(result, "--json" in argv) if isinstance(result, Result) else result
