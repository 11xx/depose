"""JSON command shell for durable provider operations."""
from __future__ import annotations

import argparse
import signal
import sys
from pathlib import Path

from .domain import ErrorCode, Problem, Processing, ProviderEnvelope, ProviderFailure, ResultKind, Status
from .provider import ProviderBounds, ProviderPolicy, ProviderQuery, job_status, provide, provider_list, enrich
from .settings import add_policy_arguments, effective_policy, feature_defaults, settings_path
from .cloud_retry import policy as retry_policy
from .cloud_turns import arguments as text_arguments, policy as text_policy
from .feature_requests import add_arguments as add_feature_arguments, arguments as feature_arguments
from .settings import retry_arguments, read_settings
from .region_policy import add_region_arguments, region_arguments, effective_region_policies
from .stage_tools import invalid
from .surface import ProvideRequest
from .catalog.presets import USE_CASE_CHOICES, canonical_use_case


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise invalid("arguments", message)


def exit_code(envelope):
    status = envelope.status or Status()
    if status.processing is Processing.CANCELLED:
        return 130
    if status.processing is Processing.UNAVAILABLE:
        return 4
    if status.result_kind is ResultKind.PARTIAL:
        return 3
    if any(p.code is ErrorCode.INVALID_REQUEST for p in envelope.problems):
        return 2
    if status.processing is Processing.FAILED or envelope.problems:
        return 1
    return 0


def _interrupt(signum, frame):
    raise KeyboardInterrupt


def warn_explicit_language_hints(request):
    from .catalog import presets
    from .surface import route_selector
    selectors = [(request.engine, request.model)] if request.engine else []
    selectors.extend(route_selector(spec)[:2] for spec in request.also)
    for engine, model in dict.fromkeys(selectors):
        candidate = presets.builtin_candidate(model)
        if (candidate and candidate.backend == engine and candidate.auto_requires_language_hint
                and not any(hint.strip() for hint in request.languages)):
            print(f"{engine}:{model}: language-hint-required: unhinted output may translate the speech", file=sys.stderr)


def main(argv):
    from . import keys
    keys.adopt_environment()
    parser = Parser(prog="ai-transcribe")
    commands = parser.add_subparsers(dest="command", required=True)
    provider = commands.add_parser("provider")
    listing = provider.add_subparsers(dest="operation", required=True).add_parser("list")
    listing.add_argument("--json", action="store_true")
    listing.add_argument("--duration-seconds", type=float, default=0)
    add_policy_arguments(listing)
    listing.add_argument("--price-max-age-days", type=int, default=90)
    listing.add_argument("--offline", action="store_true")
    listing.add_argument("--limit", type=int, default=20)
    listing.add_argument("--cursor")
    jobs = commands.add_parser("jobs")
    job_commands = jobs.add_subparsers(dest="operation", required=True)
    status = job_commands.add_parser("status")
    status.add_argument("job")
    status.add_argument("--json", action="store_true")
    compaction = job_commands.add_parser("compact", help="Explicitly discard embedded cloud payload audio")
    compaction.add_argument("--store-dir", type=Path, help="Job-store directory; defaults to the configured state directory")
    compaction.add_argument("--vacuum", action="store_true", help="Return free database pages to the filesystem")
    compaction.add_argument("--json", action="store_true")
    execution = commands.add_parser("provide")
    execution.add_argument("source")
    execution.add_argument("--bundle-dir", required=True)
    execution.add_argument("--info-json")
    selection = execution.add_mutually_exclusive_group()
    selection.add_argument("--engine")
    selection.add_argument("--preset")
    execution.add_argument("--model")
    execution.add_argument("--profile", "--device", dest="profile", choices=("cpu", "cuda"))
    execution.add_argument("--compute-type", choices=("int8", "float16", "int8_float16", "bfloat16", "float32"))
    add_policy_arguments(execution)
    add_region_arguments(execution)
    execution.add_argument("--price-max-age-days", type=int, default=90)
    execution.add_argument("--offline", action="store_true")
    execution.add_argument("--backend", choices=("auto", "local", "openai", "openrouter"), default="auto")
    execution.add_argument("--also", action="append", default=[])
    execution.add_argument("--sort", choices=("preset", "speed"), default="preset")
    execution.add_argument("--for", dest="use_case", choices=USE_CASE_CHOICES, type=canonical_use_case,
                           help="Select the catalog model designated for the use case, as --model does")
    execution.add_argument("--timestamps", choices=("chunk", "segment", "word"), default="chunk")
    execution.add_argument("--language", action="append", default=[])
    execution.add_argument("--prompt")
    execution.add_argument("--keyword", action="append", default=[])
    execution.add_argument("--diarize", action="store_true", help="Require chunk-local speakers; alias for --speakers")
    add_feature_arguments(execution)
    execution.add_argument("--chunk-seconds", type=float, default=60)
    execution.add_argument("--keep-temp-media", action="store_true")
    execution.add_argument("--request-retention", choices=("digest", "full"), default="digest",
                           help="Retain cloud request digests and recipes, or full bodies including upload audio")
    from .custody import add_keep_arguments
    add_keep_arguments(execution)
    execution.add_argument("--cookies-from-browser")
    execution.add_argument("--operation-key")
    execution.add_argument("--json", action="store_true")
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
    correction.add_argument("--rules", type=Path, required=True, help="ai-transcribe-correction-rules/1 JSON document")
    correction.add_argument("--projection", help="Projection ID; defaults to the primary or latest contribution")
    correction.add_argument("--bundle-dir")
    correction.add_argument("--operation-key")
    correction.add_argument("--json", action="store_true")
    previous = signal.signal(signal.SIGTERM, _interrupt)
    try:
        args = parser.parse_args(argv)
        if args.command == "provider":
            result = provider_list(ProviderQuery(args.duration_seconds),
                ProviderPolicy(args.price_max_age_days, args.max_cost, args.offline, prefer=args.prefer,
                               fallback=args.fallback, gpu_memory_margin_mb=args.gpu_memory_margin_mb, **retry_arguments(args)),
                bounds=ProviderBounds(args.limit, args.cursor))
        elif args.command == "enrich":
            result = enrich(args.source, align=args.align, identify_language=args.identify_language,
                            language=args.language, route=args.route, profile=args.profile,
                            projection=args.projection, bundle_dir=args.bundle_dir, operation_key=args.operation_key, source_path=args.source_path)
        elif args.command == "correct":
            from .correct import correct
            result = correct(args.source, args.rules, projection=args.projection, bundle_dir=args.bundle_dir,
                             operation_key=args.operation_key)
        elif args.command == "jobs":
            if args.operation == "compact":
                from .jobs import JobStore
                with JobStore(args.store_dir, create=False) as store:
                    report = store.compact_payloads(vacuum=args.vacuum)
                result = ProviderEnvelope("jobs compact", status=Status(Processing.SUCCEEDED), data=report)
            else:
                result = job_status(args.job)
        else:
            request = ProvideRequest(args.source, args.bundle_dir, args.info_json, args.engine,
                args.model, args.preset, args.max_cost, args.price_max_age_days, args.offline,
                profile=args.profile, compute_type=args.compute_type, backend=args.backend,
                prefer=args.prefer, fallback=args.fallback, gpu_memory_margin_mb=args.gpu_memory_margin_mb,
                **retry_arguments(args), **text_arguments(args),
                also=tuple(args.also), sort=args.sort, use_case=args.use_case,
                timing="any" if args.timestamps == "chunk" else args.timestamps, languages=tuple(args.language),
                prompt=args.prompt, keywords=tuple(args.keyword), diarization=args.diarize, **feature_arguments(args),
                region_seconds=args.chunk_seconds, retain_pcm=args.keep_temp_media, retain_source=args.keep_source,
                request_retention=args.request_retention,
                keep_source_in_hold=args.keep_source_in_hold,
                cookies_from_browser=args.cookies_from_browser, **region_arguments(args))
            warn_explicit_language_hints(request)
            result = provide(request, operation_key=args.operation_key)
    except ProviderFailure as exc:
        result = ProviderEnvelope(argv[0], status=Status(Processing.FAILED), problems=(exc.problem,))
    except (ValueError, TypeError) as exc:
        result = ProviderEnvelope(argv[0], status=Status(Processing.FAILED),
            problems=(Problem.make(ErrorCode.INVALID_REQUEST, str(exc), arguments={"operation": argv[0]}),))
    except KeyboardInterrupt:
        result = ProviderEnvelope(argv[0], status=Status(Processing.CANCELLED))
    finally:
        signal.signal(signal.SIGTERM, previous)
    print(result.to_bytes().decode(), end="")
    return exit_code(result)


def settings_view(argv):
    parser = Parser(prog="ai-transcribe settings")
    parser.add_argument("--json", action="store_true")
    add_policy_arguments(parser)
    add_region_arguments(parser)
    try:
        args = parser.parse_args(argv)
        policy = effective_policy(prefer=args.prefer, fallback=args.fallback, max_cost_usd=args.max_cost,
                                  gpu_memory_margin_mb=args.gpu_memory_margin_mb)
        result = ProviderEnvelope("settings", status=Status(Processing.SUCCEEDED),
                                  data={"file": str(settings_path()), "policy": policy.evidence(),
                                        "custody": {"retain_source": False, **read_settings().get("custody", {})},
                                        "features": feature_defaults(),
                                        "regions": effective_region_policies(**region_arguments(args)),
                                        "cloud_text": text_policy(
                                            text_arguments(args).get("cloud_text")),
                                        "cloud_retry": retry_policy(
                                            retry_arguments(args).get("cloud_retry"))})
    except ProviderFailure as exc:
        result = ProviderEnvelope("settings", status=Status(Processing.FAILED), problems=(exc.problem,))
    except ValueError as exc:
        result = ProviderEnvelope("settings", status=Status(Processing.FAILED),
            problems=(Problem.make(ErrorCode.INVALID_REQUEST, str(exc), field="settings"),))
    print(result.to_bytes().decode(), end="")
    return exit_code(result)
