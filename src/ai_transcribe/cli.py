"""Command shells over provider jobs, owned assets and recorded conversions."""
from __future__ import annotations

import os
import signal
import sys
from pathlib import Path

from .auth import AuthError, try_resolve_api_key
from .catalog.presets import USE_CASE_CHOICES, canonical_use_case, format_presets, preset_names
from .domain import ErrorCode, ProviderFailure
from .everyday import run as run_everyday
from .feature_requests import add_arguments as add_feature_arguments
from .settings import add_policy_arguments
from .region_policy import add_region_arguments
from .provider_cli import Parser, _interrupt


def _parse_args(argv):
    parser = Parser(prog="ai-transcribe", description="Transcribe a URL or local media into retained evidence and readable exports.",
        epilog="Commands: provide, enrich, correct, reconcile, evidence cat, evidence verify, jobs status, provider list, convert, local, models.")
    parser.add_argument("source", nargs="?", help="yt-dlp URL, local media, or local .info.json")
    parser.add_argument("--backend", choices=("auto", "local", "openai", "openrouter"), default="auto",
                        help="auto follows routing settings; an explicit backend restricts selection")
    parser.add_argument("--model", help="Catalog model or [backend:]model; local:faster-whisper:PROFILE:MODEL is accepted")
    parser.add_argument("--also", action="append", default=[], help="Additional explicit route over the same map and base plan")
    parser.add_argument("--preset", choices=preset_names(), default="balanced")
    parser.add_argument("--sort", choices=("preset", "speed"), default=os.environ.get("AI_TRANSCRIBE_SORT") or "preset")
    parser.add_argument("--for", dest="for_use_case", choices=USE_CASE_CHOICES, type=canonical_use_case,
                        help="Select the catalog model designated for the use case, as --model does; "
                             "--list-presets names each one")
    parser.add_argument("--timestamps", choices=("chunk", "segment", "word"), default="chunk",
                        help="Request timing evidence; word timing can use an explicit align pass")
    parser.add_argument("--diarize", action="store_true",
                        help="Require verified speaker diarization and verifiable price; alias for --speakers")
    parser.add_argument("--language", action="append", default=[])
    parser.add_argument("--keyword", action="append", default=[])
    parser.add_argument("--prompt")
    parser.add_argument("--output-dir", type=Path,
                        default=Path(os.environ.get("XDG_DATA_HOME", "~/.local/share")) / "ai-transcribe" / "transcripts")
    parser.add_argument("--authinfo", type=Path)
    parser.add_argument("--info-json", type=Path)
    parser.add_argument("--chunk-seconds", type=float, default=60, help="Fixed segmentation region width, at least 2 seconds")
    parser.add_argument("--cookies-from-browser")
    add_feature_arguments(parser)
    add_policy_arguments(parser)
    add_region_arguments(parser)
    parser.add_argument("--price-max-age-days", type=int, default=90)
    parser.add_argument("--offline", action="store_true", help="Local source and engines only; no model downloads")
    parser.add_argument("--profile", "--device", dest="profile", choices=("cpu", "cuda"))
    parser.add_argument("--compute-type", choices=("float16", "int8_float16", "int8", "bfloat16", "float32"))
    parser.add_argument("--force", action="store_true", help="Start a separate job and retain prior evidence and exports")
    from .custody import add_keep_arguments
    add_keep_arguments(parser)
    parser.add_argument("--keep-temp-media", action="store_true", help="Retain reference PCM alongside the evidence")
    parser.add_argument("--request-retention", choices=("digest", "full"), default="digest",
                        help="Retain cloud request digests and recipes, or full bodies including upload audio")
    parser.add_argument("--primary", action="store_true",
                        help="Make this run's primary pass the directory's transcript.md, segments.jsonl and reports")
    parser.add_argument("--render-only", action="store_true", help="Export an existing source, directory or bundle without network or inference")
    parser.add_argument("--check-auth", action="store_true")
    parser.add_argument("--list-presets", action="store_true")
    args = parser.parse_args(argv)
    if args.sort not in ("preset", "speed"):
        parser.error("AI_TRANSCRIBE_SORT must be preset or speed")
    return args


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "features":
        from .features_cli import main as features_main
        return features_main(argv[1:])
    if argv and argv[0] == "custody":
        from .custody import main as custody_main
        return custody_main(argv[1:])
    if argv and argv[0] == "evidence":
        from .evidence_cli import main as evidence_main
        return evidence_main(argv[1:])
    if argv and argv[0] == "reconcile":
        from .generation_reconcile import main as reconcile_main
        return reconcile_main(argv[1:])
    if argv and argv[0] == "settings":
        from .provider_cli import settings_view
        return settings_view(argv[1:])
    if argv and argv[0] == "convert":
        from .convert_cli import main as convert_main
        return convert_main(argv[1:])
    if argv and argv[0] in ("local", "models"):
        from .local.cli import main as local_main
        return local_main(argv)
    if argv and argv[0] in ("provide", "provider", "jobs", "enrich", "correct"):
        from .provider_cli import main as provider_main
        return provider_main(argv)
    previous = signal.signal(signal.SIGTERM, _interrupt)
    try:
        args = _parse_args(argv)
        if args.list_presets:
            print(format_presets())
            return 0
        if args.check_auth:
            backends = ("openai", "openrouter") if args.backend == "auto" else (args.backend,)
            found = False
            for backend in backends:
                if backend == "local":
                    print("local: no credential required")
                    found = True
                    continue
                secret = try_resolve_api_key(backend, args.authinfo)
                print(f"{backend}: {secret.source if secret else 'missing'}")
                found |= secret is not None
            return 0 if found else 1
        return run_everyday(args)
    except ProviderFailure as exc:
        print(f"ai-transcribe: {exc.problem.code.value}: {exc.problem.message}", file=sys.stderr)
        return 2 if exc.problem.code is ErrorCode.INVALID_REQUEST else 1
    except (ValueError, TypeError) as exc:
        print(f"ai-transcribe: invalid-request: {exc}", file=sys.stderr)
        return 2
    except (AuthError, OSError) as exc:
        print(f"ai-transcribe: storage-failure: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    finally:
        signal.signal(signal.SIGTERM, previous)
