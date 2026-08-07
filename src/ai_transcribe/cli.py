from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .alignment import align_accuracy_to_timestamps
from .auth import AuthError, MissingCredentialError, Secret, resolve_api_key, try_resolve_api_key
from .bundle import (
    BUNDLE_FILENAME,
    accuracy_passes,
    build_bundle,
    build_transcription_pass,
    bundle_primary_usage,
    bundle_segments,
    find_pass,
    merge_passes,
    pass_chunk_seconds,
    pass_results,
    pass_segments,
    pass_spans,
    read_bundle,
    segments_from_results,
    write_bundle,
)
from .media import (
    MediaError,
    adapt_chunk_to_policy,
    download_audio,
    fetch_metadata,
    is_local_source,
    is_reencoded_chunk,
    make_chunks,
    media_cache_lock,
    output_directory,
    resolve_local_source,
    transcode_chunk_to_safe,
)
from .providers import (
    ModelUnavailableError,
    ProviderResult,
    TranscriptionError,
    UnsupportedMediaError,
    client_for_backend,
)
from .presets import (
    ModelCandidate,
    ModelCapabilities,
    OPENAI_MEDIA_POLICY,
    OPENROUTER_MEDIA_POLICY,
    SPECIAL_CANDIDATES,
    builtin_candidate,
    format_presets,
    get_preset,
    preset_names,
)
from .render import (
    TranscriptSegment,
    transcript_variant_names,
    write_segments_jsonl,
    write_transcript,
    write_usage,
)


DEFAULT_CHUNK_SECONDS = 1200
DEFAULT_PRESET = "balanced"
SORT_CHOICES = ("preset", "speed")
SORT_ENV_VAR = "AI_TRANSCRIBE_SORT"


@dataclass(frozen=True)
class SelectedRoute:
    backend: str
    model: str
    preset: str
    candidate: ModelCandidate
    secret: Secret
    reason: str


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        return _run(args)
    except (AuthError, MediaError, TranscriptionError, OSError) as exc:
        print(f"ai-transcribe: error: {exc}", file=sys.stderr)
        return 1


def _run(args: argparse.Namespace) -> int:
    if args.list_presets:
        print(format_presets())
        return 0

    if args.check_auth:
        return _check_auth(args)

    _validate_transcription_args(args)
    response_kind = _response_kind(args)

    if not args.source:
        raise MediaError("URL or local media path is required unless --check-auth or --list-presets is used")

    routes = _select_routes(args, response_kind)
    route = routes[0]
    _print_route(route)

    yt_dlp_args = _yt_dlp_args(args)
    local_media_path: Path | None = None
    if is_local_source(args.source):
        local_media_path, metadata = resolve_local_source(args.source, args.info_json)
    else:
        if args.info_json:
            raise MediaError("--info-json can only be used with local media inputs")
        metadata = fetch_metadata(args.source, yt_dlp_args=yt_dlp_args)

    base_dir = args.output_dir.expanduser()
    output_dir = output_directory(base_dir, metadata)
    retry_media_dir = output_dir / ".retry-media"
    with media_cache_lock(retry_media_dir, purpose="run"):
        return _run_for_output(
            args=args,
            routes=routes,
            response_kind=response_kind,
            yt_dlp_args=yt_dlp_args,
            local_media_path=local_media_path,
            metadata=metadata,
            output_dir=output_dir,
        )


def _run_for_output(
    *,
    args: argparse.Namespace,
    routes: tuple[SelectedRoute, ...],
    response_kind: str,
    yt_dlp_args: list[str],
    local_media_path: Path | None,
    metadata: dict[str, Any],
    output_dir: Path,
) -> int:
    bundle_path = output_dir / BUNDLE_FILENAME
    retry_media_dir = output_dir / ".retry-media"
    existing_bundle: dict[str, Any] = {}
    if bundle_path.exists() and not args.force:
        try:
            existing_bundle = read_bundle(bundle_path)
        except json.JSONDecodeError:
            print(
                f"Ignoring incomplete bundle and resuming cached media: {bundle_path}",
                file=sys.stderr,
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_snapshot = _metadata_snapshot(metadata) or existing_bundle.get("source", {}).get("metadata", {})
    timestamp_route: SelectedRoute | None = None
    if args.timestamps != "chunk":
        timestamp_route = _select_timestamp_route(args)
        print(
            f"Using {timestamp_route.backend}:{timestamp_route.model} for {args.timestamps} timestamps "
            f"(credential={timestamp_route.secret.source}; {timestamp_route.reason})",
            file=sys.stderr,
        )

    reused_route, reused_accuracy = _reusable_accuracy_pass(existing_bundle, routes, response_kind)
    timestamp_pass: dict[str, Any] | None = None
    if timestamp_route:
        timestamp_pass = find_pass(
            existing_bundle,
            kind="timestamps",
            backend=timestamp_route.backend,
            model=timestamp_route.model,
            response_kind=_timestamp_response_kind(args.timestamps),
        )

    media_policy = routes[0].candidate.media_policy
    if args.force:
        shutil.rmtree(retry_media_dir, ignore_errors=True)

    route = reused_route or routes[0]
    added_passes: list[dict[str, Any]] = []
    if reused_accuracy is not None and (timestamp_route is None or timestamp_pass is not None):
        _print_pass_reuse(reused_accuracy)
        # Every pass this run needs is already recorded, so no media is fetched
        # and no provider is called; the tracks below are recomputed locally.
        args.chunk_seconds = pass_chunk_seconds(reused_accuracy) or args.chunk_seconds
        accuracy_pass = reused_accuracy
        results = pass_results(reused_accuracy)
        accuracy_spans = pass_spans(reused_accuracy)
    else:
        with _media_work_dir(retry_media_dir) as media_work_dir:
            if local_media_path:
                audio_path = local_media_path
            else:
                audio_path = download_audio(
                    args.source,
                    media_work_dir,
                    yt_dlp_args=yt_dlp_args,
                )
            chunks, effective_chunk_seconds = make_chunks(
                audio_path,
                media_work_dir / "chunks",
                chunk_seconds=args.chunk_seconds,
                policy=media_policy,
            )
            if effective_chunk_seconds != args.chunk_seconds:
                print(
                    f"Using {effective_chunk_seconds}s chunks to keep stream-copied "
                    "uploads under the provider size budget",
                    file=sys.stderr,
                )
                # All downstream timestamp math and the recorded run config read
                # args.chunk_seconds, so rebind it to the value actually used.
                args.chunk_seconds = effective_chunk_seconds

            if reused_accuracy is not None:
                _print_pass_reuse(reused_accuracy)
                accuracy_pass = reused_accuracy
                results = pass_results(reused_accuracy)
                accuracy_spans = pass_spans(reused_accuracy)
            else:
                route, accuracy_pass, results = _run_accuracy_pass_with_fallback(
                    routes,
                    response_kind=response_kind,
                    chunks=chunks,
                    args=args,
                    duration=metadata.get("duration"),
                )
                accuracy_spans = _chunk_spans(len(results), args.chunk_seconds, metadata.get("duration"))
                added_passes.append(accuracy_pass)

            if timestamp_route and timestamp_pass is None:
                timestamp_pass, _ = _run_provider_pass(
                    route=timestamp_route,
                    kind="timestamps",
                    response_kind=_timestamp_response_kind(args.timestamps),
                    chunks=chunks,
                    args=args,
                    duration=metadata.get("duration"),
                    use_context=False,
                )
                added_passes.append(timestamp_pass)

    extra_tracks: dict[str, dict[str, Any]] = {}
    segments = segments_from_results(results, accuracy_spans)
    if timestamp_pass is not None:
        timestamp_track = _timestamp_track(
            timestamp_pass["id"],
            args.timestamps,
            pass_results(timestamp_pass),
            pass_spans(timestamp_pass),
        )
        extra_tracks["timestamps"] = timestamp_track
        alignment = align_accuracy_to_timestamps(segments, timestamp_track)
        alignment_track = alignment.track(
            accuracy_pass_id=accuracy_pass["id"],
            timestamp_pass_id=timestamp_pass["id"],
            mode=args.timestamps,
        )
        extra_tracks["alignment"] = alignment_track
        segments = [
            TranscriptSegment(
                start=float(segment["start"]),
                end=_float_or_none(segment.get("end")),
                text=str(segment.get("text") or ""),
                chunk_index=int(segment.get("chunk_index") or 0),
                speaker=segment.get("speaker"),
                source=str(segment.get("source") or "aligned"),
            )
            for segment in alignment_track["segments"]
        ]
    bundle = build_bundle(
        source_input=args.source,
        metadata=metadata_snapshot,
        config=_run_config(args, route, response_kind),
        passes=merge_passes(existing_bundle.get("passes", []), added_passes),
        canonical_segments=segments,
        canonical_pass_id=accuracy_pass["id"],
        extra_tracks=extra_tracks,
        created_at=existing_bundle.get("created_at"),
    )
    write_bundle(output_dir, bundle)
    final_path = _write_derived_outputs(output_dir, bundle)
    if not args.keep_temp_media:
        shutil.rmtree(retry_media_dir, ignore_errors=True)
    print(final_path, flush=True)
    _print_task_cost(bundle, added_passes)
    return 0


def _print_task_cost(bundle: dict[str, Any], passes: list[dict[str, Any]]) -> None:
    if not passes:
        print("Task cost: $0 (every pass was already recorded; no provider calls)", file=sys.stderr)
        return
    duration = _float_or_none(
        (bundle.get("media") or {}).get("duration")
        or ((bundle.get("source") or {}).get("metadata") or {}).get("duration")
    )
    total = 0.0
    reported = 0
    estimated = 0
    for pass_data in passes:
        cost = ((pass_data.get("usage") or {}).get("total_cost"))
        if isinstance(cost, int | float) and not isinstance(cost, bool):
            total += float(cost)
            reported += 1
            continue
        candidate = builtin_candidate(str(pass_data.get("model") or ""))
        if duration is None or candidate is None or candidate.usd_per_1000min is None:
            print("Task cost: unavailable (provider did not report complete cost data)", file=sys.stderr)
            return
        total += candidate.usd_per_1000min * duration / 60_000
        estimated += 1

    if not reported and not estimated:
        print("Task cost: unavailable (no transcription passes found)", file=sys.stderr)
        return
    amount = f"${total:.6f}" if total < 0.01 else f"${total:.4f}"
    if estimated and reported:
        detail = "provider usage plus listed model-rate estimate"
    elif estimated:
        detail = "estimated from listed model rate"
    else:
        detail = "provider reported"
    print(f"Task cost: {amount} ({detail})", file=sys.stderr)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="ai-transcribe",
        description="Transcribe a URL or local media file through a cloud STT backend.",
    )
    parser.add_argument("source", nargs="?", help="YouTube/yt-dlp URL or local media file")
    parser.add_argument(
        "--backend",
        choices=("auto", "openai", "openrouter"),
        default="auto",
        help=(
            "Speech-to-text backend. auto chooses the best configured provider for the preset. "
            "Combine with --preset to force a provider at a quality tier, e.g. "
            "--backend openai --preset best. See --list-presets."
        ),
    )
    parser.add_argument("--model", help="Provider model id")
    parser.add_argument(
        "--preset",
        choices=preset_names(),
        default=DEFAULT_PRESET,
        help="Model-selection preset used when --model is omitted",
    )
    parser.add_argument(
        "--sort",
        choices=SORT_CHOICES,
        help=(
            "Candidate ordering within the preset: preset=curated order, "
            f"speed=fastest benchmark speed first. Defaults to ${SORT_ENV_VAR} or preset."
        ),
    )
    parser.add_argument(
        "--timestamps",
        choices=("chunk", "segment", "word"),
        default="chunk",
        help="chunk=single STT pass; segment/word=add OpenAI Whisper timestamp pass",
    )
    parser.add_argument(
        "--diarize",
        action="store_true",
        help="Use OpenAI diarized transcription with speaker labels",
    )
    parser.add_argument(
        "--language",
        action="append",
        help="Expected input language; repeat for multilingual GPT Transcribe audio",
    )
    parser.add_argument("--keyword", action="append", help="Expected literal term; repeat as needed (GPT Transcribe only)")
    parser.add_argument("--prompt", help="Recording context or transcription-formatting guidance")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("~/.local/share/ai-transcribe"),
        help="Base output directory",
    )
    parser.add_argument(
        "--authinfo",
        type=Path,
        help="Read this authinfo/netrc file instead of the default authinfo locations",
    )
    parser.add_argument(
        "--info-json",
        type=Path,
        help="yt-dlp .info.json sidecar to use with a local media input",
    )
    parser.add_argument(
        "--chunk-seconds",
        type=int,
        default=DEFAULT_CHUNK_SECONDS,
        help="ffmpeg segment length before upload",
    )
    parser.add_argument(
        "--cookies-from-browser",
        help="Pass through to yt-dlp, for example: firefox, chrome, chromium",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Redownload, rechunk, retranscribe, and overwrite cached outputs",
    )
    parser.add_argument(
        "--keep-temp-media",
        action="store_true",
        help="Keep downloaded audio and generated chunks after a successful run",
    )
    parser.add_argument(
        "--check-auth",
        action="store_true",
        help="Print which credential source would be used without contacting media providers",
    )
    parser.add_argument(
        "--list-presets",
        action="store_true",
        help="Print model preset ordering, prices, and benchmark notes",
    )
    args = parser.parse_args(argv)
    if args.sort is None:
        env_sort = os.environ.get(SORT_ENV_VAR)
        if env_sort and env_sort not in SORT_CHOICES:
            parser.error(f"{SORT_ENV_VAR} must be one of: {', '.join(SORT_CHOICES)} (got {env_sort!r})")
        args.sort = env_sort or "preset"
    return args


@contextmanager
def _media_work_dir(retry_media_dir: Path):
    reused = retry_media_dir.exists() and any(retry_media_dir.iterdir())
    retry_media_dir.mkdir(parents=True, exist_ok=True)
    if reused:
        print(f"Reusing media from the previous run: {retry_media_dir}", file=sys.stderr)
    try:
        yield retry_media_dir
    except BaseException:
        if any(retry_media_dir.iterdir()):
            print(
                f"Keeping media for retry: {retry_media_dir} "
                "(rerun the same command to reuse, --force to discard)",
                file=sys.stderr,
            )
        else:
            retry_media_dir.rmdir()
        raise


def _yt_dlp_args(args: argparse.Namespace) -> list[str]:
    if not args.cookies_from_browser:
        return []
    return ["--cookies-from-browser", args.cookies_from_browser]


def _run_config(args: argparse.Namespace, route: SelectedRoute, response_kind: str) -> dict[str, Any]:
    return {
        "backend": route.backend,
        "model": route.model,
        "preset": route.preset,
        "sort": getattr(args, "sort", "preset"),
        "timestamps": args.timestamps,
        "diarize": args.diarize,
        "response_kind": response_kind,
        "language": _language_hints(args)[0] if _language_hints(args) else None,
        "languages": list(_language_hints(args)),
        "keywords": list(getattr(args, "keyword", ()) or ()),
        "prompt": args.prompt,
        "chunk_seconds": args.chunk_seconds,
    }


def _reusable_accuracy_pass(
    bundle: dict[str, Any],
    routes: tuple[SelectedRoute, ...],
    response_kind: str,
) -> tuple[SelectedRoute | None, dict[str, Any] | None]:
    """Find the first candidate route this bundle already has an accuracy pass for.

    Routes are checked in preference order, so a rerun lands on the same model
    the preset would have chosen rather than on whichever pass happens to be
    newest.
    """
    for route in routes:
        recorded = find_pass(
            bundle,
            kind="accuracy",
            backend=route.backend,
            model=route.model,
            response_kind=response_kind,
        )
        if recorded is not None:
            return route, recorded
    return None, None


def _print_pass_reuse(pass_data: dict[str, Any]) -> None:
    print(
        f"Reusing recorded {pass_data.get('backend')}:{pass_data.get('model')} pass "
        f"{pass_data.get('id')} from {pass_data.get('created_at')} (--force to retranscribe)",
        file=sys.stderr,
    )


def _print_route(route: SelectedRoute) -> None:
    print(
        f"Using {route.backend}:{route.model} "
        f"(preset={route.preset}, credential={route.secret.source}; {route.reason})",
        file=sys.stderr,
    )


def _run_accuracy_pass_with_fallback(
    routes: tuple[SelectedRoute, ...],
    *,
    response_kind: str,
    chunks: list[Path],
    args: argparse.Namespace,
    duration: Any,
) -> tuple[SelectedRoute, dict[str, Any], list[ProviderResult]]:
    for index, route in enumerate(routes):
        if index:
            _print_route(route)
        try:
            pass_data, results = _run_provider_pass(
                route=route,
                kind="accuracy",
                response_kind=response_kind,
                chunks=chunks,
                args=args,
                duration=duration,
            )
        except ModelUnavailableError as exc:
            if index + 1 == len(routes):
                raise
            print(f"ai-transcribe: {route.backend}:{route.model} unavailable: {exc}", file=sys.stderr)
            print("Falling back to the next preset candidate", file=sys.stderr)
            continue
        return route, pass_data, results
    raise TranscriptionError("No preset candidate produced a transcription route")


def _run_provider_pass(
    *,
    route: SelectedRoute,
    kind: str,
    response_kind: str,
    chunks: list[Path],
    args: argparse.Namespace,
    duration: Any,
    use_context: bool = True,
) -> tuple[dict[str, Any], list[ProviderResult]]:
    provider = client_for_backend(route.backend, route.secret.value)
    results: list[ProviderResult] = []
    for index, chunk in enumerate(chunks):
        print(f"Transcribing {kind} chunk {index + 1}/{len(chunks)}", file=sys.stderr)
        route_chunk = adapt_chunk_to_policy(chunk, route.candidate.media_policy)
        result = _transcribe_chunk(
            provider,
            route_chunk,
            route=route,
            response_kind=response_kind,
            language=_language_hints(args) if use_context else (),
            prompt=args.prompt if use_context else None,
            keywords=tuple(getattr(args, "keyword", ()) or ()) if use_context else (),
        )
        results.append(result)
    pass_data = build_transcription_pass(
        kind=kind,
        backend=route.backend,
        model=route.model,
        preset=route.preset,
        selection_reason=route.reason,
        credential_source=route.secret.source,
        response_kind=response_kind,
        chunks=chunks,
        results=results,
        chunk_seconds=args.chunk_seconds,
        duration=duration,
    )
    return pass_data, results


def _transcribe_chunk(
    provider: Any,
    chunk: Path,
    *,
    route: SelectedRoute,
    response_kind: str,
    language: tuple[str, ...],
    prompt: str | None,
    keywords: tuple[str, ...],
) -> ProviderResult:
    try:
        return provider.transcribe(
            chunk,
            model=route.model,
            response_kind=response_kind,
            language=language,
            prompt=prompt,
            keywords=keywords,
        )
    except UnsupportedMediaError as exc:
        # A route can reject a router-accepted container or input size. Re-encode
        # this chunk to that model's recovery format and retry exactly once. MAI
        # reports this as either generic 400 or 422; other routes opt in only to
        # the standard 422 media-rejection status.
        if is_reencoded_chunk(chunk):
            raise
        print(
            f"ai-transcribe: {route.backend}:{route.model} rejected {chunk.suffix} chunk "
            f"({exc}); re-encoding to {route.candidate.media_policy.safe_extension} and retrying",
            file=sys.stderr,
        )
        safe_chunk = transcode_chunk_to_safe(chunk, route.candidate.media_policy)
        return provider.transcribe(
            safe_chunk,
            model=route.model,
            response_kind=response_kind,
            language=language,
            prompt=prompt,
            keywords=keywords,
        )


def _write_derived_outputs(output_dir: Path, bundle: dict[str, Any]) -> Path:
    metadata = bundle["source"]["metadata"]
    segments = bundle_segments(bundle)
    usage = bundle_primary_usage(bundle)
    write_segments_jsonl(output_dir, segments)
    write_usage(
        output_dir,
        str(usage["backend"] or ""),
        str(usage["model"] or ""),
        usage["chunks"],
        preset=usage["preset"],
        selection_reason=usage["selection_reason"],
    )
    (output_dir / "meta.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    # One transcript per recorded model, so repeated runs accumulate comparable
    # renders instead of overwriting each other. transcript.md is a byte copy of
    # the canonical model's file rather than a separate render, so the two never
    # disagree.
    canonical_id = bundle["tracks"]["canonical"]["source_pass_id"]
    recorded = accuracy_passes(bundle)
    names = transcript_variant_names(
        [(str(entry["id"]), str(entry.get("backend") or ""), str(entry.get("model") or "")) for entry in recorded]
    )
    canonical_path: Path | None = None
    for entry in recorded:
        is_canonical = entry["id"] == canonical_id
        path = write_transcript(
            output_dir,
            metadata,
            str(entry.get("backend") or ""),
            str(entry.get("model") or ""),
            segments if is_canonical else pass_segments(entry),
            file_name=names[str(entry["id"])],
        )
        if is_canonical:
            canonical_path = path

    final_path = output_dir / "transcript.md"
    if canonical_path is None:
        return write_transcript(
            output_dir,
            metadata,
            str(usage["backend"] or ""),
            str(usage["model"] or ""),
            segments,
        )
    shutil.copyfile(canonical_path, final_path)
    return final_path


def _select_route(args: argparse.Namespace, response_kind: str) -> SelectedRoute:
    return _select_routes(args, response_kind)[0]


def _select_routes(args: argparse.Namespace, response_kind: str) -> tuple[SelectedRoute, ...]:
    preset_name = _preset_name(args)
    if args.model:
        candidate = _candidate_for_explicit_model(args)
        _validate_candidate_requests(candidate, args)
        return (_route_for_candidate(args, candidate, preset_name, "explicit --model"),)

    if response_kind in SPECIAL_CANDIDATES_FOR_RESPONSE:
        candidate = SPECIAL_CANDIDATES_FOR_RESPONSE[response_kind]
        _validate_candidate_requests(candidate, args)
        return (_route_for_candidate(args, candidate, preset_name, f"--{_special_flag(response_kind)} requires this model"),)

    candidates = get_preset(preset_name).candidates
    if args.backend != "auto":
        candidates = tuple(candidate for candidate in candidates if candidate.backend == args.backend)
        if not candidates:
            raise TranscriptionError(f"Preset {preset_name!r} has no candidates for backend {args.backend!r}")
    candidates = _filter_candidates_for_requests(candidates, args, preset_name)
    reason_prefix = ""
    if getattr(args, "sort", "preset") == "speed":
        candidates = tuple(sorted(candidates, key=lambda c: c.speed_factor or 0.0, reverse=True))
        reason_prefix = "sort=speed; "

    routes: list[SelectedRoute] = []
    missing: list[str] = []
    for candidate in candidates:
        secret = try_resolve_api_key(candidate.backend, args.authinfo)
        if secret is None:
            missing.append(candidate.backend)
            continue
        routes.append(
            SelectedRoute(
                backend=candidate.backend,
                model=candidate.model,
                preset=preset_name,
                candidate=candidate,
                secret=secret,
                reason=f"{reason_prefix}{candidate.label}; {candidate.note}",
            )
        )
    if routes:
        return tuple(routes)

    wanted = ", ".join(dict.fromkeys(candidate.backend for candidate in candidates))
    missing_detail = ", ".join(dict.fromkeys(missing)) or wanted
    raise MissingCredentialError(
        f"No API key found for preset {preset_name!r}. Tried provider(s): {missing_detail}."
    )


SPECIAL_CANDIDATES_FOR_RESPONSE = {
    "diarized": SPECIAL_CANDIDATES["diarized"],
}


def _select_timestamp_route(args: argparse.Namespace) -> SelectedRoute:
    candidate = SPECIAL_CANDIDATES["timestamps"]
    secret = resolve_api_key(candidate.backend, args.authinfo)
    return SelectedRoute(
        backend=candidate.backend,
        model=candidate.model,
        preset=args.preset,
        candidate=candidate,
        secret=secret,
        reason=f"{args.timestamps} timestamp pass; {candidate.label}; {candidate.note}",
    )


def _route_for_candidate(args: argparse.Namespace, candidate: ModelCandidate, preset_name: str, reason: str) -> SelectedRoute:
    if args.backend != "auto" and args.backend != candidate.backend:
        raise TranscriptionError(
            f"{reason} uses backend {candidate.backend!r}, but --backend {args.backend!r} was requested"
        )
    secret = resolve_api_key(candidate.backend, args.authinfo)
    return SelectedRoute(
        backend=candidate.backend,
        model=candidate.model,
        preset=preset_name,
        candidate=candidate,
        secret=secret,
        reason=f"{reason}; {candidate.label}; {candidate.note}",
    )


def _candidate_for_explicit_model(args: argparse.Namespace) -> ModelCandidate:
    known = builtin_candidate(args.model)
    if known:
        return known
    backend = args.backend
    if backend == "auto":
        backend = "openrouter" if "/" in args.model else "openai"
    return ModelCandidate(
        backend=backend,
        model=args.model,
        label=f"Explicit model {args.model}",
        price="user-selected",
        aa_wer="user-selected",
        speed="user-selected",
        speed_factor=None,
        note="No preset capability assumption applies.",
        capabilities=ModelCapabilities(language_hints=1),
        media_policy=OPENROUTER_MEDIA_POLICY if backend == "openrouter" else OPENAI_MEDIA_POLICY,
    )


def _language_hints(args: argparse.Namespace) -> tuple[str, ...]:
    raw = getattr(args, "language", None)
    if raw is None:
        return ()
    if isinstance(raw, str):
        return (raw,)
    return tuple(raw)


def _candidate_request_error(candidate: ModelCandidate, args: argparse.Namespace) -> str | None:
    capabilities = candidate.capabilities
    if args.prompt and not capabilities.prompt:
        return "--prompt"
    if getattr(args, "keyword", None) and not capabilities.keywords:
        return "--keyword"
    language_count = len(_language_hints(args))
    if capabilities.language_hints is not None and language_count > capabilities.language_hints:
        return "--language"
    return None


def _validate_candidate_requests(candidate: ModelCandidate, args: argparse.Namespace) -> None:
    request = _candidate_request_error(candidate, args)
    if request:
        raise TranscriptionError(f"{candidate.model} does not support {request} in this CLI")


def _filter_candidates_for_requests(
    candidates: tuple[ModelCandidate, ...], args: argparse.Namespace, preset_name: str
) -> tuple[ModelCandidate, ...]:
    filtered = tuple(candidate for candidate in candidates if _candidate_request_error(candidate, args) is None)
    if filtered:
        return filtered
    requested = ", ".join(
        flag
        for flag, enabled in (
            ("--prompt", bool(args.prompt)),
            ("--keyword", bool(getattr(args, "keyword", None))),
            ("--language", bool(_language_hints(args))),
        )
        if enabled
    )
    raise TranscriptionError(f"Preset {preset_name!r} has no candidate that supports {requested}")


def _preset_name(args: argparse.Namespace) -> str:
    return args.preset


def _special_flag(response_kind: str) -> str:
    if response_kind == "diarized":
        return "diarize"
    return response_kind


def _check_auth(args: argparse.Namespace) -> int:
    providers = ("openai", "openrouter") if args.backend == "auto" else (args.backend,)
    found = False
    for provider in providers:
        secret = try_resolve_api_key(provider, args.authinfo)
        if secret:
            print(f"{provider}: {secret.source}")
            found = True
        else:
            print(f"{provider}: missing")
    return 0 if found else 1


def _response_kind(args: argparse.Namespace) -> str:
    if args.diarize:
        return "diarized"
    return "json"


def _timestamp_response_kind(timestamps: str) -> str:
    if timestamps == "segment":
        return "verbose_segment"
    if timestamps == "word":
        return "verbose_word"
    raise TranscriptionError(f"No timestamp pass response kind for {timestamps!r}")


def _validate_transcription_args(args: argparse.Namespace) -> None:
    if args.diarize and args.timestamps != "chunk":
        raise TranscriptionError("--diarize cannot be combined with --timestamps segment or --timestamps word yet")


def _metadata_snapshot(metadata: dict[str, Any]) -> dict[str, Any]:
    keys = [
        "id",
        "title",
        "fulltitle",
        "webpage_url",
        "original_url",
        "duration",
        "uploader",
        "channel",
        "upload_date",
        "extractor",
        "extractor_key",
        "webpage_url_domain",
        "source_type",
        "local_media_path",
        "info_json_path",
    ]
    return {key: metadata[key] for key in keys if key in metadata}


def _chunk_spans(count: int, chunk_seconds: int, duration: Any) -> list[tuple[float, float | None]]:
    total_duration = _float_or_none(duration)
    spans: list[tuple[float, float | None]] = []
    for index in range(count):
        start = float(index * chunk_seconds)
        end = start + chunk_seconds
        if total_duration is not None:
            end = min(end, total_duration)
        spans.append((start, end))
    return spans


def _timestamp_track(
    pass_id: str,
    mode: str,
    results: list[ProviderResult],
    spans: list[tuple[float, float | None]],
) -> dict[str, Any]:
    track: dict[str, Any] = {
        "source_pass_id": pass_id,
        "mode": mode,
        "segments": [asdict(segment) for segment in segments_from_results(results, spans)],
    }
    if mode == "word":
        track["words"] = _final_words(results, spans)
    return track


def _final_words(
    results: list[ProviderResult],
    spans: list[tuple[float, float | None]],
) -> list[dict[str, Any]]:
    words: list[dict[str, Any]] = []
    for chunk_index, result in enumerate(results):
        chunk_start = spans[chunk_index][0]
        for word in result.words:
            text = word.text.strip()
            if not text:
                continue
            start = chunk_start + (word.start or 0)
            end = chunk_start + word.end if word.end is not None else None
            words.append(
                {
                    "start": start,
                    "end": end,
                    "text": text,
                    "chunk_index": chunk_index,
                }
            )
    return words


def _float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
