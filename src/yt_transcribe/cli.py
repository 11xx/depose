from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .auth import AuthError, resolve_api_key
from .media import MediaError, download_audio, fetch_metadata, make_chunks, output_directory
from .providers import ProviderResult, TranscriptionError, client_for_backend
from .render import TranscriptSegment, write_segments_jsonl, write_transcript, write_usage


DEFAULT_OPENAI_MODEL = "gpt-4o-mini-transcribe-2025-12-15"
DEFAULT_OPENAI_BEST_MODEL = "gpt-4o-transcribe"
DEFAULT_OPENAI_EXACT_MODEL = "whisper-1"
DEFAULT_OPENAI_DIARIZE_MODEL = "gpt-4o-transcribe-diarize"
DEFAULT_OPENROUTER_MODEL = "openai/gpt-4o-mini-transcribe"
DEFAULT_OPENROUTER_BEST_MODEL = "openai/gpt-4o-transcribe"
DEFAULT_CHUNK_SECONDS = 1200


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        return _run(args)
    except (AuthError, MediaError, TranscriptionError, OSError) as exc:
        print(f"yt-transcribe: error: {exc}", file=sys.stderr)
        return 1


def _run(args: argparse.Namespace) -> int:
    model = _select_model(args)
    response_kind = _response_kind(args)

    if args.check_auth:
        secret = resolve_api_key(args.backend, args.authinfo)
        print(f"{args.backend}: {secret.source}")
        return 0

    if not args.url:
        raise MediaError("URL is required unless --check-auth is used")

    yt_dlp_args = _yt_dlp_args(args)
    metadata = fetch_metadata(args.url, yt_dlp_args=yt_dlp_args)
    base_dir = args.output_dir.expanduser()
    output_dir = output_directory(base_dir, metadata)
    transcript_path = output_dir / "transcript.md"

    if transcript_path.exists() and not args.force:
        print(transcript_path)
        return 0

    secret = resolve_api_key(args.backend, args.authinfo)

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "meta.json").write_text(
        json.dumps(_metadata_snapshot(metadata), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    audio_path = download_audio(
        args.url,
        output_dir,
        force=args.force,
        yt_dlp_args=yt_dlp_args,
    )
    chunks = make_chunks(
        audio_path,
        output_dir / "chunks",
        chunk_seconds=args.chunk_seconds,
        force=args.force,
    )

    provider = client_for_backend(args.backend, secret.value)
    responses_dir = output_dir / "responses"
    responses_dir.mkdir(exist_ok=True)

    results: list[ProviderResult] = []
    for index, chunk in enumerate(chunks):
        response_path = responses_dir / f"chunk_{index:04d}.json"
        if response_path.exists() and not args.force:
            payload = json.loads(response_path.read_text(encoding="utf-8"))
            result = ProviderResult.from_json(payload["result"])
        else:
            print(f"Transcribing chunk {index + 1}/{len(chunks)}", file=sys.stderr)
            result = provider.transcribe(
                chunk,
                model=model,
                response_kind=response_kind,
                language=args.language,
                prompt=args.prompt,
            )
            response_path.write_text(
                json.dumps(
                    {
                        "backend": args.backend,
                        "model": model,
                        "chunk_index": index,
                        "chunk_file": str(chunk),
                        "result": result.to_json(),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
        results.append(result)

    segments = _final_segments(results, chunk_seconds=args.chunk_seconds, duration=metadata.get("duration"))
    write_segments_jsonl(output_dir, segments)
    write_usage(output_dir, args.backend, model, [result.usage for result in results])
    final_path = write_transcript(output_dir, metadata, args.backend, model, segments)
    print(final_path)
    return 0


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="yt-transcribe",
        description="Download YouTube audio and transcribe it through a cloud STT backend.",
    )
    parser.add_argument("url", nargs="?", help="YouTube or yt-dlp-compatible URL")
    parser.add_argument(
        "--backend",
        choices=("openai", "openrouter"),
        default="openai",
        help="Speech-to-text provider backend",
    )
    parser.add_argument("--model", help="Provider model id")
    parser.add_argument(
        "--quality",
        choices=("fast", "best"),
        default="fast",
        help="Model preset used when --model is omitted",
    )
    parser.add_argument(
        "--timestamps",
        choices=("chunk", "exact"),
        default="chunk",
        help="Use chunk-level timestamps or provider segment timestamps when available",
    )
    parser.add_argument(
        "--diarize",
        action="store_true",
        help="Use OpenAI diarized transcription with speaker labels",
    )
    parser.add_argument("--language", help="ISO-639-1 language hint, such as en, pt, or ja")
    parser.add_argument("--prompt", help="Provider prompt/vocabulary hint")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("~/.local/share/yt-transcribe"),
        help="Base output directory",
    )
    parser.add_argument(
        "--authinfo",
        type=Path,
        help="Read this authinfo/netrc file instead of the default authinfo locations",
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
        "--check-auth",
        action="store_true",
        help="Print which credential source would be used and exit after metadata lookup",
    )
    return parser.parse_args(argv)


def _yt_dlp_args(args: argparse.Namespace) -> list[str]:
    if not args.cookies_from_browser:
        return []
    return ["--cookies-from-browser", args.cookies_from_browser]


def _select_model(args: argparse.Namespace) -> str:
    if args.model:
        return args.model
    if args.backend == "openrouter":
        if args.diarize or args.timestamps == "exact":
            raise TranscriptionError("OpenRouter backend does not support --diarize or --timestamps exact")
        return DEFAULT_OPENROUTER_BEST_MODEL if args.quality == "best" else DEFAULT_OPENROUTER_MODEL

    if args.diarize:
        return DEFAULT_OPENAI_DIARIZE_MODEL
    if args.timestamps == "exact":
        return DEFAULT_OPENAI_EXACT_MODEL
    return DEFAULT_OPENAI_BEST_MODEL if args.quality == "best" else DEFAULT_OPENAI_MODEL


def _response_kind(args: argparse.Namespace) -> str:
    if args.diarize:
        return "diarized"
    if args.timestamps == "exact":
        return "verbose"
    return "json"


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
    ]
    return {key: metadata[key] for key in keys if key in metadata}


def _final_segments(
    results: list[ProviderResult],
    chunk_seconds: int,
    duration: Any,
) -> list[TranscriptSegment]:
    final: list[TranscriptSegment] = []
    total_duration = _float_or_none(duration)

    for chunk_index, result in enumerate(results):
        chunk_start = float(chunk_index * chunk_seconds)
        if result.segments:
            for segment in result.segments:
                text = segment.text.strip()
                if not text:
                    continue
                start = chunk_start + (segment.start or 0)
                end = chunk_start + segment.end if segment.end is not None else None
                final.append(
                    TranscriptSegment(
                        start=start,
                        end=end,
                        text=text,
                        chunk_index=chunk_index,
                        speaker=segment.speaker,
                        source="provider",
                    )
                )
            continue

        text = result.text.strip()
        if not text:
            continue
        end = chunk_start + chunk_seconds
        if total_duration is not None:
            end = min(end, total_duration)
        final.append(
            TranscriptSegment(
                start=chunk_start,
                end=end,
                text=text,
                chunk_index=chunk_index,
                source="chunk",
            )
        )

    return final


def _float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
