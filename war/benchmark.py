#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import subprocess
import sys
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent


PROFILE_VARIANTS: dict[str, list[dict[str, Any]]] = {
    "balanced-best": [
        {"name": "balanced", "preset": "balanced", "timestamps": "chunk"},
        {"name": "best", "preset": "best", "timestamps": "chunk"},
    ],
    "preset-sweep": [
        {"name": "balanced", "preset": "balanced", "timestamps": "chunk"},
        {"name": "best", "preset": "best", "timestamps": "chunk"},
        {"name": "cheap", "preset": "cheap", "timestamps": "chunk"},
        {"name": "fast", "preset": "fast", "timestamps": "chunk"},
    ],
    "timestamp-sanity": [
        {"name": "balanced-chunk", "preset": "balanced", "timestamps": "chunk"},
        {"name": "balanced-segment", "preset": "balanced", "timestamps": "segment"},
    ],
}


@dataclass(frozen=True)
class PlanItem:
    video_id: str
    source: str
    variant_id: str
    variant: dict[str, Any]
    run_dir: Path
    output_dir: Path
    command: list[str]
    pass_count: int
    skip_reason: str | None


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config_path = args.config.resolve()
    config = load_config(config_path)
    plan = build_plan(config, args)

    print_plan(plan)
    pending = [item for item in plan if item.skip_reason is None]
    pending_passes = sum(item.pass_count for item in pending)

    max_new_passes = args.max_new_passes
    if max_new_passes is None:
        max_new_passes = int(config.get("settings", {}).get("max_new_passes", 4))

    if pending_passes > max_new_passes and not args.yes:
        print(
            f"\nRefusing to run {pending_passes} planned new paid passes "
            f"(limit: {max_new_passes}). Re-run with --max-new-passes or --yes.",
            file=sys.stderr,
        )
        return 2

    if not args.run:
        print("\nDry run only. Add --run to execute.")
        return 0

    results = []
    for item in pending:
        results.append(run_item(item, force=args.force_transcribe))

    summary_path = write_summary(plan)
    print(f"\nSummary: {summary_path}")
    return 0 if all(result.get("returncode") == 0 for result in results) else 1


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run small ai-transcribe benchmark matrices.")
    parser.add_argument(
        "--config",
        type=Path,
        default=SCRIPT_DIR / "bench.toml",
        help="Benchmark TOML file",
    )
    parser.add_argument(
        "--profile",
        choices=tuple(PROFILE_VARIANTS),
        help="Override the profile for videos without explicit variants",
    )
    parser.add_argument("--run", action="store_true", help="Execute commands instead of printing them")
    parser.add_argument("--yes", action="store_true", help="Allow planned passes above the configured cap")
    parser.add_argument("--max-new-passes", type=int, help="Maximum planned new paid passes")
    parser.add_argument(
        "--force-transcribe",
        action="store_true",
        help="Pass --force to ai-transcribe and ignore existing success markers",
    )
    return parser.parse_args(argv)


def load_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise SystemExit(f"Config not found: {path}")
    return tomllib.loads(path.read_text(encoding="utf-8"))


def build_plan(config: dict[str, Any], args: argparse.Namespace) -> list[PlanItem]:
    settings = config.get("settings", {})
    command = shlex.split(str(settings.get("command") or "uv run ai-transcribe run"))
    output_root = resolve_path(settings.get("output_root") or "war/runs")
    default_profile = args.profile or str(settings.get("profile") or "balanced-best")
    default_timestamps = str(settings.get("default_timestamps") or "chunk")
    common_args = [str(value) for value in settings.get("common_args", [])]

    plan: list[PlanItem] = []
    for video in config.get("videos", []):
        if not video.get("enabled", True):
            continue
        video_id = safe_id(str(video["id"]))
        source = str(video["source"])
        variants = video.get("variants") or profile_variants(str(video.get("profile") or default_profile))
        seen_effective: set[str] = set()

        for variant in variants:
            normalized = normalize_variant(variant, default_timestamps=default_timestamps)
            effective_key = json.dumps(
                {
                    "source": source,
                    "preset": normalized.get("preset"),
                    "timestamps": normalized.get("timestamps"),
                    "backend": normalized.get("backend"),
                    "model": normalized.get("model"),
                    "language": normalized.get("language") or video.get("language"),
                    "prompt": normalized.get("prompt") or video.get("prompt"),
                    "chunk_seconds": normalized.get("chunk_seconds") or video.get("chunk_seconds"),
                    "extra_args": normalized.get("extra_args") or [],
                },
                sort_keys=True,
            )
            if effective_key in seen_effective:
                continue
            seen_effective.add(effective_key)

            variant_id = safe_id(str(normalized["name"]))
            run_dir = output_root / video_id / variant_id
            output_dir = run_dir / "output"
            cmd = build_command(
                command=command,
                common_args=common_args,
                source=source,
                video=video,
                variant=normalized,
                output_dir=output_dir,
                force=args.force_transcribe,
            )
            skip_reason = existing_skip_reason(run_dir, output_dir, force=args.force_transcribe)
            plan.append(
                PlanItem(
                    video_id=video_id,
                    source=source,
                    variant_id=variant_id,
                    variant=normalized,
                    run_dir=run_dir,
                    output_dir=output_dir,
                    command=cmd,
                    pass_count=pass_count(normalized),
                    skip_reason=skip_reason,
                )
            )
    return plan


def profile_variants(name: str) -> list[dict[str, Any]]:
    try:
        return [dict(variant) for variant in PROFILE_VARIANTS[name]]
    except KeyError as exc:
        raise SystemExit(f"Unknown profile {name!r}; choose one of {', '.join(PROFILE_VARIANTS)}") from exc


def normalize_variant(variant: dict[str, Any], default_timestamps: str) -> dict[str, Any]:
    normalized = dict(variant)
    preset = str(normalized.get("preset") or "balanced")
    if preset == "default":
        preset = "balanced"
    timestamps = str(normalized.get("timestamps") or default_timestamps)
    normalized["preset"] = preset
    normalized["timestamps"] = timestamps
    normalized["name"] = str(normalized.get("name") or f"{preset}-{timestamps}")
    return normalized


def build_command(
    *,
    command: list[str],
    common_args: list[str],
    source: str,
    video: dict[str, Any],
    variant: dict[str, Any],
    output_dir: Path,
    force: bool,
) -> list[str]:
    cmd = [*command, *common_args, "--output-dir", str(output_dir)]
    for key, flag in (
        ("backend", "--backend"),
        ("model", "--model"),
        ("preset", "--preset"),
        ("timestamps", "--timestamps"),
        ("language", "--language"),
        ("prompt", "--prompt"),
        ("chunk_seconds", "--chunk-seconds"),
    ):
        value = variant.get(key, video.get(key))
        if value is not None and value != "":
            cmd.extend([flag, str(value)])
    for value in variant.get("extra_args", video.get("extra_args", [])):
        cmd.append(str(value))
    if force:
        cmd.append("--force")
    cmd.append(source)
    return cmd


def existing_skip_reason(run_dir: Path, output_dir: Path, force: bool) -> str | None:
    if force:
        return None
    result_path = run_dir / "result.json"
    if result_path.exists():
        try:
            result = json.loads(result_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            result = {}
        if result.get("returncode") == 0:
            return "success marker exists"
    for current in output_dir.rglob("current.json"):
        entry = read_json_safely(current)
        relative = Path(entry.get("bundle", ""))
        if not relative.is_absolute() and ".." not in relative.parts and relative.parts[:1] == ("runs",):
            manifest = read_json_safely(current.parent / relative / "manifest.json")
            if manifest.get("status", {}).get("processing") == "succeeded":
                return "successful provider bundle exists"
    return None


def pass_count(variant: dict[str, Any]) -> int:
    return 1


def run_item(item: PlanItem, *, force: bool) -> dict[str, Any]:
    item.run_dir.mkdir(parents=True, exist_ok=True)
    (item.run_dir / "command.json").write_text(
        json.dumps(
            {
                "video_id": item.video_id,
                "variant_id": item.variant_id,
                "variant": item.variant,
                "pass_count": item.pass_count,
                "command": item.command,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"\n==> {item.video_id}/{item.variant_id}")
    print(shlex.join(item.command))
    started = time.monotonic()
    completed = subprocess.run(
        item.command,
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    elapsed = time.monotonic() - started
    (item.run_dir / "stdout.txt").write_text(completed.stdout, encoding="utf-8")
    (item.run_dir / "stderr.txt").write_text(completed.stderr, encoding="utf-8")

    transcript_path = transcript_from_stdout(completed.stdout)
    usage = read_json_safely(transcript_path.parent / "usage.json") if transcript_path else None
    bundle_path = None
    if transcript_path:
        entry = read_json_safely(transcript_path.parent / "current.json")
        relative = Path(entry.get("bundle", ""))
        if not relative.is_absolute() and ".." not in relative.parts and relative.parts[:1] == ("runs",):
            bundle_path = transcript_path.parent / relative / "manifest.json"
    result = {
        "video_id": item.video_id,
        "variant_id": item.variant_id,
        "returncode": completed.returncode,
        "elapsed_seconds": round(elapsed, 3),
        "pass_count": item.pass_count,
        "transcript_path": str(transcript_path) if transcript_path else None,
        "bundle_path": str(bundle_path) if bundle_path and bundle_path.exists() else None,
        "usage": usage,
    }
    (item.run_dir / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"returncode={completed.returncode} elapsed={elapsed:.1f}s")
    return result


def transcript_from_stdout(stdout: str) -> Path | None:
    for line in reversed([line.strip() for line in stdout.splitlines() if line.strip()]):
        path = Path(line).expanduser()
        if path.exists() and path.name == "transcript.md":
            return path
    return None


def write_summary(plan: list[PlanItem]) -> Path:
    rows = []
    for item in plan:
        result = read_json_safely(item.run_dir / "result.json")
        usage = result.get("usage") if result else None
        rows.append(
            {
                "video": item.video_id,
                "variant": item.variant_id,
                "preset": item.variant.get("preset"),
                "timestamps": item.variant.get("timestamps"),
                "status": item.skip_reason or result.get("returncode", "not-run") if result else item.skip_reason or "not-run",
                "elapsed": result.get("elapsed_seconds") if result else None,
                "cost": usage.get("total_cost") if isinstance(usage, dict) else None,
                "transcript": result.get("transcript_path") if result else None,
            }
        )

    path = resolve_path("war/runs/benchmark-summary.md")
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Benchmark Summary",
        "",
        "| Video | Variant | Preset | Timestamps | Status | Seconds | Cost | Transcript |",
        "|---|---|---|---|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            "| {video} | {variant} | {preset} | {timestamps} | {status} | {elapsed} | {cost} | {transcript} |".format(
                **{key: markdown_cell(value) for key, value in row.items()}
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def print_plan(plan: list[PlanItem]) -> None:
    if not plan:
        print("No enabled videos or variants found.")
        return
    print("Planned variants:")
    for item in plan:
        status = f"skip: {item.skip_reason}" if item.skip_reason else f"new passes: {item.pass_count}"
        print(f"- {item.video_id}/{item.variant_id}: {status}")
        print(f"  {shlex.join(item.command)}")


def read_json_safely(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def resolve_path(value: Any) -> Path:
    path = Path(str(value)).expanduser()
    if path.is_absolute():
        return path
    return REPO_ROOT / path


def safe_id(value: str) -> str:
    cleaned = "".join(character.lower() if character.isalnum() else "-" for character in value)
    cleaned = "-".join(part for part in cleaned.split("-") if part)
    if cleaned:
        return cleaned[:80]
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]


def markdown_cell(value: Any) -> str:
    if value is None:
        return ""
    return str(value).replace("|", "\\|")


if __name__ == "__main__":
    raise SystemExit(main())
