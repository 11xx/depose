"""yt-dlp diagnostics, version-age inspection, and agent-safe update policy."""
from __future__ import annotations

import io
import math
import os
import re
import select
import subprocess
import sys
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Any, Literal

from .request import refusal

UPDATE_MODES = ("prompt", "auto", "never")
DEFAULT_UPDATE = "prompt"
DEFAULT_PROMPT_TIMEOUT_SECONDS = 15.0
DEFAULT_STALE_AFTER_DAYS = 30
MAX_PROMPT_TIMEOUT_SECONDS = 300.0
MAX_STALE_AFTER_DAYS = 3650
UPDATE_COMMAND_TIMEOUT_SECONDS = 60.0

_VERSION_DATE = re.compile(r"^\s*(?:[A-Za-z0-9_-]+@)?(\d{4})\.(\d{2})\.(\d{2})(?:\b|\.|[^0-9]|$)")
_NON_VERSION_FAILURES = (
    re.compile(r"temporary failure in name resolution", re.I),
    re.compile(r"name or service not known", re.I),
    re.compile(r"failed to resolve", re.I),
    re.compile(r"network is unreachable", re.I),
    re.compile(r"no address associated with hostname", re.I),
    re.compile(r"connection refused", re.I),
    re.compile(r"private video|this video is private", re.I),
    re.compile(r"video unavailable|this video has been removed|this video is no longer available", re.I),
    re.compile(r"members-only content|join this channel to get access", re.I),
    re.compile(r"copyright claim", re.I),
    re.compile(r"sign in to confirm your age", re.I),
    re.compile(r"is not a valid url|unsupported url", re.I),
    re.compile(r"could not find .* cookies database|could not copy .* cookie database|failed to decrypt", re.I),
)
_EXTRACTOR_BREAKAGE = (
    re.compile(r"yt-dlp\s+-u\b|confirm you are on the latest version", re.I),
    re.compile(r"error solving .* challenge|n challenge solving failed|\[jsc\]", re.I),
    re.compile(r"only images are available for download", re.I),
    re.compile(r"requested format is not available", re.I),
    re.compile(r"unable to extract", re.I),
    re.compile(r"sign in to confirm you['’]re not a bot", re.I),
    re.compile(r"http error 403", re.I),
)
_HIGH_SIGNAL_WARNING = re.compile(
    r"challenge|\[jsc\]|only images|latest version|yt-dlp\s+-u|sabr|po token|sign in|http error|format",
    re.I,
)
_ERROR_DETAIL_LINE = re.compile(r"^(?:[A-Z][A-Za-z]*Error|Error):\s+\S")
_PACKAGE_MANAGED_PATTERNS = (
    re.compile(r"installed yt-dlp (?:with|from|via)", re.I),
    re.compile(r"package manager", re.I),
    re.compile(r"use that to update", re.I),
    re.compile(r"cannot update", re.I),
    re.compile(r"permission denied|read-only file system", re.I),
)
_TRUTHY_ENV = frozenset({"1", "true", "yes", "on"})


@dataclass(frozen=True)
class Policy:
    """Machine-local policy for diagnosing and updating the external yt-dlp binary."""
    update: str = DEFAULT_UPDATE
    prompt_timeout_seconds: float = DEFAULT_PROMPT_TIMEOUT_SECONDS
    stale_after_days: int = DEFAULT_STALE_AFTER_DAYS


@dataclass(frozen=True)
class UpdateResult:
    """Outcome of running `yt-dlp -U`."""
    status: Literal["updated", "up-to-date", "package-managed", "failed"]
    before_version: str | None
    after_version: str | None
    detail: str


@dataclass
class InteractionScope:
    """Per-invocation state governing yt-dlp update prompting, retries, and test seams."""
    policy: Policy = Policy()
    allow_prompt: bool = False
    emit_stderr: bool = False
    offline: bool = False
    progress: Any = None
    updater: Callable[[], subprocess.CompletedProcess[bytes]] | None = None
    version_probe: Callable[[], str | None] | None = None
    prompt_fn: Callable[[str, float], str] | None = None
    stdin: Any = None
    stderr: Any = None
    environ: Mapping[str, str] | None = None
    today: date | None = None
    update_attempted: bool = False
    last_update_note: str | None = None


_SCOPE: ContextVar[InteractionScope | None] = ContextVar("depose_yt_dlp_scope", default=None)


def current_scope() -> InteractionScope | None:
    return _SCOPE.get()


@contextmanager
def interaction_scope(**kwargs):
    """Bind yt-dlp interaction policy and retry state to the current command call."""
    scope = InteractionScope(**kwargs)
    token = _SCOPE.set(scope)
    try:
        yield scope
    finally:
        _SCOPE.reset(token)


@contextmanager
def command_scope(*, policy: Policy, allow_prompt: bool, emit_stderr: bool, offline: bool, progress: Any = None):
    """Open a command-level interaction scope, inheriting test seams if an outer scope supplied them."""
    outer = current_scope()
    scope = InteractionScope(
        policy=policy,
        allow_prompt=allow_prompt,
        emit_stderr=emit_stderr,
        offline=offline,
        progress=progress,
        updater=outer.updater if outer is not None else None,
        version_probe=outer.version_probe if outer is not None else None,
        prompt_fn=outer.prompt_fn if outer is not None else None,
        stdin=outer.stdin if outer is not None else None,
        stderr=outer.stderr if outer is not None else None,
        environ=outer.environ if outer is not None else None,
        today=outer.today if outer is not None else None,
    )
    token = _SCOPE.set(scope)
    try:
        yield scope
    finally:
        _SCOPE.reset(token)


def parse_config(table: Any) -> Policy:
    """Validate the optional top-level `[yt_dlp]` config table."""
    if not isinstance(table, dict):
        raise refusal("yt_dlp", "yt_dlp settings must be a table")
    unknown = set(table) - {"update", "prompt_timeout_seconds", "stale_after_days"}
    if unknown:
        raise refusal("yt_dlp", "yt_dlp accepts update, prompt_timeout_seconds, and stale_after_days")
    update = table.get("update", DEFAULT_UPDATE)
    if not isinstance(update, str) or update not in UPDATE_MODES:
        raise refusal("yt_dlp.update", "yt_dlp.update must be prompt, auto, or never")
    timeout = table.get("prompt_timeout_seconds", DEFAULT_PROMPT_TIMEOUT_SECONDS)
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or not 0 < timeout <= MAX_PROMPT_TIMEOUT_SECONDS:
        raise refusal("yt_dlp.prompt_timeout_seconds",
                      f"yt_dlp.prompt_timeout_seconds must be a number above 0 and at most {int(MAX_PROMPT_TIMEOUT_SECONDS)}")
    stale_days = table.get("stale_after_days", DEFAULT_STALE_AFTER_DAYS)
    if type(stale_days) is not int or not 1 <= stale_days <= MAX_STALE_AFTER_DAYS:
        raise refusal("yt_dlp.stale_after_days",
                      f"yt_dlp.stale_after_days must be an integer from 1 to {MAX_STALE_AFTER_DAYS}")
    return Policy(update=update, prompt_timeout_seconds=float(timeout), stale_after_days=stale_days)


def effective_policy(configured: Policy | None = None, *, environ: Mapping[str, str] | None = None) -> Policy:
    """Apply environment overrides on top of `[yt_dlp]` settings."""
    policy = configured or Policy()
    env = os.environ if environ is None else environ
    override = env.get("DEPOSE_YT_DLP_UPDATE")
    if override is not None and override.strip():
        mode = override.strip()
        if mode not in UPDATE_MODES:
            raise refusal("yt_dlp.update", "DEPOSE_YT_DLP_UPDATE must be prompt, auto, or never")
        return Policy(update=mode, prompt_timeout_seconds=policy.prompt_timeout_seconds,
                      stale_after_days=policy.stale_after_days)
    return policy


def parse_version_date(version: str | None) -> date | None:
    """Extract the release calendar date from a yt-dlp version string, or None."""
    if not isinstance(version, str):
        return None
    match = _VERSION_DATE.match(version)
    if not match:
        return None
    year, month, day = (int(group) for group in match.groups())
    try:
        return date(year, month, day)
    except ValueError:
        return None


def version_age_days(version: str | None, *, today: date | None = None) -> int | None:
    """Return non-negative age in days for a dated yt-dlp version, or None."""
    released = parse_version_date(version)
    if released is None:
        return None
    reference = datetime.now(timezone.utc).date() if today is None else today
    return max(0, (reference - released).days)


def probe_version(runner=None, *, timeout_seconds: float = 10.0) -> str | None:
    """Query `yt-dlp --version` without network access; return None when unavailable."""
    try:
        if runner is not None:
            result = runner(["yt-dlp", "--version"])
        else:
            result = subprocess.run(["yt-dlp", "--version"], capture_output=True, timeout=timeout_seconds)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    if getattr(result, "returncode", 1) != 0 or not isinstance(getattr(result, "stdout", None), bytes):
        return None
    for line in result.stdout.decode("utf-8", errors="replace").splitlines():
        text = line.strip()
        if text:
            return text
    return None


def _clip(text: str, limit: int) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: max(0, limit - 3)].rstrip() + "..."


def extract_warnings(stderr: bytes | str | None, *, limit: int = 3, max_chars: int = 240) -> tuple[str, ...]:
    """Extract concise, deduplicated yt-dlp WARNING headlines from captured stderr."""
    if stderr is None:
        return ()
    text = stderr.decode("utf-8", errors="replace") if isinstance(stderr, bytes) else str(stderr)
    raw_lines = text.splitlines()
    blocks: list[str] = []
    index = 0
    while index < len(raw_lines):
        stripped = raw_lines[index].strip()
        if stripped.startswith("WARNING:"):
            headline = stripped
            extra_error = None
            index += 1
            while index < len(raw_lines):
                next_line = raw_lines[index]
                next_stripped = next_line.strip()
                if next_stripped.startswith(("WARNING:", "ERROR:", "[")):
                    break
                if extra_error is None and _ERROR_DETAIL_LINE.match(next_stripped) and next_stripped not in headline:
                    extra_error = next_stripped
                index += 1
            combined = f"{headline} ({extra_error})" if extra_error else headline
            clipped = _clip(combined, max_chars)
            if clipped not in blocks:
                blocks.append(clipped)
        else:
            index += 1
    if len(blocks) <= limit:
        return tuple(blocks)
    high = [item for item in blocks if _HIGH_SIGNAL_WARNING.search(item)]
    chosen = high[-limit:] if high else blocks[-limit:]
    return tuple(chosen)


def _decode_stderr(stderr: bytes | str | None) -> str:
    if isinstance(stderr, bytes):
        return stderr.decode("utf-8", errors="replace")
    return stderr if isinstance(stderr, str) else ""


def is_extractor_breakage(stderr: bytes | str | None) -> bool:
    """Return True when yt-dlp stderr matches known extractor/challenge/format breakage."""
    text = _decode_stderr(stderr)
    if not text or any(pattern.search(text) for pattern in _NON_VERSION_FAILURES):
        return False
    return any(pattern.search(text) for pattern in _EXTRACTOR_BREAKAGE)


def is_update_candidate(stderr: bytes | str | None, *, version: str | None = None,
                        stale_after_days: int = DEFAULT_STALE_AFTER_DAYS, today: date | None = None) -> bool:
    """Return True when a yt-dlp failure warrants offering or attempting `yt-dlp -U`."""
    text = _decode_stderr(stderr)
    if not text or any(pattern.search(text) for pattern in _NON_VERSION_FAILURES):
        return False
    if any(pattern.search(text) for pattern in _EXTRACTOR_BREAKAGE):
        return True
    age = version_age_days(version, today=today)
    return age is not None and age >= stale_after_days


def format_failure(stderr: bytes | None, *, version: str | None = None,
                   stale_after_days: int = DEFAULT_STALE_AFTER_DAYS, today: date | None = None,
                   update_note: str | None = None) -> str:
    """Format yt-dlp stderr into a concise diagnostic preserving warnings and update hints."""
    if not isinstance(stderr, bytes):
        return ""
    text = stderr.decode("utf-8", errors="replace")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return ""
    errors = [line for line in lines if line.startswith("ERROR:")]
    primary = (errors or lines)[-1]
    warnings = extract_warnings(text)
    parts = [f": {primary}"]
    if warnings:
        parts.append(f" (warnings: {'; '.join(warnings)})")
    if update_note:
        parts.append(f". {update_note}")
    elif is_update_candidate(text, version=version, stale_after_days=stale_after_days, today=today):
        age = version_age_days(version, today=today)
        if age is not None and age >= stale_after_days:
            parts.append(f". yt-dlp {version} is {age} days old; try updating with 'yt-dlp -U'")
        elif is_extractor_breakage(text):
            parts.append(". Try updating yt-dlp with 'yt-dlp -U'")
    return "".join(parts)


def _env_truthy(env: Mapping[str, str], name: str) -> bool:
    value = env.get(name)
    if value is None:
        return False
    return value.strip().lower() in _TRUTHY_ENV


def is_interactive_environment(*, stdin=None, stderr=None, environ: Mapping[str, str] | None = None) -> bool:
    """Return True only when streams and environment look safe for a timed interactive prompt."""
    env = os.environ if environ is None else environ
    if env.get("TERM", "").strip().lower() == "dumb":
        return False
    if _env_truthy(env, "CI") or _env_truthy(env, "DEPOSE_NONINTERACTIVE") or _env_truthy(env, "NONINTERACTIVE"):
        return False
    in_stream = sys.stdin if stdin is None else stdin
    err_stream = sys.stderr if stderr is None else stderr
    try:
        return bool(in_stream.isatty() and err_stream.isatty())
    except (AttributeError, OSError, ValueError):
        return False


def prompt_update(message: str, *, timeout_seconds: float, stdin=None, stderr=None, select_fn=None) -> str:
    """Prompt on stderr for y/N with a strict stdin timeout so PTY-backed callers never hang."""
    in_stream = sys.stdin if stdin is None else stdin
    err_stream = sys.stderr if stderr is None else stderr
    selector = select.select if select_fn is None else select_fn
    try:
        fd = in_stream.fileno()
    except (AttributeError, io.UnsupportedOperation, OSError, ValueError):
        return "no"
    try:
        err_stream.write(message)
        err_stream.flush()
    except OSError:
        return "no"
    try:
        ready, _, _ = selector([fd], [], [], max(0.0, float(timeout_seconds)))
    except (OSError, ValueError):
        return "no"
    if not ready:
        try:
            err_stream.write("timed out, skipping update.\n")
            err_stream.flush()
        except OSError:
            pass
        return "timeout"
    try:
        line = in_stream.readline()
    except OSError:
        return "eof"
    if line == "":
        try:
            err_stream.write("\n")
            err_stream.flush()
        except OSError:
            pass
        return "eof"
    answer = line.strip().lower()
    return "yes" if answer in ("y", "yes") else "no"


def run_self_update(*, before_version: str | None = None,
                    updater: Callable[[], subprocess.CompletedProcess[bytes]] | None = None,
                    version_probe: Callable[[], str | None] | None = None,
                    timeout_seconds: float = UPDATE_COMMAND_TIMEOUT_SECONDS) -> UpdateResult:
    """Run `yt-dlp -U` and classify the result cleanly for standalone and package-managed installs."""
    try:
        if updater is not None:
            completed = updater()
        else:
            completed = subprocess.run(["yt-dlp", "-U"], capture_output=True, timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        return UpdateResult("failed", before_version, before_version, "yt-dlp -U timed out")
    except PermissionError:
        return UpdateResult(
            "package-managed",
            before_version,
            before_version,
            "yt-dlp self-update is unavailable for this installation (permission denied); update it via your package manager",
        )
    except OSError as exc:
        reason = exc.strerror or type(exc).__name__
        return UpdateResult("failed", before_version, before_version, f"yt-dlp -U could not run ({reason})")

    stdout = completed.stdout.decode("utf-8", errors="replace") if isinstance(completed.stdout, bytes) else ""
    stderr = completed.stderr.decode("utf-8", errors="replace") if isinstance(completed.stderr, bytes) else ""
    combined = f"{stdout}\n{stderr}".strip()
    if any(pattern.search(combined) for pattern in _PACKAGE_MANAGED_PATTERNS):
        return UpdateResult(
            "package-managed",
            before_version,
            before_version,
            "yt-dlp self-update is unavailable for this installation; update it via your package manager or installer",
        )
    if completed.returncode != 0:
        lines = [line.strip() for line in combined.splitlines() if line.strip()]
        reason = _clip(lines[-1], 180) if lines else f"exit code {completed.returncode}"
        return UpdateResult("failed", before_version, before_version, f"yt-dlp -U failed: {reason}")

    probe = probe_version if version_probe is None else version_probe
    after_version = probe() if updater is None or version_probe is not None else None
    if after_version is None:
        match = re.search(r"updated yt-dlp to\s+([^\s]+)", combined, re.I)
        if match:
            after_version = match.group(1).split("@", 1)[-1]
        elif before_version is not None:
            after_version = before_version

    if re.search(r"is up to date", combined, re.I) and not re.search(r"updated yt-dlp to", combined, re.I):
        label = f" ({after_version or before_version})" if (after_version or before_version) else ""
        return UpdateResult("up-to-date", before_version, after_version,
                            f"yt-dlp is already up to date{label}; not retrying")

    if re.search(r"updated yt-dlp to", combined, re.I) or (after_version and after_version != before_version):
        if before_version and after_version and before_version != after_version:
            detail = f"Updated yt-dlp from {before_version} to {after_version}"
        elif after_version:
            detail = f"Updated yt-dlp to {after_version}"
        else:
            detail = "Updated yt-dlp"
        return UpdateResult("updated", before_version, after_version, detail)

    label = f" ({after_version or before_version})" if (after_version or before_version) else ""
    return UpdateResult("up-to-date", before_version, after_version,
                        f"yt-dlp version did not change{label}; not retrying")


def _emit_notice(scope: InteractionScope, line: str) -> None:
    if not scope.emit_stderr:
        return
    if scope.progress is not None:
        scope.progress.finish()
    stream = sys.stderr if scope.stderr is None else scope.stderr
    try:
        stream.write(line + "\n")
        stream.flush()
    except OSError:
        pass


def maybe_update_on_failure(runner, exc: BaseException, *,
                            version: str | None = None) -> tuple[bool, str | None, str | None]:
    """Optionally prompt for or auto-run `yt-dlp -U` on a candidate failure.

    Returns `(updated, note, observed_version)`. At most one update attempt occurs per command scope.
    """
    from .stage_tools import subprocess_runner

    scope = current_scope()
    if scope is None:
        return False, None, version
    if not isinstance(exc, subprocess.CalledProcessError) or not isinstance(exc.stderr, bytes):
        return False, scope.last_update_note, version
    uses_real_runner = runner is subprocess_runner
    if not uses_real_runner and scope.updater is None and scope.prompt_fn is None:
        return False, scope.last_update_note, version

    observed = version
    if observed is None:
        if scope.version_probe is not None:
            observed = scope.version_probe()
        elif uses_real_runner:
            observed = probe_version()

    if scope.offline or scope.update_attempted:
        return False, scope.last_update_note, observed
    if not is_update_candidate(exc.stderr, version=observed, stale_after_days=scope.policy.stale_after_days,
                               today=scope.today):
        return False, None, observed
    if scope.policy.update == "never":
        return False, None, observed

    age = version_age_days(observed, today=scope.today)
    if scope.policy.update == "prompt":
        can_prompt = scope.allow_prompt and (
            scope.prompt_fn is not None
            or is_interactive_environment(stdin=scope.stdin, stderr=scope.stderr, environ=scope.environ)
        )
        if not can_prompt:
            return False, None, observed
        if scope.progress is not None:
            scope.progress.finish()
        age_text = f" ({age} days old)" if age is not None else ""
        ver_text = f" {observed}" if observed else ""
        timeout_val = scope.policy.prompt_timeout_seconds
        timeout_text = f"{int(timeout_val)}s" if float(timeout_val).is_integer() else f"{timeout_val:g}s"
        prompt = f"yt-dlp{ver_text} failed{age_text}. Run 'yt-dlp -U' and retry? [y/N] ({timeout_text} timeout): "
        scope.update_attempted = True
        if scope.prompt_fn is not None:
            answer = scope.prompt_fn(prompt, timeout_val)
        else:
            answer = prompt_update(prompt, timeout_seconds=timeout_val, stdin=scope.stdin, stderr=scope.stderr)
        if answer != "yes":
            if answer == "timeout":
                scope.last_update_note = (
                    "yt-dlp update prompt timed out; run 'yt-dlp -U' manually or set [yt_dlp] update = \"auto\" in config.toml"
                )
            return False, scope.last_update_note, observed
    elif scope.policy.update == "auto":
        if not uses_real_runner and scope.updater is None:
            return False, None, observed
        scope.update_attempted = True
        age_text = f" ({age} days old)" if age is not None else ""
        ver_text = f" {observed}" if observed else ""
        _emit_notice(scope, f"yt-dlp{ver_text} failed{age_text}; updating via 'yt-dlp -U' (yt_dlp.update = auto)...")
    else:
        return False, None, observed

    if not uses_real_runner and scope.updater is None:
        return False, None, observed

    result = run_self_update(
        before_version=observed,
        updater=scope.updater,
        version_probe=scope.version_probe if scope.version_probe is not None else (probe_version if uses_real_runner else None),
    )
    if result.status == "updated":
        scope.last_update_note = f"{result.detail}, but the retry still failed"
        _emit_notice(scope, f"{result.detail}; retrying...")
        return True, result.detail, result.after_version or observed
    scope.last_update_note = result.detail
    _emit_notice(scope, result.detail)
    return False, result.detail, result.after_version or observed


def format_tool_failure(runner, exc: BaseException, *, version: str | None = None,
                        update_note: str | None = None) -> str:
    """Format a yt-dlp subprocess failure using active scope metadata when available."""
    from .stage_tools import subprocess_runner

    scope = current_scope()
    observed = version
    if observed is None and isinstance(exc, subprocess.CalledProcessError) and isinstance(exc.stderr, bytes):
        if scope is not None and scope.version_probe is not None:
            observed = scope.version_probe()
        elif runner is subprocess_runner:
            observed = probe_version()
    stale_days = scope.policy.stale_after_days if scope is not None else DEFAULT_STALE_AFTER_DAYS
    today = scope.today if scope is not None else None
    note = update_note if update_note is not None else (scope.last_update_note if scope is not None else None)
    return format_failure(getattr(exc, "stderr", None), version=observed,
                          stale_after_days=stale_days, today=today, update_note=note)


def run_with_update(runner, argv: list[str], *, version: str | None = None) -> subprocess.CompletedProcess[bytes]:
    """Run one yt-dlp command, updating and retrying at most once when configured and eligible."""
    from .stage_tools import execute_tool, invalid

    observed = version
    while True:
        try:
            return execute_tool(runner, argv)
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            updated, note, observed = maybe_update_on_failure(runner, exc, version=observed)
            if updated:
                continue
            detail = format_tool_failure(runner, exc, version=observed, update_note=note)
            raise invalid("tools", f"{argv[0]} could not complete the media operation{detail}") from exc
