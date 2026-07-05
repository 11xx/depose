from __future__ import annotations

import os
import shlex
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path


class AuthError(RuntimeError):
    pass


class MissingCredentialError(AuthError):
    pass


@dataclass(frozen=True)
class Secret:
    value: str = field(repr=False)
    source: str


@dataclass(frozen=True)
class ProviderAuthConfig:
    env_names: tuple[str, ...]
    command_env_name: str
    authinfo_machines: tuple[str, ...]
    secret_tool_attrs: tuple[str, ...]


PROVIDERS: dict[str, ProviderAuthConfig] = {
    "openai": ProviderAuthConfig(
        env_names=("YT_TRANSCRIBE_OPENAI_API_KEY", "OPENAI_API_KEY"),
        command_env_name="YT_TRANSCRIBE_OPENAI_API_KEY_CMD",
        authinfo_machines=(
            "api.openai.com",
            "openai.com",
            "openai",
            "yt-transcribe-openai",
        ),
        secret_tool_attrs=("service", "yt-transcribe", "provider", "openai"),
    ),
    "openrouter": ProviderAuthConfig(
        env_names=("YT_TRANSCRIBE_OPENROUTER_API_KEY", "OPENROUTER_API_KEY"),
        command_env_name="YT_TRANSCRIBE_OPENROUTER_API_KEY_CMD",
        authinfo_machines=(
            "openrouter.ai",
            "api.openrouter.ai",
            "openrouter",
            "yt-transcribe-openrouter",
        ),
        secret_tool_attrs=("service", "yt-transcribe", "provider", "openrouter"),
    ),
}


def resolve_api_key(provider: str, authinfo_path: Path | None = None) -> Secret:
    try:
        config = PROVIDERS[provider]
    except KeyError as exc:
        raise AuthError(f"Unsupported auth provider: {provider}") from exc

    for name in config.env_names:
        value = os.environ.get(name)
        if value:
            return Secret(value=value.strip(), source=f"env:{name}")

    command = os.environ.get(config.command_env_name)
    if command:
        value = _run_key_command(command)
        if value:
            return Secret(value=value, source=f"command:{config.command_env_name}")

    secret_tool_value = _lookup_secret_tool(config.secret_tool_attrs)
    if secret_tool_value:
        return Secret(value=secret_tool_value, source="secret-tool")

    authinfo_value = _lookup_authinfo(config.authinfo_machines, authinfo_path)
    if authinfo_value:
        return Secret(value=authinfo_value.value, source=authinfo_value.source)

    names = ", ".join(config.env_names)
    machines = ", ".join(config.authinfo_machines[:2])
    raise MissingCredentialError(
        f"No API key found for {provider}. Set one of {names}, configure "
        f"{config.command_env_name}, store a secret-tool item with service "
        f"yt-transcribe/provider {provider}, or add an authinfo entry for "
        f"{machines}."
    )


def try_resolve_api_key(provider: str, authinfo_path: Path | None = None) -> Secret | None:
    try:
        return resolve_api_key(provider, authinfo_path)
    except MissingCredentialError:
        return None


def _run_key_command(command: str) -> str | None:
    try:
        args = shlex.split(command)
    except ValueError as exc:
        raise AuthError(f"Invalid API key command: {exc}") from exc
    if not args:
        return None
    try:
        result = subprocess.run(
            args,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise AuthError(f"API key command failed: {exc}") from exc
    return result.stdout.strip() or None


def _lookup_secret_tool(attrs: tuple[str, ...]) -> str | None:
    if shutil.which("secret-tool") is None:
        return None
    try:
        result = subprocess.run(
            ["secret-tool", "lookup", *attrs],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None


def _lookup_authinfo(
    machines: tuple[str, ...],
    explicit_path: Path | None,
) -> Secret | None:
    paths = [explicit_path] if explicit_path else _default_authinfo_paths()
    for path in paths:
        if path is None or not path.exists():
            continue
        content = _read_authinfo(path)
        value = _find_password(content, machines)
        if value:
            return Secret(value=value, source=f"authinfo:{path}")
    return None


def _default_authinfo_paths() -> list[Path]:
    home = Path.home()
    return [home / ".authinfo.gpg", home / ".authinfo", home / ".netrc"]


def _read_authinfo(path: Path) -> str:
    if path.suffix == ".gpg":
        return _decrypt_gpg(path)
    _validate_private_file(path)
    return path.read_text(encoding="utf-8")


def _decrypt_gpg(path: Path) -> str:
    if shutil.which("gpg") is None:
        raise AuthError(f"Cannot read {path}: gpg is not installed")
    try:
        result = subprocess.run(
            ["gpg", "--quiet", "--batch", "--decrypt", str(path)],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise AuthError(f"Could not decrypt {path}: {exc}") from exc
    return result.stdout


def _validate_private_file(path: Path) -> None:
    mode = path.stat().st_mode & 0o777
    if mode & 0o077:
        raise AuthError(
            f"Refusing to read {path}: permissions must not allow group/other access "
            f"(current mode {mode:03o})"
        )


def _find_password(content: str, machines: tuple[str, ...]) -> str | None:
    default_password: str | None = None
    wanted = set(machines)

    for line in content.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        try:
            tokens = shlex.split(stripped, comments=True)
        except ValueError:
            continue
        if not tokens:
            continue

        entry = _token_pairs(tokens)
        machine = entry.get("machine")
        password = entry.get("password")
        if not password:
            continue
        if machine == "default":
            default_password = password
        elif machine in wanted:
            return password

    return default_password


def _token_pairs(tokens: list[str]) -> dict[str, str]:
    entry: dict[str, str] = {}
    index = 0
    while index + 1 < len(tokens):
        key = tokens[index]
        value = tokens[index + 1]
        entry[key] = value
        index += 2
    return entry
