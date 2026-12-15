"""Project provider failures into safe dictation status and recovery hints."""
from __future__ import annotations

from . import keys
from .domain import ErrorCode

_STORE_KINDS = frozenset({"pass", "secret-service", "file", "command", "environment"})
_KEY_REASONS = frozenset({
    "store-locked",
    "store-timeout",
    "absent",
    "store-missing",
    "store-empty",
    "store-refused",
    "store-mismatch",
})


def credential_backend(detail: dict | None) -> str | None:
    backend = detail.get("backend") if detail else None
    return backend if isinstance(backend, str) and backend in keys.BACKENDS else None


def unlock_command(backend: str | None) -> str:
    return f"depose key unlock {backend}" if backend else "depose key list"


def _store_label(source: dict) -> str | None:
    kind = source.get("kind")
    detail = source.get("detail")
    if kind not in _STORE_KINDS or not isinstance(detail, str) or not detail or keys.looks_like_key(detail):
        return None
    if kind == "pass":
        return f"pass:{detail}"
    if kind == "command":
        return f"command: {detail}"
    if kind == "environment":
        return f"environment: {detail}"
    if kind == "file":
        return "file"
    return "secret-service"


def credential_failure(problem, *, include_label=True) -> tuple[str, dict | None]:
    args = problem.recovery[0].arguments if problem.recovery else {}
    if not isinstance(args, dict):
        return ErrorCode.CREDENTIAL_UNAVAILABLE.value, None
    detail = {}
    backend = credential_backend(args)
    if not backend:
        route = args.get("route")
        if isinstance(route, str) and ":" in route:
            prefix = route.split(":", 1)[0]
            backend = prefix if prefix in keys.BACKENDS else None
    if backend:
        detail["backend"] = backend
    source = args.get("source")
    if isinstance(source, dict):
        if source.get("kind") in _STORE_KINDS:
            detail["store_kind"] = source["kind"]
        if include_label and (label := _store_label(source)):
            detail["store_label"] = label
    reason = args.get("reason")
    http_status = args.get("http_status")
    if reason in _KEY_REASONS:
        detail["reason"] = reason
    if reason in ("store-locked", "store-timeout"):
        return "credential-store-locked", detail or None
    if http_status in (401, 403):
        detail["reason"] = f"http-{http_status}"
        detail["http_status"] = http_status
        return "credential-rejected", detail
    return ErrorCode.CREDENTIAL_UNAVAILABLE.value, detail or None
