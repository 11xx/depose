"""Private dictionary entries, setup scopes and resolved vocabulary."""
from __future__ import annotations

import fcntl
import json
import os
import re
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path

from . import _durability as disk
from .corrections import LITERAL_TOKENIZER, LITERAL_UNICODE_POLICY, CorrectionRule, CorrectionRules
from .domain import Sha256, Wire, json_bytes
from .keys import looks_like_key
from .settings import shown_name
from .stage_tools import invalid
from .xdg import root as xdg_root

SCHEMA = "ai-transcribe-dictionary/1"
FILENAME = "dictionary.json"
_ROUTE = re.compile(r"[a-z][a-z0-9-]*:[A-Za-z0-9][A-Za-z0-9._/-]*")
_LANGUAGE = re.compile(r"[a-z]{2,3}(?:-[a-z0-9]{2,8})*")


def _term(text):
    return (isinstance(text, str) and 0 < len(text) <= 256 and text == text.strip()
            and text.isprintable() and not looks_like_key(text))


def recipients(value):
    if (not isinstance(value, (tuple, list))
            or any(not isinstance(route, str) or not _ROUTE.fullmatch(route) or looks_like_key(route) for route in value)
            or len(set(value)) != len(value)):
        raise ValueError("recipients must be distinct, exact backend:model names")
    return tuple(sorted(value))


def route_terms(value):
    """Accept both a request document's route map and its immutable form."""
    if isinstance(value, tuple):
        value = dict(value)
    if not isinstance(value, dict):
        raise ValueError("expected a route map")
    result = []
    for route in recipients(tuple(value)):
        terms = value[route]
        if not isinstance(terms, (tuple, list)) or not all(_term(term) for term in terms):
            raise ValueError("expected plain terms")
        if terms:
            result.append((route, tuple(sorted(set(terms)))))
    return tuple(result)


@dataclass(frozen=True)
class Entry(Wire):
    term: str
    setups: tuple[str, ...] = ()
    recipients: tuple[str, ...] = ()
    language: str | None = None
    unambiguous: tuple[str, ...] = ()
    mishearings: tuple[str, ...] = ()

    def __post_init__(self):
        if not _term(self.term):
            raise ValueError("expected a printable term of up to 256 characters")
        if any(shown_name(name) != name for name in self.setups) or len(set(self.setups)) != len(self.setups):
            raise ValueError("expected distinct setup names")
        recipients(self.recipients)
        if self.language is not None and not _LANGUAGE.fullmatch(self.language):
            raise ValueError("expected a lowercase language tag")
        for rule in self.rules():
            if rule.key(rule.match) == rule.key(rule.replacement):
                raise ValueError("a mishearing must differ from the term")

    def rules(self):
        for action, words in (("apply", self.unambiguous), ("candidate", self.mishearings)):
            for word in words:
                if not _term(word):
                    raise ValueError("expected a printable mishearing of up to 256 characters")
                identity = Sha256.of(json_bytes([self.to_dict(), action, word]))
                yield CorrectionRule(f"dictionary-{identity}", (self.language,) if self.language else (),
                                     word, "unicode-insensitive", self.term, "personal-dictionary", action)


@dataclass(frozen=True)
class Dictionary(Wire):
    entries: tuple[Entry, ...] = ()
    schema: str = SCHEMA

    def __post_init__(self):
        if self.schema != SCHEMA or len({e.term for e in self.entries}) != len(self.entries):
            raise ValueError("expected the dictionary schema and distinct terms")
        if len(self.entries) > 1000:
            raise ValueError("the dictionary holds at most 1000 terms")
        if sum(len(entry.unambiguous) + len(entry.mishearings) for entry in self.entries) > 1000:
            raise ValueError("the dictionary holds at most 1000 mishearings")
        by_match = {}
        by_replacement = {}
        for entry in self.entries:
            for rule in entry.rules():
                match = rule.key(rule.match)
                prior = by_match.setdefault(match, [])
                if any(_overlapping_scopes(entry, other) for other in prior):
                    raise ValueError("a mishearing has overlapping setup and language scopes")
                prior.append(entry)
                if rule.action == "apply":
                    by_replacement.setdefault(rule.key(rule.replacement), []).append(entry)
        for match, targets in by_replacement.items():
            if any(_overlapping_scopes(source, target) for source in by_match.get(match, ()) for target in targets):
                raise ValueError("a replacement also matches a mishearing in an overlapping scope")

    def for_setup(self, setup):
        return tuple(entry for entry in self.entries if not entry.setups or setup in entry.setups)


def _overlapping_scopes(first, second):
    same_language = not first.language or not second.language or first.language == second.language
    same_setup = not first.setups or not second.setups or not set(first.setups).isdisjoint(second.setups)
    return same_language and same_setup


def dictionary_path() -> Path:
    return xdg_root("CONFIG") / FILENAME


@contextmanager
def _directory(create=False):
    try:
        root = disk.open_directory(dictionary_path().parent, create=create)
    except FileNotFoundError:
        if create:
            raise
        yield None
        return
    try:
        if create:
            fcntl.flock(root, fcntl.LOCK_EX)
        yield root
    finally:
        os.close(root)


def _read(root):
    try:
        if root is None:
            return Dictionary()
        with os.fdopen(disk.open_regular(root, FILENAME), "rb") as stream:
            if os.fstat(stream.fileno()).st_mode & 0o077:
                raise invalid("dictionary", "Dictionary file permissions must be private (0600)")
            body = stream.read(2**20 + 1)
        if len(body) > 2**20:
            raise invalid("dictionary", "Dictionary exceeds 1 MiB")
        return Dictionary.from_bytes(body)
    except FileNotFoundError:
        return Dictionary()
    except (ValueError, TypeError, UnicodeError) as exc:
        raise invalid("dictionary", "Invalid dictionary; check its schema, terms and scopes") from exc


def read():
    try:
        with _directory() as root:
            return _read(root)
    except OSError as exc:
        raise invalid("dictionary", "Could not read the private dictionary") from exc


def update(term, *, entry=None):
    try:
        with _directory(create=True) as root:
            entries = {item.term: item for item in _read(root).entries}
            if entry is None:
                if term not in entries:
                    raise invalid("dictionary", "Term is absent")
                del entries[term]
            elif term in entries:
                raise invalid("dictionary", "Term already exists")
            else:
                entries[term] = entry
            updated = Dictionary(tuple(entries[name] for name in sorted(entries)))
            body = updated.to_bytes()
            if len(body) > 2**20:
                raise invalid("dictionary", "Dictionary exceeds 1 MiB")
            disk.replace_bytes_at(root, FILENAME, body)
    except OSError as exc:
        raise invalid("dictionary", "Could not update the private dictionary") from exc


def control(candidate):
    """Vocabulary is optional on a route and requires an adapter with a priced dispatch contract."""
    if candidate is None:
        return None
    from .adapters.cloud import CLOUD
    qualified = getattr(CLOUD.get(candidate.backend), "dictionary_control", None)
    return qualified(candidate) if qualified else None


def correction_rules(setup):
    from .setups import names
    if setup not in names():
        raise invalid("setup", "Unknown setup for dictionary corrections")
    return _rules(read().for_setup(setup))


def _rules(entries):
    return CorrectionRules(tuple(rule for entry in entries for rule in entry.rules()),
                           tokenizer=LITERAL_TOKENIZER, unicode_policy=LITERAL_UNICODE_POLICY)


def _possible_recipients(request, allowed, *, ignore_source_observations: bool = False):
    """An explicit single-reading plan has a fixed primary and fixed additional routes."""
    from . import catalog, layer_plan
    from .surface import named_route, route_selector

    layered = (bool(request["layers"]) or request["readings"] is not None
               if ignore_source_observations else layer_plan.enabled(request))
    if layered or not (request["routing.model"] or request["routing.for"]):
        return allowed
    try:
        engine, model, _ = named_route(request)
        selected = {f"{engine}:{model}"} if engine is not None else set()
        if request["routing.for"]:
            use_case = catalog.presets.canonical_use_case(request["routing.for"])
            selected.add(catalog.use_case_route(use_case))
        for selector in request["routing.also"]:
            engine, model, _ = route_selector(selector)
            selected.add(f"{engine}:{model}")
    except ValueError:
        return allowed  # Request admission reports invalid route selectors.
    return tuple(route for route in allowed if route in selected)


def _resolved_terms(request, entries, allowed, *, view=None, ignore_source_observations: bool = False):
    terms = {}
    if allowed and entries and request["routing.cloud"] and not request["routing.offline"]:
        from . import catalog

        view = catalog.read_view() if view is None else view
        languages = tuple(lang.lower() for lang in request["hints.languages"])
        for route in _possible_recipients(request, allowed, ignore_source_observations=ignore_source_observations):
            candidate = view.candidate(*route.split(":", 1))
            if not control(candidate) or request["routing.zdr"] and candidate.zdr is not True:
                continue
            eligible = [entry.term for entry in entries if (not entry.recipients or route in entry.recipients)
                        and (entry.language is None or languages == (entry.language,))]
            if eligible:
                explicit = request["hints.keywords"]
                filtered = [term for term in eligible if term not in explicit]
                if filtered:
                    terms[route] = filtered
    return route_terms(terms)


def resolve(request, allowed, *, snapshot=None):
    if not request["hints.dictionary"]:
        return request.with_dictionary((), None)
    loaded = read() if snapshot is None else snapshot
    entries = loaded.for_setup(request.setup)
    rules = _rules(entries)
    terms = _resolved_terms(request, entries, allowed)
    return request.with_dictionary(terms, rules if rules.rules else None, snapshot=loaded)


def policy_fingerprint(request, allowed=None, *, snapshot=None) -> dict:
    """Content-free digest of applicable dictionary rules and upload terms, or disabled marker."""
    if not request["hints.dictionary"]:
        return {"enabled": False}
    from . import catalog

    recipients_allowed = request.dictionary_recipients if allowed is None else allowed
    loaded = snapshot if snapshot is not None else (
        request.dictionary_snapshot if request.dictionary_snapshot is not None else read()
    )
    entries = tuple(sorted(loaded.for_setup(request.setup), key=lambda entry: entry.term))
    rules = _rules(entries)
    terms = _resolved_terms(
        request,
        entries,
        recipients_allowed,
        view=catalog.CatalogView(catalog.cloud_candidates()),
        ignore_source_observations=True,
    )
    rules_sha256 = str(Sha256.of(rules.to_bytes())) if rules.rules else None
    terms_sha256 = (str(Sha256.of(json_bytes({route: list(items) for route, items in terms})))
                    if terms else None)
    return {"enabled": True, "rules_sha256": rules_sha256, "terms_sha256": terms_sha256}


def _terms(candidate, request):
    if candidate is None or not request["hints.dictionary_terms"]:
        return ()
    return dict(request["hints.dictionary_terms"]).get(f"{candidate.backend}:{candidate.model}", ())


def effective_keywords(candidate, request, kind, *, deduplicate=False):
    explicit = request["hints.keywords"]
    personal = _terms(candidate, request) if kind == "keywords" else ()
    return tuple(dict.fromkeys((*explicit, *personal))) if personal or deduplicate else explicit


def options(candidate, context):
    """Map optional terms onto the actual recipient's wire options at every upload."""
    request = context.policy.request
    from .adapters.cloud import CLOUD
    adapter = CLOUD.get(candidate.backend) if candidate is not None else None
    keywords = getattr(adapter, "effective_keywords", None)
    if keywords is not None:
        return replace(context, keywords=keywords(candidate, request))
    kind = control(candidate) if request["hints.dictionary_terms"] else None
    if kind == "keywords":
        return replace(context, keywords=effective_keywords(candidate, request, kind))
    terms = _terms(candidate, request) if kind == "prompt" else ()
    if not terms or context.speakers and candidate.capabilities.diarization:
        return context
    hint = "Expected vocabulary: " + json.dumps(terms, ensure_ascii=False)
    return replace(context, prompt=f"{context.prompt}\n\n{hint}" if context.prompt else hint)
