"""Revision-bound local dictation grants in the private personal dictionary."""
from __future__ import annotations

from dataclasses import replace

from . import dictionary, settings
from .corrections import correct_text
from .domain import ProviderFailure, Sha256, json_bytes


def voice_setups() -> tuple[str, ...]:
    try:
        return ("dictation", *settings.read().voice_setups)
    except ProviderFailure:
        raise ValueError("Check the dictation setup configuration.") from None


def _revision(version, group):
    return version + "." + str(Sha256.of(json_bytes(list(group))))


def _broad(entry, group):
    return not entry.setups or not set(entry.setups).issubset((*group, "notes"))


def _rules(entries):
    return [e for e in entries if e.unambiguous or e.mishearings]


def document():
    """Read original grants with a revision covering the voice setup membership."""
    group = voice_setups()
    try:
        loaded, version = dictionary.read_version()
    except ProviderFailure:
        raise ValueError("Could not read the private dictionary. Run dictionary check.") from None
    return _revision(version, group), loaded, group


def snapshot() -> tuple[str, list[dict]]:
    revision, loaded, group = document()
    by_term = {}
    for entry in loaded.for_setup("dictation"):
        by_term.setdefault(entry.term, []).append(entry)
    rows = []
    for term, grants in sorted(by_term.items()):
        rules = _rules(grants) or grants
        rows.append({"term": term, "a": [w for e in rules for w in e.unambiguous],
                     "r": [w for e in rules for w in e.mishearings],
                     "notes": all(not e.setups or "notes" in e.setups for e in rules),
                     "global": any(_broad(e, group) for e in rules)})
    return revision, rows


def _validate(edit):
    required = {"term", "a", "r", "notes"}
    if (not isinstance(edit, dict) or not required <= edit.keys()
            or edit.keys() - required - {"replace", "narrow", "global"}
            or any(type(edit.get(k, False)) is not bool for k in ("notes", "replace", "narrow", "global"))
            or any(not isinstance(edit[k], list) for k in ("a", "r"))
            or not isinstance(edit["term"], str)
            or len(edit["a"]) + len(edit["r"]) > 1000):
        raise ValueError("Expected a spelling, its mishearings and an explicit voice scope.")


def _edit(entries, edit, group):
    term = edit["term"]
    target = (*group, "notes") if edit["notes"] else group
    complete = edit.get("replace", False)
    grants = [e for e in entries if e.term == term and (not e.setups or "dictation" in e.setups)]
    if complete and not grants:
        raise ValueError("That spelling is absent from dictation. Reopen the saved terms.")
    rules = _rules(grants)
    broad = [e for e in rules or grants if _broad(e, group)]
    if broad and not edit.get("narrow"):
        raise ValueError("Confirm narrowing the broader entry to voice before editing it.")
    if len(broad) > 1 or (broad and len(rules) > 1):
        raise ValueError("Use dictionary amend to narrow these grants separately.")
    if broad:
        original = broad[0]
        if original.setups and not set(target).issubset(original.setups):
            raise ValueError("Narrowing cannot add setups. Use dictionary amend.")
        narrowed = replace(original, setups=target)
        entries[entries.index(original)] = narrowed
        rules = _rules([narrowed])

    languages = {e.language for e in rules}
    if len(languages) > 1 or (complete and len({frozenset(e.setups) for e in rules}) > 1):
        raise ValueError("Use dictionary amend to edit different scopes or languages separately.")
    language = next(iter(languages), None)
    if complete:
        if rules:
            # Changing the notes switch must not enroll existing aliases in other local setups.
            desktop = tuple(s for s in rules[0].setups if s != "notes")
            target = (*desktop, "notes") if edit["notes"] else desktop
        for grant in rules:
            if grant.hints is False:
                entries.remove(grant)
            else:
                # Only an explicit scope narrowing may alter a spelling's upload permissions.
                spelling = replace(grant, unambiguous=(), mishearings=())
                if spelling in entries:
                    entries.remove(grant)
                else:
                    entries[entries.index(grant)] = spelling

    additions = dictionary.Entry(term, target, language=language, unambiguous=tuple(edit["a"]),
                                 mishearings=tuple(edit["r"]), hints=False)
    if not (additions.unambiguous or additions.mishearings) and any(
            e.term == term and e.setups == target for e in entries):
        return
    for index, grant in enumerate(entries):
        if (grant.term == term and grant.hints is False and grant.language == language
                and set(grant.setups) == set(target)):
            entries[index] = replace(grant, unambiguous=grant.unambiguous + additions.unambiguous,
                                     mishearings=grant.mishearings + additions.mishearings)
            return
    entries.append(additions)


def _compose(current, edits, group):
    entries = list(current.entries)
    seen = set()
    count = 0
    for edit in edits:
        _validate(edit)
        count += len(edit["a"]) + len(edit["r"])
        if count > 1000:
            raise ValueError("The dictionary holds at most 1000 mishearings.")
        if edit.get("replace") and edit["term"] in seen:
            raise ValueError("A complete replacement must precede additions for that spelling.")
        seen.add(edit["term"])
        _edit(entries, edit, group)
    return current.changed(entries)


def transact(revision, edit):
    """Run a voice writer against precisely the document and group it observed."""
    if not isinstance(revision, str):
        raise ValueError("Expected a dictionary revision.")
    version, _, scope = revision.partition(".")

    def transform(current):
        group = voice_setups()
        if revision != _revision(version, group):
            raise ValueError("The voice setups changed. Reopen the saved terms.")
        return edit(current, group)

    try:
        updated = dictionary.transact(transform, revision=version)
    except ProviderFailure:
        raise ValueError("Could not save the private dictionary. Check its size and permissions.") from None
    return updated + "." + scope


def apply(revision: str, edits: list[dict]) -> str:
    """Validate all edits against a single revision and return the published revision."""
    if not isinstance(edits, list) or not 0 < len(edits) <= 1000:
        raise ValueError("Expected a dictionary revision and a nonempty list of edits.")
    return transact(revision, lambda current, group: _compose(current, edits, group))


def preview(text: str, edit: dict) -> str:
    """Preview the entire prospective dictation rule set without producer language attribution."""
    if not isinstance(text, str) or len(text) > 32768:
        raise ValueError("Choose a shorter passage to preview.")
    try:
        updated = _compose(dictionary.read(), [edit], voice_setups())
    except ProviderFailure:
        raise ValueError("Could not read the private dictionary. Run dictionary check.") from None
    rules = dictionary._rules(updated.for_setup("dictation"))
    result = correct_text(text, rules, projection_sha256=str(Sha256.of(text.encode())), utterance_id="preview")
    return result["text"]
