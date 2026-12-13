"""Inspect and edit the user's personal dictionary."""
import sys
from dataclasses import replace

from . import dictionary, keys
from .commands import Parser, interruptible
from .domain import ProviderFailure


def _options(parser, *, share=False):
    parser.add_argument("term")
    parser.add_argument("--setup", action="append", default=[], required=share,
                        help="Set the complete list of setups for this grant. Repeat for each setup.")
    upload = parser.add_mutually_exclusive_group()
    upload.add_argument("--recipient", action="append", default=[],
                        help="Allow hints on this exact route if the setup permits it. Repeat for each route.")
    if share:
        return
    upload.add_argument("--local-only", action="store_true", help="Exclude this grant from all vocabulary uploads")
    parser.add_argument("--unambiguous", action="append", default=[], help="Literal mishearing to correct, repeatable")
    parser.add_argument("--mishearing", action="append", default=[], help="Literal mishearing to review, repeatable")


def _dedupe(words, skip=()):
    seen = set(skip)
    result = []
    for word in words:
        key = word.casefold()
        if key not in seen:
            seen.add(key)
            result.append(word)
    return tuple(result)


def _add(current, args):
    unambiguous = _dedupe(args.unambiguous)
    mishearings = _dedupe(args.mishearing)
    if {w.casefold() for w in unambiguous} & {w.casefold() for w in mishearings}:
        raise ValueError("conflicting actions for the same mishearing (ignoring case)")
    existing = [e for e in current.entries if e.term == args.term]
    if not existing:
        entry = dictionary.Entry(
            args.term, tuple(args.setup), tuple(args.recipient), args.language,
            unambiguous, mishearings, hints=False if args.local_only else None)
        return current.changed(sorted((*current.entries, entry), key=lambda item: item.term))
    # Append-first: when the canonical term already exists, append deduplicated
    # mishearings to the matching grant rather than rejecting the command.
    matches = existing
    if args.setup:
        wanted = set(args.setup)
        matches = [e for e in matches if set(e.setups) == wanted]
    if args.language is not None:
        matches = [e for e in matches if e.language == args.language]
    if args.local_only:
        matches = [e for e in matches if e.hints is False]
    if args.recipient:
        wanted_r = tuple(sorted(args.recipient))
        matches = [e for e in matches if e.recipients == wanted_r]
    if not matches:
        raise ValueError("Term already exists with different scopes. Use dictionary amend or share.")
    if len(matches) > 1:
        raise ValueError("Multiple grants exist for this term. Specify --setup or use dictionary amend.")
    grant, = matches
    existing_u = {w.casefold() for w in grant.unambiguous}
    existing_m = {w.casefold() for w in grant.mishearings}
    if ({w.casefold() for w in unambiguous} & existing_m) or ({w.casefold() for w in mishearings} & existing_u):
        raise ValueError("conflicting actions for the same mishearing (ignoring case)")
    added_u = _dedupe(unambiguous, existing_u)
    added_m = _dedupe(mishearings, existing_m)
    if not added_u and not added_m:
        return current
    changed = replace(grant, unambiguous=grant.unambiguous + added_u,
                      mishearings=grant.mishearings + added_m)
    return current.changed(changed if e is grant else e for e in current.entries)


def _amend(current, args):
    grants = [e for e in current.entries if e.term == args.term and (
        not args.for_setup or not e.setups or args.for_setup in e.setups)]
    if args.for_rule is not None:
        grants = [e for e in grants if any(w.casefold() == args.for_rule.casefold()
                                           for w in (*e.unambiguous, *e.mishearings))]
    if args.spelling_only:
        grants = [e for e in grants if not (e.unambiguous or e.mishearings)]
    if not grants:
        raise ValueError("Term is absent from the selected scope")
    if len(grants) > 1:
        raise ValueError("Select one grant with --for-setup, --for-rule or --spelling-only.")
    grant, = grants
    drop = {s.casefold() for s in args.drop}
    if not drop.issubset(w.casefold() for w in (*grant.unambiguous, *grant.mishearings)):
        raise ValueError("A requested mishearing is absent")
    if not any((drop, args.unambiguous, args.mishearing, args.setup, args.local_only, args.recipient)):
        raise ValueError("Specify a change to the entry")
    hints, targets = grant.hints, grant.recipients
    if args.local_only:
        hints, targets = False, ()
    elif args.recipient:
        hints = True if grant.hints is False else grant.hints
        targets = tuple(args.recipient)
    elif hints is not False and grant.setups and set(args.setup) - set(grant.setups):
        raise ValueError("Expanding a hint grant requires --recipient or --local-only")
    kept_u = tuple(w for w in grant.unambiguous if w.casefold() not in drop)
    kept_m = tuple(w for w in grant.mishearings if w.casefold() not in drop)
    req_u = _dedupe(args.unambiguous)
    req_m = _dedupe(args.mishearing)
    if ({w.casefold() for w in req_u} & {w.casefold() for w in req_m}
            or {w.casefold() for w in req_u} & {w.casefold() for w in kept_m}
            or {w.casefold() for w in req_m} & {w.casefold() for w in kept_u}):
        raise ValueError("conflicting actions for the same mishearing (ignoring case)")
    added_u = _dedupe(req_u, {w.casefold() for w in kept_u})
    added_m = _dedupe(req_m, {w.casefold() for w in kept_m})
    changed = replace(grant, setups=tuple(args.setup) or grant.setups, recipients=targets, hints=hints,
                      unambiguous=kept_u + added_u, mishearings=kept_m + added_m)
    return current.changed(changed if e is grant else e for e in current.entries)


def _share(current, args):
    if not any(e.term == args.term for e in current.entries):
        raise ValueError("Term is absent")
    spelling = dictionary.Entry(args.term, tuple(args.setup), tuple(args.recipient), hints=bool(args.recipient))
    return current.changed((*current.entries, spelling))


def main(argv):
    keys.adopt_environment()
    parser = Parser(prog="depose dictionary", description=__doc__)
    commands = parser.add_subparsers(dest="verb")
    commands.add_parser("list", help="Print the dictionary document")
    commands.add_parser("check", help="Validate the dictionary and report broad scopes")
    add = commands.add_parser("add", help="Add a canonical term")
    _options(add)
    add.add_argument("--language", type=str.lower, help="Restrict the entry to this language tag")
    commands.add_parser("remove", help="Remove all grants for an exact canonical term").add_argument("term")
    amend = commands.add_parser("amend", help="Change an existing grant in one operation")
    _options(amend)
    amend.add_argument("--for-setup", help="Select a grant that applies to this setup")
    select = amend.add_mutually_exclusive_group()
    select.add_argument("--for-rule", help="Select a grant by one of its existing mishearings")
    select.add_argument("--spelling-only", action="store_true", help="Select a spelling grant without mishearings")
    amend.add_argument("--drop", action="append", default=[], help="Remove a mishearing before adding variants, repeatable")
    _options(commands.add_parser("share", help="Share a spelling without its corrections or implicit hints"), share=True)
    try:
        with interruptible():
            args = parser.parse_args(argv)
            if args.verb is None:
                parser.print_help()
            elif args.verb == "list":
                print(dictionary.read().to_bytes().decode(), end="")
            elif args.verb == "check":
                entries = dictionary.read().entries
                print(f"Valid dictionary ({len(entries)} entries)")
                broad = sum(not e.setups and bool(e.unambiguous or e.mishearings) for e in entries)
                if broad:
                    print(f"Entries with rules in every setup, including cli and evidence: {broad}")
            elif args.verb == "add":
                dictionary.transact(lambda current: _add(current, args))
            elif args.verb == "amend":
                dictionary.transact(lambda current: _amend(current, args))
            elif args.verb == "share":
                dictionary.transact(lambda current: _share(current, args))
            else:
                dictionary.update(args.term)
    except ProviderFailure as exc:
        print(f"depose: {exc.problem.code.value}: {exc.problem.message}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"depose: invalid-request: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
    return 0
