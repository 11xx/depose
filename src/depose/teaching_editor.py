"""A private dictionary editing session. Only an explicit save publishes corrections."""
from __future__ import annotations

from dataclasses import dataclass, field

from . import teaching_edits as review, voice_dictionary as voice
from .domain import ProviderFailure


# Unchecked rows are ignored. Checking a row chooses Auto-replace for rule-eligible
# replacements, Stop replacing when undoing a prior edit, or Example only otherwise.
_KEEP = {"example", "a", "r", "demote"}
_PAGE = 12


def _control(kind, key, text, style="normal", width=0, height=34, **values):
    return dict(kind=kind, id=key, text=text, style=style, width=width, height=height, **values)


def button(key, caption, style="normal", width=0, **values):
    return _control("button", key, caption, style, width, **values)


def label(key, text, style="normal", height=24):
    return _control("label", key, text, style, height=height)


def _short(text, size=56):
    text = " ".join(text.split())
    return text if len(text) <= size else text[:size - 1] + "…"


def _pair(change):
    before, after = change["before"], change["after"]
    if not before:
        return f'Added “{after}”'
    if not after:
        return f'Removed “{before}”'
    return f"{before} → {after}"


def _variants(values):
    seen = {}
    for phrase in values:
        if phrase := phrase.strip():
            seen.setdefault(phrase.casefold(), phrase)
    return list(seen.values())


@dataclass
class Draft:
    take: str = ""
    title: str = "Choose dictation"
    source: str = ""
    trace: list = field(default_factory=list)
    term: str = ""
    a: list = field(default_factory=lambda: [""])
    r: list = field(default_factory=list)
    notes: bool = False
    existing: bool = False
    selected: str = ""
    text: str = ""
    changes: list = field(default_factory=list)
    choices: dict = field(default_factory=dict)
    trimmed: dict = field(default_factory=dict)
    record: str = ""
    pending: bool = False
    comparison_error: str = ""
    page: int = 0

    @classmethod
    def from_takes(cls, takes, title):
        text = "\n".join(take["text"] for take in takes)
        trace, offset = [], 0
        for take in takes:
            for edit in take.get("edits") or ():
                trace.append({**edit, "output_span": [x + offset for x in edit["output_span"]]})
            offset += len(take["text"]) + 1
        return cls("+".join(t["id"] for t in takes), title, text, trace, text=text)

    def compare(self, text, paste):
        self.text = text
        self.comparison_error = ""
        try:
            self.changes = review.compare(self.source, text)
        except ValueError as exc:
            self.changes = []
            self.comparison_error = str(exc)
        keys = set() if paste else {c["key"] for c in self.changes}
        for table in (self.choices, self.trimmed):
            for key in table.keys() - keys:
                del table[key]
        self.page = 0

    def change(self, i):
        original = self.changes[i]
        return self.trimmed.get(original["key"], original)

    def choice(self, i):
        return self.choices.get(self.changes[i]["key"], "ignore")

    def prior_edit(self, i):
        change = self.change(i)
        for edit in self.trace:
            if (edit["before"] == change["after"] and edit["after"] == change["before"]
                    and list(edit["output_span"]) == [change["start"], change["end"]]):
                return edit
        return None

    def default_choice(self, i):
        diff = self.change(i)
        if self.prior_edit(i):
            return "demote"
        if diff["before"] and diff["after"] and diff["rule"]:
            return "a"
        return "example"

    def badge_label(self, i, action):
        diff = self.change(i)
        if action == "ignore":
            return "Ignored"
        if action == "a":
            return "Auto-replace"
        if action == "demote":
            return "Stop replacing"
        if action == "example":
            if not diff["before"]:
                return "Missed speech"
            if not diff["after"]:
                return "Extra words"
            return "Example only"
        return "Ignored"

    def action_labels(self, i):
        diff = self.change(i)
        options = {}
        if diff["before"] and diff["after"]:
            if self.prior_edit(i):
                options["demote"] = "Stop auto-replacing this phrase"
            elif diff["rule"]:
                options["a"] = "Auto-replace in future dictation"
            options["example"] = "Save example only (don't auto-replace)"
            options["part"] = "Trim to shorter phrase…"
        elif not diff["before"]:
            options["example"] = "Save as missed speech (example only)"
        else:
            options["example"] = "Save as extra words (example only)"
        options["ignore"] = "Ignore this edit"
        return options


class Editor:
    """Model and event handler for a single, explicitly opened helper window."""

    def __init__(self, sources, epoch=1):
        self.sources = sources
        self.epoch = epoch
        self.panel = ""
        self.message = ""
        self.focus = "term"
        self.query = ""
        self.full = False
        self.drafts = {}
        self.rows = []
        self.visible = {}
        self.menu_page = 0
        self.closed = False
        self.revision, entries = voice.snapshot()
        self.entries = {e["term"]: e for e in entries}
        self.draft = Draft()
        latest = sources.latest()
        if latest:
            self._select(latest, "Latest dictation   " + latest[0]["label"][-8:])
        self.review_count = len(review.pending())

    def _switch(self, panel="", focus=""):
        self.epoch += 1
        self.panel = panel
        self.focus = focus
        self.message = ""
        self.menu_page = 0

    def _select(self, takes, title):
        key = tuple(t["id"] for t in takes)
        if key not in self.drafts:
            self.drafts[key] = Draft.from_takes(takes, title)
        self.draft = self.drafts[key]
        self._switch(focus="corrected" if self.full else "term")

    def _library(self):
        if self.panel == "history":
            self.rows = [([t], t["label"]) for t in self.sources.search(self.query)]
            if not self.query:
                recent = self.sources.recent()
                if len(recent) > 1:
                    self.rows.insert(0, (recent, f"Last {len(recent)} dictations"))
        elif self.panel == "saved":
            query = self.query.casefold()
            self.rows = [e for e in self.entries.values() if any(
                query in s.casefold() for s in (e["term"], *e["a"], *e["r"]))]
        else:
            self.rows = [*(dict(row, pending=True) for row in review.pending()),
                         *(dict(row, pending=False) for row in review.examples())]
        self.menu_page = 0

    def _load(self, index):
        if self.panel == "history":
            self._select(*self.rows[index])
            return
        row = self.rows[index]
        if self.panel == "saved":
            self.full = False
            self.draft = Draft(term=row["term"], a=list(row["a"]) or [""], r=list(row["r"]),
                               notes=row["notes"], existing=True)
            self._switch(focus="a0")
        else:
            self.full = True
            self.draft = Draft(take=row["take"], record=row["id"], pending=row["pending"],
                               title="Collected edits" if row["pending"] else "Saved example",
                               changes=row["changes"])
            self._switch()

    def _pages(self, count, page):
        if count > _PAGE:
            self.body.append([button("prev", "Previous", disabled=not page),
                              label("page", f"Page {page + 1} of {(count + _PAGE - 1) // _PAGE}"),
                              button("next", "Next", disabled=(page + 1) * _PAGE >= count)])

    def _list_view(self):
        if self.panel != "review":
            prompt = "Search by words, time or take ID" if self.panel == "history" else "Find a term or phrase"
            self.body.append([_control("input", "query", self.query, placeholder=prompt, height=40)])
        if self.panel == "saved":
            self.body.append([button("new", "+  New term", "accent")])
        start = self.menu_page * _PAGE
        for i in range(start, min(start + _PAGE, len(self.rows))):
            entry = self.rows[i]
            if self.panel == "history":
                takes, name = entry
                detail = _short(" ".join(t["text"] for t in takes))
            elif self.panel == "saved":
                name, detail = entry["term"], ", ".join((*entry["a"], *entry["r"]))
            else:
                name = "Collected" if entry["pending"] else "Example"
                detail = _pair(entry["changes"][0])
                if len(entry["changes"]) > 1:
                    detail += f"  (+{len(entry['changes']) - 1})"
            self.body.append([button(f"row:{i}", _short(f"{name}    {detail}", 68), height=40)])
        if not self.rows:
            self.body.append([label("empty", "Nothing to review" if self.panel == "review" else "No matches", "quiet")])
        self._pages(len(self.rows), self.menu_page)

    def _one_view(self):
        d = self.draft
        body = self.body
        body.append([label("spelling", "Correct spelling"), button("new", "+  New term", "quiet", 116)])
        if d.existing:
            body.append([label("existing", d.term, "title", 35)])
        else:
            body.append([_control("input", "term", d.term, placeholder="Word or phrase", height=40)])
        term = d.term.strip()
        original = self.entries.get(term)
        if original and not d.existing:
            body.append([label("merge", "Appending to saved term · " + _short(term), "accent")])
            if original["a"]:
                body.append([label("existing-phrases",
                                   "Already replacing: " + _short(", ".join(original["a"]), 54), "quiet")])
            body.append([label("edit-hint", "Open Saved terms to edit or remove existing phrases.", "quiet")])
        body.append([label("label-a", "Replace when heard as")])
        for i, phrase in enumerate(d.a):
            row = [_control("input", f"a{i}", phrase, placeholder="What Depose heard", height=38)]
            if i == len(d.a) - 1:
                row.append(button("add:a", "+", "accent", 40))
            if len(d.a) > 1 or d.existing:
                row.append(button(f"remove:a{i}", "×", "quiet", 36))
            body.append(row)
        if d.existing and d.r:
            body.append([label("label-r", "Saved without replacing")])
            for i, phrase in enumerate(d.r):
                row = [_control("input", f"r{i}", phrase, placeholder="Tracked phrase", height=38),
                       button(f"remove:r{i}", "×", "quiet", 36)]
                body.append(row)
        if original and original.get("global"):
            body.append([label("broad", "Applies outside dictation. Review its scope before saving.", "quiet")])
        edit = self._term_edit()
        if any(len(_variants(values)) != sum(bool(s.strip()) for s in values) for values in (d.a, d.r)):
            body.append([label("repeat", "Capitalization is ignored. Repeated phrases count once.", "quiet")])
        valid = bool(term and (edit["a"] or edit["r"] or d.existing))
        if d.source and term and edit["a"]:
            try:
                preview = voice.preview(d.source, {**edit, "narrow": bool(original and original["global"])})
            except ValueError as exc:
                valid = False
                body.append([label("error-preview", _short(str(exc), 70), "error")])
            else:
                if preview != d.source:
                    body.append([label("preview", _short(preview, 72), "success", 30)])
        caption = "Save changes" if d.existing else "Append to term" if original else "Save term"
        return caption, valid

    def _term_edit(self):
        d = self.draft
        return dict(term=d.term.strip(), a=_variants(d.a), r=_variants(d.r),
                    replace=d.existing, notes=d.notes)

    def _full_view(self):
        d = self.draft
        if not d.record:
            self.body.extend([[label("edited", "Edited text"), button("reset", "Restore original", "quiet", 154)],
                              [_control("area", "corrected", d.text, height=90)]])
        if d.comparison_error:
            self.body.append([label("compare-error", _short(d.comparison_error, 70), "error")])
        n = sum(c in _KEEP for c in d.choices.values())
        if not d.changes:
            self.body.append([label("hint", "Edit here or paste your corrected passage.", "quiet")])
        else:
            self.body.append([label("count", f"Changes     {n} checked, {len(d.changes) - n} ignored"),
                              button("skip", "Uncheck all", "quiet", 112, disabled=not n)])
            start = d.page * _PAGE
            for i in range(start, min(start + _PAGE, len(d.changes))):
                action = d.choice(i)
                on = action in _KEEP
                pair = _pair(d.change(i))
                style = "accent" if on else "quiet"
                self.body.append([button(f"tick:{i}", "✓" if on else "□", "active" if on else "normal", 35),
                                  button(f"pair:{i}", _short(pair, 42), style),
                                  button(f"action:{i}", d.badge_label(i, action) + "  ▾", width=164)])
            self._pages(len(d.changes), d.page)
            self.body.append([label("hint", "Unchecked edits are ignored. Check a box to auto-replace it.", "quiet")])
        if d.record and not n:
            return "Discard edits" if d.pending else "Delete example", True
        return ("Save 1 correction" if n == 1 else f"Save {n} corrections" if n else "Save corrections"), bool(n)

    def _main(self):
        d = self.draft
        self.body.append([button("history", d.title + "  ▾", "quiet"),
                          button("one", "One term", "normal" if self.full else "active", 108),
                          button("full", "Full text", "active" if self.full else "normal", 108,
                                 disabled=not (d.source or d.record))])
        if d.source:
            self.body.append([_control("source", "source", d.source, highlight=d.selected, height=64)])
            if not self.full:
                self.body.append([label("select", "Select the words Depose got wrong.", "quiet", 18)])
        caption, enabled = self._full_view() if self.full else self._one_view()
        count = f" ({self.review_count})" if self.review_count else ""
        self.body.append([button("saved", "Saved terms", "quiet"), button("review", "Review" + count, "quiet")])
        self.footer = [button("scope", "Dictation + notes  ▾" if d.notes else "Dictation only  ▾", "quiet"),
                       button("cancel", "Cancel", width=86), button("save", caption, "primary", 188, disabled=not enabled)]


    def view(self, op="update", ack=0, light=False):
        self.body = []
        self.footer = [button("cancel", "Close" if self.panel == "receipt" else "Back")]
        d = self.draft
        title = {"history": "Choose dictation", "saved": "Saved terms", "review": "Review edits",
                 "scope": "Apply corrections to", "action": "What should Depose do?", "trim": "Trim to shorter phrase",
                 "narrow": "Limit to personal speech?", "discard": "Discard from review?"}.get(
                     self.panel, "Dictation dictionary")
        if not self.panel:
            self._main()
        elif self.panel in ("history", "saved", "review"):
            self._list_view()
        elif self.panel == "scope":
            for key, caption, active in (("desktop", "Dictation only", not d.notes),
                                         ("notes", "Dictation and voice notes", d.notes)):
                self.body.append([button(key, caption, "active" if active else "normal", height=44)])
            self.body.append([label("local", "Local corrections only. No provider uploads.", "quiet")])
        elif self.panel == "action":
            self.body.append([_control("source", "pair", _pair(d.change(self.index)), height=80)])
            for key, caption in d.action_labels(self.index).items():
                style = "active" if d.choice(self.index) == key else "normal"
                self.body.append([button("set:" + key, caption, style)])
            self.body.append([label("hint", "Only Auto-replace changes future dictation automatically.", "quiet")])
        elif self.panel == "trim":
            self.body.extend([[_control("source", "whole", _pair(d.changes[self.index]), height=92)],
                              [label("heard", "What Depose heard")], [_control("input", "before", self.before)],
                              [label("said", "What you actually said")], [_control("input", "after", self.after)],
                              [label("hint", "Keep an exact phrase from each side. The rest will be skipped.", "quiet")]])
            self.footer.append(button("trim", "Use this pair", "primary"))
        elif self.panel == "narrow":
            self.body.extend([[label("warn", "These terms already apply outside personal dictation.")],
                              [_control("source", "wider", "\n".join(self.broader), height=100)],
                              [label("scope", "Keep their corrections only for dictation" +
                                     (" and voice notes?" if d.notes else "?"))],
                              [label("hint", "Other setups, including evidence, lose these rules and any linked hints.", "quiet")]])
            self.footer.append(button("confirm", "Limit and save", "primary"))
        elif self.panel == "discard":
            self.body.append([label("warn", "Remove this item without teaching any corrections?")])
            self.footer.append(button("discard", "Discard"))
        if self.message:
            self.body.insert(0, [label("warning", _short(self.message, 79), "error", 30)])
        self.visible = {c["id"]: c for row in [*self.body, self.footer] for c in row if not c.get("disabled")}
        packet = dict(op=op, epoch=self.epoch, ack=ack, light=light, title=title,
                      body=self.body, footer=self.footer)
        if self.focus:
            packet["focus"] = self.focus
            self.focus = ""
        return packet

    def _plans(self):
        d = self.draft
        if not self.full:
            return [self._term_edit()], []
        updates, examples = {}, []
        for i, change in enumerate(d.changes):
            action, pair = d.choice(i), d.change(i)
            if action not in _KEEP:
                continue
            if action == "example":
                examples.append(pair)
                continue
            before, after = pair["before"], pair["after"]
            if action == "demote":
                before, after = after, before
                entry = self.entries.get(after)
                if (not d.prior_edit(i) or not entry or entry["notes"] != d.notes
                        or before.casefold() not in {a.casefold() for a in entry["a"]}):
                    raise ValueError("Check the saved term and its scope before changing this correction.")
                edit = updates.setdefault(after, dict(term=after, notes=d.notes, a=[], r=[]))
                if not edit.get("replace"):
                    edit.update(replace=True, a=[*entry["a"], *edit["a"]], r=[*entry["r"], *edit["r"]])
                edit["a"] = [a for a in edit["a"] if a.casefold() != before.casefold()]
                edit["r"].append(before)
            else:
                if not pair["rule"] or not before or not after:
                    raise ValueError("Only a pair of short phrases can be a dictionary rule.")
                updates.setdefault(after, dict(term=after, notes=d.notes, a=[], r=[]))[action].append(before)
        for edit in updates.values():
            for variant in ("a", "r"):
                edit[variant] = _variants(edit[variant])
        return list(updates.values()), examples

    def _save(self, confirmed=False):
        d = self.draft
        edits, examples = self._plans()
        record = d.record if self.full else ""
        if not edits and not examples:
            if record:
                self._switch("discard")
            return
        self.broader = [e["term"] for e in edits if self.entries.get(e["term"], {}).get("global")]
        if self.broader and not confirmed:
            self._switch("narrow")
            return
        for edit in edits:
            if edit["term"] in self.broader:
                edit["narrow"] = True
        if edits:
            voice.apply(self.revision, edits)
        try:
            if record or examples:
                review.finish(record or None, d.take, examples)
        except (ValueError, OSError):
            if not edits:
                raise
            self._switch("receipt")
            self.message = "Dictionary saved. Review update failed. Reopen to check the queue."
            return
        self.closed = True

    def _input(self, key, value, paste):
        d = self.draft
        if key == "query":
            self.query = value
            self._library()
        elif key == "term":
            d.term = value
        elif key == "corrected":
            d.compare(value, paste)
        elif key in ("before", "after"):
            setattr(self, key, value)
        else:
            getattr(d, key[0])[int(key[1:])] = value

    def _add(self, kind):
        phrases = getattr(self.draft, kind)
        if len(phrases) >= 256:
            raise ValueError("Too many phrases for the editor.")
        phrases.append("")
        self.focus = f"{kind}{len(phrases) - 1}"

    def _click(self, key):
        d = self.draft
        verb, _, arg = key.partition(":")
        if key == "cancel":
            if self.panel and self.panel != "receipt":
                self._switch()
            else:
                self.closed = True
        elif key in ("history", "saved", "review"):
            self.query = ""
            self._switch(key, "" if key == "review" else "query")
            self._library()
        elif key in ("next", "prev"):
            step = 1 if key == "next" else -1
            if self.panel:
                self.menu_page += step
            else:
                d.page += step
            self.epoch += 1
        elif verb == "row":
            self._load(int(arg))
        elif key == "new":
            self.draft = Draft()
            self.full = False
            self._switch(focus="term")
        elif key in ("one", "full"):
            self.full = key == "full"
            self._switch(focus=("corrected" if not d.record else "") if self.full else "term")
        elif key == "scope":
            self._switch("scope")
        elif key in ("notes", "desktop"):
            d.notes = key == "notes"
            self._switch()
        elif verb == "add":
            self._add(arg)
        elif verb == "remove":
            phrases = getattr(d, arg[0])
            phrases.pop(int(arg[1:]))
            if arg[0] == "a" and not phrases:
                phrases.append("")
            self.epoch += 1
        elif key == "reset":
            d.compare(d.source, True)
            self._switch(focus="corrected")
        elif key == "skip":
            d.choices.clear()
        elif verb == "tick":
            index = int(arg)
            d.choices[d.changes[index]["key"]] = "ignore" if d.choice(index) in _KEEP else d.default_choice(index)
        elif verb in ("pair", "action"):
            self.index = int(arg)
            self._switch("action")
        elif verb == "set":
            if arg == "part":
                pair = d.change(self.index)
                self.before, self.after = pair["before"], pair["after"]
                self._switch("trim", "before")
            else:
                d.choices[d.changes[self.index]["key"]] = arg
                self._switch()
        elif key == "trim":
            original = d.changes[self.index]
            trimmed = review.trim(original, self.before.strip(), self.after.strip())
            d.trimmed[original["key"]] = trimmed
            d.choices[original["key"]] = "a" if trimmed["rule"] else "example"
            self._switch()
        elif key in ("save", "confirm"):
            self._save(key == "confirm")
        elif key == "discard":
            review.dismiss(d.record)
            self.closed = True

    def event(self, data):
        """Accept only controls offered in the current view, including per-action eligibility."""
        if self.closed or data.get("epoch") != self.epoch:
            return
        key = data["id"]
        control = self.visible.get(key)
        if not control:
            return
        self.message = ""
        action, kind = data["action"], control["kind"]
        try:
            if action == "click" and kind == "button":
                self._click(key)
            elif action == "input" and kind in ("input", "area"):
                self._input(key, data["value"], data.get("paste", False))
            elif action == "enter" and kind == "input":
                if key == "term":
                    self.focus = "a0"
                elif key[0] in ("a", "r") and key[1:].isdecimal():
                    self._add(key[0])
                elif key == "query" and self.rows:
                    self._load(0)
            elif action == "select" and key == "source" and not self.full:
                phrase = data["value"].strip()
                if not phrase or phrase not in self.draft.source or len(phrase) > 256 or not phrase.isprintable():
                    raise ValueError("Select one short phrase in the transcript.")
                d = self.draft
                index = next((i for i, val in enumerate(d.a) if not val or val == d.selected), len(d.a))
                if index == len(d.a):
                    self._add("a")
                d.a[index] = d.selected = phrase
                self.focus = "term"
        except ValueError as exc:
            self.message = str(exc)
        except (OSError, ProviderFailure):
            self.message = "Cannot access the private dictionary or review queue."
