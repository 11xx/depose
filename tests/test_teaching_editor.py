"""Exercise the private editor through the actions emitted by its native window."""
import json
import socket
import threading
import time
from types import SimpleNamespace

from depose import dictionary, teaching, teaching_edits as review, voice_dictionary as voice
from depose.teaching_editor import Editor

ORIGINAL = "In Fold mark, the queue should remember the last song."
EDITED = "In Foldmark, the queue should remember the first song after a restart."


class Sources:
    controller = SimpleNamespace(lock=threading.Lock(), active=False, jobs=set(),
                                 _show=lambda *a, **kw: None, indicator=SimpleNamespace(theme={}))

    def latest(self):
        return [dict(id="take-3", text=ORIGINAL, label="10:03")]

    def recent(self):
        return [dict(id="take-2", text="Try the second track.", label="10:02"), *self.latest()]

    def search(self, query):
        return [d for d in self.recent() if query in str(d)]


class UI:
    def __init__(self, sources=None):
        self.editor = Editor(sources or Sources())
        self.view = self.editor.view("show")

    def __call__(self, key, value=None, *, action=None, paste=False):
        action = action or ("click" if value is None else "input")
        assert key in self.editor.visible, (key, self.editor.message)
        self.editor.event(dict(epoch=self.editor.epoch, action=action, id=key, value=value, paste=paste))
        if not self.editor.closed:
            self.view = self.editor.view()

    def select(self, i, choice):
        self(f"action:{i}")
        self(f"set:{choice}")

    def save(self):
        self("save")
        assert self.editor.closed, self.editor.message


def test_latest_select_append_edit_and_explicit_scope():
    ui = UI()
    assert ui.editor.draft.source == ORIGINAL
    ui("source", "Fold mark", action="select")
    ui("term", "Foldmark")
    ui("add:a")
    assert ui.view["focus"] == "a1"
    ui("a1", "FOld Mark")
    ui("a1", action="enter")
    ui("a2", "Folmark")
    assert "add:r" not in ui.editor.visible
    assert ui.editor.visible["preview"]["text"].startswith("In Foldmark,")
    ui("scope")
    ui("notes")
    ui.save()
    doc = dictionary.read()
    assert not doc.for_setup("evidence") and not doc.for_setup("cli")
    assert doc.for_setup("dictation") == doc.for_setup("notes")
    row, = doc.entries
    assert row.hints is False and row.unambiguous == ("Fold mark", "Folmark")
    assert row.mishearings == ()

    # Typing an existing term in One term appends and deduplicates case-insensitively.
    ui = UI()
    ui("term", "Foldmark")
    assert "merge" in ui.editor.visible and "existing-phrases" in ui.editor.visible
    ui("a0", "FOLD MARK")
    ui("add:a")
    ui("a1", "Folded mark")
    ui("scope")
    ui("notes")
    ui.save()
    assert voice.snapshot()[1][0]["a"] == ["Fold mark", "Folmark", "Folded mark"]

    # Removing phrases happens on the Saved terms edit page.
    ui = UI()
    ui("saved")
    ui("query", "folmark")
    ui("row:0")
    ui("remove:a1")
    ui("remove:a1")
    ui("scope")
    ui("desktop")
    ui.save()
    assert not dictionary.read().for_setup("notes")
    assert voice.snapshot()[1][0]["a"] == ["Fold mark"]


def test_full_text_editorial_changes_do_not_teach_or_persist():
    ui = UI()
    ui("full")
    ui("corrected", EDITED, paste=True)
    assert "save" not in ui.editor.visible
    # Checking a rule-eligible replacement directly selects Auto-replace.
    ui("tick:0")
    assert ui.editor.draft.choice(0) == "a"
    assert ui.editor.visible["count"]["text"].endswith("1 checked, 2 ignored")
    # Action menu exposes only real actions (no redundant skip/editorial labels).
    ui("action:0")
    assert set(ui.editor.draft.action_labels(0)) == {"a", "example", "part", "ignore"}
    ui("cancel")
    ui.save()
    assert voice.snapshot()[1][0]["a"] == ["Fold mark"]
    assert not review.pending() and not review.examples()
    assert "restart" not in dictionary.dictionary_path().read_text()


def test_trim_mixed_phrase_and_reject_stale_actions():
    ui = UI()
    ui("full")
    ui("corrected", ORIGINAL.replace("Fold mark", "my Foldmark"))
    ui.select(0, "part")
    old = ui.editor.epoch
    ui("after", "Not present")
    ui("trim")
    assert ui.editor.panel == "trim" and ui.editor.message
    ui("after", "Foldmark")
    ui("trim")
    # A trimmed rule-eligible phrase defaults straight to Auto-replace.
    assert ui.editor.draft.choice(0) == "a"
    ui.editor.event(dict(epoch=old, id="save", action="click"))
    assert not ui.editor.closed
    ui.select(0, "example")
    ui.save()
    row, = review.examples()
    change, = row["changes"]
    assert change["before"] == "Fold mark" and change["after"] == "Foldmark"
    assert not dictionary.dictionary_path().exists()


def test_missing_or_extra_words_need_explicit_example_and_reset_on_paste():
    ui = UI()
    ui("full")
    text = ORIGINAL.replace("should", "should also").replace("last ", "")
    ui("corrected", text)
    ui("action:0")
    assert "set:a" not in ui.editor.visible
    ui("set:example")
    ui("corrected", text, paste=True)
    assert "save" not in ui.editor.visible
    ui("tick:0")
    assert ui.editor.draft.choice(0) == "example"
    ui.save()
    change, = review.examples()[0]["changes"]
    assert not change["before"] and change["after"] == "also"
    assert not dictionary.dictionary_path().exists()


def test_review_consumes_only_approved_pairs():
    assert review.stage("take-3", review.compare(ORIGINAL, EDITED)) == 3
    ui = UI()
    ui("review")
    ui("row:0")
    ui.select(0, "example")
    ui.save()
    assert not review.pending()
    assert len(review.examples()[0]["changes"]) == 1
    ui = UI()
    ui("review")
    ui("row:0")
    ui("tick:0")
    ui.save()
    assert not review.examples() and voice.snapshot()[1][0]["a"] == ["Fold mark"]


def test_burst_retains_draft_and_older_history_searched_on_demand():
    ui = UI()
    ui("term", "Foldmark")
    ui("history")
    ui("row:0")
    assert ui.editor.draft.source == "Try the second track.\n" + ORIGINAL
    ui("history")
    ui("query", "take-3")
    ui("row:0")
    assert ui.editor.draft.term == "Foldmark"
    ui("new")
    assert not ui.editor.draft.source and "full" not in ui.editor.visible
    ui("cancel")
    assert not dictionary.dictionary_path().exists()


def test_broader_entry_requires_explicit_narrowing_and_revision():
    e = dictionary.Entry("Foldmark", unambiguous=("Fold mark",))
    dictionary.update(e.term, entry=e)
    old = dictionary.dictionary_path().read_bytes()
    ui = UI()
    ui("saved")
    ui("row:0")
    ui("add:a")
    ui("a1", "Folmark")
    ui("save")
    assert ui.editor.panel == "narrow" and dictionary.dictionary_path().read_bytes() == old
    dictionary.update("Example", entry=dictionary.Entry("Example"))
    ui("confirm")
    assert ui.editor.message and not ui.editor.closed
    assert e in dictionary.read().for_setup("evidence")


def test_undo_prior_autocorrection_offers_demotion():
    voice.apply(voice.snapshot()[0], [dict(term="Foldmark", a=["Fold mark"], r=[], notes=False)])
    sources = Sources()
    applied = ORIGINAL.replace("Fold mark", "Foldmark")
    sources.latest = lambda: [dict(id="take", label="12:00:03", text=applied, edits=[
        dict(before="Fold mark", after="Foldmark", output_span=[3, 11])])]
    ui = UI(sources)
    ui("full")
    ui("corrected", ORIGINAL)
    ui("tick:0")
    assert ui.editor.draft.choice(0) == "demote"
    ui("action:0")
    assert "set:a" not in ui.editor.visible
    ui("set:demote")
    ui.save()
    row, = voice.snapshot()[1]
    assert not row["a"] and row["r"] == ["Fold mark"]
    # Demoted phrases remain visible and removable in Saved terms.
    ui = UI(sources)
    ui("saved")
    ui("row:0")
    assert "r0" in ui.editor.visible
    ui("remove:r0")
    ui.save()
    assert not voice.snapshot()[1][0]["r"]


def test_window_is_warm_reusable_and_hides_private_state(monkeypatch, capsys):
    first, second = socket.socketpair()
    second.settimeout(3)
    monkeypatch.setattr(teaching, "_start", lambda: (SimpleNamespace(wait=lambda timeout: None), first))
    helper = teaching.Helper(Sources())
    helper.warm()
    try:
        with second, second.makefile("rb") as reader:
            def event(screen, seq, **fields):
                second.sendall(json.dumps(dict(epoch=screen["epoch"], seq=seq, **fields)).encode() + b"\n")
                return json.loads(reader.readline())
            helper.open()
            view = json.loads(reader.readline())
            assert view["op"] == "show" and view["focus"] == "term"
            assert event(view, 1, id="term", action="input", value="Privateword")["ack"] == 1
            assert event(view, 2, id="cancel", action="click") == {"op": "hide"}
            helper.open()
            again = json.loads(reader.readline())
            assert again["epoch"] != view["epoch"] and "Privateword" not in str(again)
    finally:
        helper.close()
    assert not helper.thread.is_alive()
    assert "Privateword" not in str(capsys.readouterr())


def test_helper_logs_content_free_exit_and_follows_updated_theme(monkeypatch, capsys):
    sources = Sources()
    sources.controller = SimpleNamespace(lock=threading.Lock(), active=False, jobs=set(),
                                         _show=lambda *a, **kw: None, indicator=SimpleNamespace(theme={"scheme": "dark"}))
    closed_socket, peer = socket.socketpair()
    peer.close()
    first, second = socket.socketpair()
    second.settimeout(3)
    starts = iter((
        (SimpleNamespace(returncode=127, wait=lambda timeout: 127), closed_socket),
        (SimpleNamespace(returncode=0, wait=lambda timeout: 0), first),
    ))
    monkeypatch.setattr(teaching, "_start", lambda: next(starts))
    helper = teaching.Helper(sources)
    helper.warm()
    try:
        # Let the first failing start log exit 127 before updating theme and opening.
        for _ in range(50):
            if "exit 127" in capsys.readouterr().err:
                break
            time.sleep(0.02)
        sources.controller.indicator.theme = {"scheme": "light"}
        with second, second.makefile("rb") as reader:
            helper.open()
            view = json.loads(reader.readline())
            assert view["op"] == "show" and view["light"] is True
            second.sendall(json.dumps(dict(epoch=view["epoch"], seq=1, id="cancel", action="click")).encode() + b"\n")
            assert json.loads(reader.readline()) == {"op": "hide"}
    finally:
        helper.close()
