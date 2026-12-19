"""Saved-take actions use private storage, synthetic capture and a fake engine."""
import json
import socket
from types import SimpleNamespace

import pytest

from depose import cli, intake_client, recovery_editor, teaching
from depose.intake_client import IntakeError
from depose.intake_route import Routes
from depose.recovery_editor import RecoveryEditor
from test_native_intake import controller, drain


@pytest.fixture
def desk(tmp_path, monkeypatch):
    service = controller(tmp_path)
    config = tmp_path / "config.toml"
    config.write_text('[dictation]\nlive_zdr_workspace=true\n[setups.live.routing]\n'
                      'model="openrouter:elevenlabs/scribe-v3-live"\n')
    service.routes = Routes(tmp_path / "state", config=config)
    service.routes.set("live")
    monkeypatch.setattr(recovery_editor, "_duration", lambda _: "1:41")
    delivered = []
    service.paste = lambda *args: delivered.append(args)
    calls = []

    def fake(audio, expose, *, routing):
        if routing.network_eligible:
            expose()
        calls.append((audio, routing.setup))
        return "Recovered private text"

    service.engine.transcribe = fake

    def save(state="failed", *, text=None, local=False, exposed=True, issue="partial"):
        route, _ = service.routes.fast() if local else service.routes.current()
        take = service.history.new(True)
        take.audio.write_bytes(b"fixture")
        if text:
            take.save_text(text)
        return take.update(state=state, issue=issue, routing=route, exposed=exposed)

    try:
        yield SimpleNamespace(service=service, delivered=delivered, calls=calls, save=save)
    finally:
        service.close()


def click(ui, key):
    ui.view()
    assert key in ui.buttons
    ui.event(dict(epoch=ui.epoch, action="click", id=key))


def test_retry_is_explicit_once_reviewed_and_never_pastes_on_completion(desk):
    take = desk.save()
    ui = RecoveryEditor(desk.service, 1)
    click(ui, "row:0")
    view = ui.view()
    assert "may incur another charge" in str(view)
    assert ui.route.setup == "dictation" and not desk.calls
    event = dict(epoch=ui.epoch, action="click", id="retry")
    ui.event(event)
    ui.event(event)
    drain(desk.service)
    assert ui.poll()
    assert desk.calls == [(take.audio, "dictation")] and not desk.delivered
    saved = desk.service.history.read(take.id)
    assert saved.state == "ready" and not saved.paste_on_text
    assert desk.service.routes.current()[0].setup == "live"
    assert "Recovered private text" in str(ui.view()) and "retry" not in ui.buttons
    click(ui, "paste")
    assert not desk.delivered
    ui.after_hide()
    drain(desk.service)
    assert desk.delivered == [("Recovered private text", "original")] and len(desk.calls) == 1


@pytest.mark.production_catalog
def test_local_retry_and_stale_route_never_upload(desk, monkeypatch):
    take = desk.save(local=True, exposed=False)
    ui = RecoveryEditor(desk.service, 1)
    click(ui, "row:0")
    assert ui.options and all(not option.network_eligible for option in ui.options)
    assert "Transcribe locally" in str(ui.view())
    with monkeypatch.context() as patch:
        patch.setattr(desk.service.routes, "retry", lambda *_a, **_k: desk.service.routes.current()[0])
        click(ui, "retry")
        assert "changed" in ui.message and not desk.calls
    click(ui, "retry")
    drain(desk.service)
    assert desk.calls == [(take.audio, "fast")] and not desk.delivered
    assert not desk.service.history.read(take.id).exposed


def test_history_filters_without_disclosing_text_and_guards_focus(desk):
    saved = desk.save(state="ready", text="private words", issue="paste-focus-changed")
    for _ in range(9):
        desk.save(state="dispatched", text="already pasted", issue="")
    ui = RecoveryEditor(desk.service, 1)
    assert "already pasted" not in str(ui.view())
    click(ui, "next")
    assert ui.page == 1
    click(ui, "attention")
    assert ui.rows == [saved] and "private words" not in str(ui.view())
    click(ui, "row:0")
    assert "private words" in str(ui.view()) and "retry" not in ui.buttons
    click(ui, "paste")
    desk.service.focus = lambda: "other"
    with pytest.raises(IntakeError):
        desk.service.paste_review(saved, "private words", ui.target)
    saved.save_text("changed")
    with pytest.raises(IntakeError):
        desk.service.paste_review(saved, "private words", "other")
    assert not desk.calls and not desk.delivered


def test_recovery_window_and_fast_edge_do_not_launch_a_retry(desk, monkeypatch):
    desk.save()
    first, second = socket.socketpair()
    second.settimeout(3)

    def start(option):
        assert option == "--recovery"
        return SimpleNamespace(wait=lambda timeout: None), first

    monkeypatch.setattr(teaching, "_start", start)
    events = []
    monkeypatch.setattr(intake_client, "edge", lambda key: events.append(key) or 0)
    assert cli.main(["dictation", "recover"]) == 0 and events == ["recover"]
    with second, second.makefile("rb") as reader:
        assert desk.service.open_recovery() == {"state": "queued"}
        history = json.loads(reader.readline())
        assert history["op"] == "show" and history["title"] == "Dictation history"
        second.sendall(json.dumps(dict(epoch=history["epoch"], seq=1, id="cancel", action="click")).encode() + b"\n")
        assert json.loads(reader.readline()) == {"op": "hide"}
        assert not desk.calls and not desk.delivered
        desk.service.recovery.close()
        desk.service.recovery = None


def test_failed_retry_can_be_reopened_without_another_upload(desk):
    take = desk.save()
    ui = RecoveryEditor(desk.service, 1)
    click(ui, "row:0")

    def failure(_audio, expose, **kwargs):
        expose()
        desk.calls.append(1)
        raise IntakeError("synthetic failure")

    desk.service.engine.transcribe = failure
    click(ui, "retry")
    drain(desk.service)
    assert ui.poll() and len(desk.calls) == 1
    assert take.audio.exists() and not take.text() and not desk.delivered
    assert "may incur another charge" in str(ui.view())
    click(ui, "cancel")
    click(ui, "row:0")
    assert desk.calls == [1]


def test_retired_transcript_remains_text_only(desk):
    take = desk.save(state="ready", text="Private", issue="").update(retention=False)
    desk.service._record_delivery(take, "Private")
    ui = RecoveryEditor(desk.service, 1)
    assert "Private" not in str(ui.view())
    click(ui, "row:0")
    assert "Private" in str(ui.view()) and "listen" not in ui.buttons and "retry" not in ui.buttons
    click(ui, "paste")
    ui.after_hide()
    drain(desk.service)
    assert desk.delivered == [("Private", "original")] and not desk.calls


@pytest.mark.production_catalog
def test_picker_default_retry_and_local_only_routes(desk, monkeypatch):
    from depose import provider
    from depose.intake_route import RouteSnapshot, resolve_snapshot

    mai = "openrouter:microsoft/mai-transcribe-2"
    scribe = "openrouter:elevenlabs/scribe-v2"
    local = "local:faster-whisper:cuda:large-v3"
    blocked = "openrouter:microsoft/mai-transcribe-2.5"
    routes = desk.service.routes
    rows = [{"id": name, "eligible": name != blocked} for name in (mai, local, scribe, blocked, "unlisted")]
    monkeypatch.setattr(provider, "provider_list", lambda *_a, **_k: SimpleNamespace(data={"routes": rows, "next_cursor": None}))

    def choose(ui, group, model):
        click(ui, "models")
        ui.loading.result(timeout=4)
        assert ui.poll()
        click(ui, group)
        ui.view()
        assert not any(r.selector == blocked for r, _ in ui.showing)
        i = next(i for i, (r, _) in enumerate(ui.showing) if r.selector == model)
        click(ui, f"pick:{i}")

    take = desk.save()
    ui = RecoveryEditor(desk.service, 1)
    choose(ui, "cloud", mai)
    assert routes.current()[0].setup == "live"
    click(ui, "apply")
    selected = routes.current()[0]
    assert selected.selector == mai and selected.model_override
    assert routes.show()["pinned_route"] == mai and selected.zdr and selected.network_eligible
    assert RouteSnapshot.parse(selected.wire()) == selected
    click(ui, "cancel")
    click(ui, "row:0")
    assert ui.route.selector == mai and not desk.calls
    choose(ui, "cloud", scribe)
    assert all(r.network_eligible for r, _ in ui.models)
    click(ui, "apply")
    assert ui.route.selector == scribe and routes.current()[0] == selected and not desk.calls
    assert routes.retry(take, ui.route.selector) == ui.route
    click(ui, "cancel")
    choose(ui, "local", local)
    click(ui, "apply")
    snapshot = routes.current()[0]
    request, policy, _ = resolve_snapshot(snapshot, "-")
    assert request["routing.model"] == local and policy.offline and not policy.allow_cloud and not policy.fallback
    assert not routes.retry(take.update(routing=snapshot)).network_eligible
    assert all(not r.network_eligible for r, _ in routes.model_choices(take.update(routing=snapshot)))
    with pytest.raises(IntakeError):
        routes.set("openrouter:invalid/unknown")
    assert routes.current()[0] == snapshot
    choose(ui, "named", "live")
    click(ui, "apply")
    assert routes.current()[0].setup == "live"
    assert routes.reset()["setup"] == "dictation"


@pytest.mark.parametrize("code,label", [
    ("partial-http-400", "Chunk failed (400)"),
    ("file-http-429", "Rate limited (429)"),
    ("file-http-503", "Service unavailable (503)"),
    ("partial", "Incomplete transcript"),
    ("unexpected private text", "Transcription failed"),
])
def test_failed_retry_reports_same_safe_reason_in_history_and_indicator(desk, code, label):
    from depose.intake_worker import WorkerError

    take = desk.save()
    ui = RecoveryEditor(desk.service, 1)
    click(ui, "row:0")
    displayed = []
    desk.service.indicator.update = lambda state, **fields: displayed.append((state, fields.get("text")))

    def reject(audio, mark, **kwargs):
        mark()
        raise WorkerError(code)

    desk.service.engine.transcribe = reject
    click(ui, "retry")
    drain(desk.service)
    assert ui.poll()
    assert displayed[-1] == ("failed", label + " · audio saved")
    assert label in str(ui.view())
    click(ui, "cancel")
    assert label in str(ui.view())
    saved = desk.service.history.read(take.id)
    assert "private text" not in str(saved.record())
    assert not desk.delivered and not saved.text()


def wire(service, tmp_path):
    files = []
    service.export_audio = lambda take: tmp_path / f"{take.id[-12:]}.ogg"
    service.paste_file = lambda path, target: files.append((path.name, target))
    return files


def test_recovery_window_pastes_a_saved_take_as_audio_without_transcribing(desk, tmp_path):
    files = wire(desk.service, tmp_path)
    take = desk.save(state="dispatched", text="already pasted", issue="")
    ui = RecoveryEditor(desk.service, 1)
    click(ui, "row:0")
    click(ui, "paste-audio")
    assert not files
    ui.after_hide()
    drain(desk.service)
    assert files == [(f"{take.id[-12:]}.ogg", "original")]
    assert not desk.calls and not desk.delivered
    assert desk.service.history.read(take.id).state == "dispatched"


def test_paste_audio_uses_the_newest_take_with_audio_and_refuses_one_without(desk, tmp_path):
    files = wire(desk.service, tmp_path)
    older = desk.save()
    newest = desk.save()
    newest.audio.unlink()
    assert desk.service.paste_audio()["id"] == older.id
    drain(desk.service)
    assert files == [(f"{older.id[-12:]}.ogg", "original")] and not desk.calls
    with pytest.raises(IntakeError, match="no saved audio"):
        desk.service.paste_audio(newest.id)


def test_recovery_window_reads_a_take_whose_audio_is_also_a_voice_note(desk, tmp_path):
    from depose.intake_voice_notes import export

    take = desk.save()
    take.audio.chmod(0o600)
    export(take.audio, take.id, root=desk.service.history.voice_notes)
    assert take.audio.stat().st_nlink == 2
    with recovery_editor._audio(take) as audio:
        assert audio.read() == b"fixture"
