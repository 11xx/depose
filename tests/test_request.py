"""One request, one result: the field table, the layers of defaults, and what every call returns."""
import io
import json
from dataclasses import replace
from pathlib import Path

import pytest

import support
from depose import catalog, commands, engine, reference, setups
from depose.cloud import HTTPResponse
from depose.domain import ErrorCode, EvidenceManifest, EvidenceRecord, Problem, Processing, ProviderFailure, ResultKind, Status
from depose.evidence import read_bytes, verify_bundle
from depose.commands import parse_run_request
from depose.request import FIELDS, SCHEMA, TABLE, Request, assignments
from depose.resolution import RoutePlan, resolve_plan
from depose.result import Bundle, Cost, Result, render, status_word
from depose.setups import resolve
from depose.surface import plan_digest, run, submit
from support.catalog import OPENROUTER_CHEAPEST, OPENROUTER_RELAY
from support.media_stages import FakeTools
from support.provider_list import install_assets
from support.provider_surface import fake_worker, records
from support.settings import configure

FIELD_SETUP = """
[setups.field.routing]
preset = "balanced"
prefer = "cloud"
fallback = false
[setups.field.cloud]
max_cost_usd = 0.5
[setups.field.hints]
languages = ["en"]
"""


def planned(capsys, argv, policy, **seams):
    """The result document `plan` prints for a command line, planned for ten minutes of audio."""
    code = commands.plan_command([*argv, "--json"], policy=policy, runner=FakeTools(duration=600), **seams)
    return code, json.loads(capsys.readouterr().out)


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "example.wav"
    path.write_bytes(b"example audio")
    return str(path)


def test_one_request_plans_alike_from_flags_a_document_and_a_setup(capsys, policy, source):
    """The same fields reach the same request and the same plan however they arrive; a form that
    resolved a field differently would change both digests."""
    configure(FIELD_SETUP)
    document = {"routing": {"prefer": "cloud", "fallback": False, "preset": "balanced"}, "cloud": {"max_cost_usd": 0.5},
                "hints": {"languages": ["en"]}}
    forms = {
        "flags": planned(capsys, [source, "--prefer", "cloud", "--no-fallback", "--preset", "balanced", "--max-cost", "0.5", "--language", "en"], policy),
        "document": planned(capsys, [source, "--request", "-"], policy, stdin=io.StringIO(json.dumps(document))),
        "setup": planned(capsys, [source, "--setup", "field"], policy),
        "set": planned(capsys, [source, "--set", "routing.prefer=cloud", "--set", "routing.fallback=false",
                                "--set", "routing.preset=balanced", "--set", "cloud.max_cost_usd=0.5",
                                "--set", "hints.languages=en"], policy),
    }
    assert {code for code, _ in forms.values()} == {0}
    assert len({result["plan"]["sha256"] for _, result in forms.values()}) == 1
    assert len({result["request_sha256"] for _, result in forms.values()}) == 1
    _, other = planned(capsys, [source, "--prefer", "cloud", "--no-fallback", "--max-cost", "0.6", "--language", "en"], policy)
    assert other["plan"]["sha256"] != forms["flags"][1]["plan"]["sha256"]


@pytest.mark.parametrize("arrival", ["document", "set", "flag", "settings", "setup"])
def test_an_unknown_key_is_refused_by_name_wherever_it_arrives(arrival, capsys, policy, source):
    argv, stdin = [source], None
    if arrival == "document":
        argv, stdin = [source, "--request", "-"], io.StringIO('{"routing": {"prefre": "cloud"}}')
    elif arrival == "set":
        argv = [source, "--set", "routing.prefre=cloud"]
    elif arrival == "flag":
        argv = [source, "--prefre", "cloud"]
    elif arrival == "settings":
        configure('[routing]\nprefre = "cloud"\n')
    else:
        configure('[setups.notes.routing]\nprefre = "cloud"\n')
        argv = [source, "--setup", "notes"]
    code, result = planned(capsys, argv, policy, stdin=stdin)
    assert (code, result["status"], [problem["code"] for problem in result["problems"]]) == (2, "refused", ["unknown-key"])
    problem, = result["problems"]
    assert "prefre" in problem["field"] and problem["field"] in problem["message"]


def test_each_layer_overrides_the_one_before(monkeypatch):
    """Defaults, the settings file's top level, the built-in setup, `[setups.NAME]`, then the call."""
    key, name = "cloud.max_cost_usd", "probe"
    monkeypatch.setitem(setups.BUILT_IN, name, {key: 0.33})
    assert resolve()[key] is TABLE[key].default is None
    configure("[cloud]\nmax_cost_usd = 0.31\n")
    assert resolve()[key] == 0.31
    assert resolve(setup=name)[key] == 0.33
    configure("[cloud]\nmax_cost_usd = 0.31\n[setups.probe.cloud]\nmax_cost_usd = 0.34\n")
    assert resolve(setup=name)[key] == 0.34
    assert resolve(setup=name, call={key: 0.35})[key] == 0.35
    assert resolve(setup="cli")[key] == 0.31


def test_spend_limits_are_opt_in_and_dictation_limits_stay_separate_from_evidence():
    from datetime import datetime, timezone
    from depose import dictation, settings
    from depose.dictation_state import DailyExposure
    from depose.pipeline import usage

    assert resolve()["cloud.max_cost_usd"] is None
    assert assignments(["cloud.max_cost_usd="]) == {"cloud.max_cost_usd": None}
    assert dictation.service_options(settings.read())["request_usd"] is None
    assert dictation.service_options(settings.read())["daily_usd"] is None

    # Top-level [cloud] max_cost_usd governs normal CLI/evidence runs, not dictation.
    configure("[cloud]\nmax_cost_usd = 0.05\n")
    assert resolve(setup="cli")["cloud.max_cost_usd"] == 0.05
    assert resolve(setup="evidence")["cloud.max_cost_usd"] == 0.05
    assert resolve(setup="dictation")["cloud.max_cost_usd"] is None
    request, _, _ = dictation.resolve({}, None)
    assert request["cloud.max_cost_usd"] is None

    # Explicit dictation limits apply independently of top-level [cloud] max_cost_usd.
    configure("[cloud]\nmax_cost_usd = 0.05\n[service]\nrequest_usd = 0.03\ndaily_usd = 0.25\n")
    opts = dictation.service_options(settings.read())
    assert (opts["request_usd"], opts["daily_usd"]) == (0.03, 0.25)
    assert dictation.resolve({}, opts["request_usd"])[0]["cloud.max_cost_usd"] == 0.03
    configure("[cloud]\nmax_cost_usd = 0.01\n[setups.dictation.cloud]\nmax_cost_usd = 0.07\n")
    assert resolve(setup="dictation")["cloud.max_cost_usd"] == 0.07
    assert dictation.resolve({}, None)[0]["cloud.max_cost_usd"] == 0.07
    assert dictation.resolve({}, 0.04)[0]["cloud.max_cost_usd"] == 0.04

    # Non-dictation CLI/evidence usage receipts do not count against dictation's daily cap.
    usage._append({"time": datetime.now(timezone.utc).isoformat(), "surface": "run", "outcome": "succeeded",
                   "estimated_usd": 10.0, "reported_usd": 10.0, "cloud_posts": 10, "reused": False})
    DailyExposure(None).reserve(0.50)(0.50)
    capped = DailyExposure(0.60)
    capped.reserve(0.10)(0.10)
    with pytest.raises(ProviderFailure) as refused:
        capped.reserve(0.01)
    assert refused.value.problem.code is ErrorCode.COST_CEILING_EXCEEDED


def test_every_flag_run_accepts_is_generated_from_the_table():
    """A flag declared beside the table would be one the table's documentation, validation and digest never saw."""
    parser = commands.request_parser("depose run", "")
    generated = {option for field in FIELDS if field.flag and field.flag.startswith("--")
                 for option in ((field.flag, "--no-" + field.flag[2:]) if field.kind == "boolean" else (field.flag,))}
    actions = [action for action in parser._actions if action.dest != "help"]
    assert {option for action in actions for option in action.option_strings} == generated | set(commands.CALL_OPTIONS)
    assert {action.dest for action in actions if not action.option_strings} == {
        field.key for field in FIELDS if field.flag and not field.flag.startswith("--")}
    assert not [field.key for field in FIELDS if field.key.startswith(("cloud.retry", "cloud.pacing")) and field.flag]


def cloud_plan(policy, values, monkeypatch):
    preset = replace(catalog.PRESETS["cheap"], candidates=(OPENROUTER_RELAY, OPENROUTER_CHEAPEST))
    monkeypatch.setattr(catalog, "PRESETS", {**catalog.PRESETS, "cheap": preset})
    plan = RoutePlan.from_dict(resolve_plan(policy.with_values({"routing.prefer": "cloud", "routing.preset": "cheap",
                                                                **values}), 60).data)
    return [entry.route.id for entry in plan.routes], {entry.route.id: entry.eligibility_reasons for entry in plan.skipped}


def test_zdr_keeps_only_routes_the_catalog_marks_zero_retention_and_no_cloud_keeps_none_that_leave_the_machine(
        policy, tmp_path, monkeypatch):
    install_assets(policy, tmp_path)
    relay, cheapest = (f"openrouter:{row.model}" for row in (OPENROUTER_RELAY, OPENROUTER_CHEAPEST))
    assert not OPENROUTER_RELAY.zdr and OPENROUTER_CHEAPEST.zdr
    routes, _ = cloud_plan(policy, {}, monkeypatch)
    assert routes[:2] == [relay, cheapest]
    routes, skipped = cloud_plan(policy, {"routing.zdr": True}, monkeypatch)
    assert cheapest in routes and relay not in routes and skipped[relay] == ("data-policy-denied",)
    routes, skipped = cloud_plan(policy, {"routing.cloud": False}, monkeypatch)
    assert routes and all(route.startswith("local:") for route in routes)
    assert skipped[relay] == skipped[cheapest] == ("data-policy-denied",)


def test_dictation_does_not_fall_back_after_a_cost_refusal_and_notes_does(policy, tmp_path):
    install_assets(policy, tmp_path)
    call = {"routing.prefer": "cloud", "cloud.max_cost_usd": 0.0001}
    plans = {name: resolve_plan(replace(policy, request=resolve(setup=name, call=call)), 3600) for name in ("dictation", "notes")}
    assert not plans["dictation"].data["routes"]
    assert plans["dictation"].problems[0].code is ErrorCode.COST_CEILING_EXCEEDED
    routes = [entry["route"]["id"] for entry in plans["notes"].data["routes"]]
    assert routes and all(route.startswith("local:") for route in routes)
    assert {entry["activation"] for entry in plans["notes"].data["routes"]} == {"cloud-route-unavailable"}
    assert {name: (resolve(setup=name)["routing.zdr"], resolve(setup=name)["routing.fallback"]) for name in setups.BUILT_IN} == {
        "cli": (False, True), "fast": (False, False), "evidence": (False, True), "notes": (True, True), "dictation": (True, False)}


def test_bare_dictation_plans_zdr_cloud_without_local_fallback(capsys, policy, source, tmp_path, monkeypatch):
    """Eligible cloud routes work without a local runtime, and a named setup or call can override the default."""
    preset = replace(catalog.PRESETS["balanced"], candidates=(OPENROUTER_RELAY, OPENROUTER_CHEAPEST))
    monkeypatch.setitem(catalog.PRESETS, "balanced", preset)
    argv = [source, "--setup", "dictation"]
    code, result = planned(capsys, argv, policy)
    assert (code, result["status"]) == (0, "planned")
    assert [item["route"] for item in result["plan"]["passes"][0]["routes"]] == ["openrouter:example/cheapest"]
    install_assets(policy, tmp_path)
    code, result = planned(capsys, argv, policy)
    assert (code, result["route"]) == (0, "openrouter:example/cheapest")
    configure('[setups.dictation.routing]\nprefer = "local"\n')
    assert planned(capsys, argv, policy)[1]["route"].startswith("local:")
    assert planned(capsys, [*argv, "--prefer", "cloud"], policy)[1]["route"] == "openrouter:example/cheapest"


PROVENANCE = ("policy_sources", "routing_policy", "feature_sources", "region_policy_sources", "cloud_retry_frozen",
              "cloud_text_frozen", "features_frozen")


def keys_of(value):
    if isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from keys_of(item)
    elif isinstance(value, list):
        for item in value:
            yield from keys_of(item)


def test_a_bundle_holds_the_resolved_request_and_a_resume_plans_from_it_alone(context, tmp_path):
    """The job runs the request it was submitted with: a settings file changed before the run moves nothing."""
    base, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    configure("[cloud]\nmax_cost_usd = 0.05\n[routing]\nfallback = false\n")
    request = resolve(call={key: base[key] for key in ("source.location", "source.info_json", "output.bundle_dir", "regions.mode")})
    assert request["cloud.max_cost_usd"] == 0.05 and not request["routing.fallback"]
    submitted = submit(request, store=store)
    entry = store.job_status(submitted.job_id).submission.request
    configure('[cloud]\nmax_cost_usd = 0.9\n[routing]\nprefer = "cloud"\n')
    result = run(submitted.job_id, store=store, policy=policy, runner=FakeTools(duration=1), worker=fake_worker)
    assert result.status.processing is Processing.SUCCEEDED
    written = records(Path(request["output.bundle_dir"]))
    kept, = (record for record in written if record.kind == "request")
    assert Request.from_document(kept.data).stored() == {key: entry[key] for key in ("schema", "request")}
    assert kept.data["cloud"]["max_cost_usd"] == 0.05 and kept.data["routing"] | {"prefer": "local", "fallback": False} == kept.data["routing"]
    assert not {key for record in written for key in keys_of(record.to_dict())} & set(PROVENANCE)
    assert not set(keys_of(entry)) & set(PROVENANCE)
    outcome, = (record for record in written if record.kind == "provider-outcome")
    replanned = engine.plan(Request.from_document(kept.data), policy=policy, runner=FakeTools(duration=1))
    assert outcome.data["plan_sha256"] == replanned.plan["sha256"]
    assert outcome.data["plan_sha256"] == str(plan_digest(record.data for record in written if record.kind == "route-plan"))


def test_a_job_stored_without_a_request_is_refused_by_name_and_left_in_the_store(tmp_path, context):
    _, policy, store = context
    older = {"source": "/srv/media/example.webm", "bundle_dir": str(tmp_path / "older"), "price_max_age_days": 90}
    receipt = store.submit(older, operation_key="older")
    with pytest.raises(ProviderFailure) as refused:
        run(receipt.job_id, store=store, policy=policy)
    assert refused.value.problem.code is ErrorCode.JOB_OUTDATED and "submit it again" in refused.value.problem.message
    assert store.job_status(receipt.job_id).submission.request == older and not (tmp_path / "older").exists()


def test_a_bundle_written_without_a_request_record_still_verifies_and_reads():
    """A bundle that predates the request record is told apart by lacking one, and is read as before."""
    bundle = support.FIXTURES / "conversion" / "bundle"
    assert verify_bundle(bundle) == ()
    manifest = json.loads(read_bytes(bundle / "manifest.json"))
    kinds = {EvidenceRecord.from_bytes(read_bytes(bundle / item["path"])).kind for item in manifest["records"]}
    assert kinds and "request" not in kinds and engine.recorded_request(bundle) is None


def test_the_generated_reference_matches_the_table():
    assert (support.FIXTURES.parents[1] / "docs" / "request.md").read_text("utf-8") == reference.document()


def test_bare_setup_prints_the_verbs_and_reads_no_settings_file(capsys):
    configure("this is not a settings file [")
    assert commands.setup_command([]) == 0
    shown = capsys.readouterr()
    assert all(f"  {verb}" in shown.out for verb in ("list", "show [NAME]", "policy [NAME]")) and not shown.err
    assert commands.setup_command(["list"]) == 2 and "settings" in capsys.readouterr().err


def test_setup_list_names_the_users_setups_and_show_prints_the_whole_request(capsys):
    configure("[setups.field.routing]\nzdr = true\n[setups.notes.cloud]\nmax_cost_usd = 0.4\n")
    assert commands.setup_command(["list"]) == 0
    assert capsys.readouterr().out.split() == ["cli", "fast", "evidence", "notes", "dictation", "field"]
    assert commands.setup_command(["show", "notes", "--json"]) == 0
    stored = json.loads(capsys.readouterr().out)
    assert stored["schema"] == SCHEMA and Request.from_stored(stored) == resolve(setup="notes")
    assert stored["request"]["cloud"]["max_cost_usd"] == 0.4 and stored["request"]["routing"]["zdr"] is True
    assert commands.setup_command(["show", "absent", "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["problems"][0]["field"] == "setup"


CURRENT_SETTINGS = """
[routing]
prefer = "cloud"
[cloud]
max_cost_usd = 0.05
retry_max_attempts = 2
pacing_max_interval_seconds = 0
rate_limit_chunk_fallback = false
generation_lookup_max_seconds = 5
mai_diarization = false
regroup_max_gap_seconds = 1.5
[local]
gpu_memory_margin_mb = 256
[custody]
retain_source = true
[regions]
mode = "observe"
vocal_threshold = 0.25
[regions.cloud]
mode = "gate"
requires_regions = true
[features]
speakers = "prefer"
word_confidence = "optional"
"""


def test_the_tables_a_settings_file_holds_keep_their_meaning_as_request_keys():
    configure(CURRENT_SETTINGS)
    request = resolve()
    assert request["routing.prefer"] == "cloud" and request["cloud.retry_max_attempts"] == 2
    assert request["custody.retain_source"] and request["features.speakers"] == "prefer"
    assert request.region_policy("cloud") == {**request.region_policy("faster-whisper"), "mode": "gate", "requires_regions": True}
    assert request.region_policy("faster-whisper")["vocal_threshold"] == 0.25
    # A common region field set by the call replaces what the file set for one engine.
    assert resolve(call={"regions.mode": "off", "regions.requires_regions": False}).region_policy("cloud")["mode"] == "off"


@pytest.mark.parametrize("text,field", [
    ('[routing]\nprefer = "remote"', "routing.prefer"), ("[cloud]\nmax_cost_usd = nan", "cloud.max_cost_usd"),
    ("[cloud]\nretry_max_attempts = 11", "cloud.retry_max_attempts"), ("[features]\nspeakers = true", "features.speakers"),
    ("[regions]\nvocal_threshold = 2", "regions.vocal_threshold"), ('routing = "cloud"', "routing"),
    ('[keys]\nopenai = "example"', "keys"), ("[setups]\nnotes = 1", "[setups.notes]"),
])
def test_a_settings_file_is_refused_naming_the_file_and_the_field(text, field):
    path = configure(text)
    with pytest.raises(ProviderFailure) as refused:
        resolve()
    assert str(path) in refused.value.problem.message and field in refused.value.problem.message
    assert refused.value.problem.code is ErrorCode.INVALID_REQUEST


def test_request_refuses_invalid_cloud_admission_bounds():
    for field, values in (
        ("cloud.max_cost_usd", (-0.5, float("inf"), float("nan"))),
        ("cloud.price_max_age_days", (-1, 1.5, True)),
    ):
        for value in values:
            with pytest.raises(ProviderFailure) as refused:
                Request.over({field: value})
            assert refused.value.problem.code is ErrorCode.INVALID_REQUEST
            assert refused.value.problem.field == field
    zero = Request.over({"cloud.max_cost_usd": 0, "cloud.price_max_age_days": 0})
    assert zero["cloud.max_cost_usd"] == zero["cloud.price_max_age_days"] == 0


def test_set_reads_each_kind_of_field_and_unsets_one_that_may_be_unset():
    assert assignments(["routing.fallback=false", "cloud.retry_max_attempts=2", "audio.chunk_seconds=30",
                        "hints.languages=en,pt", "routing.model=", "features.speakers=prefer"]) == {
        "routing.fallback": False, "cloud.retry_max_attempts": 2, "audio.chunk_seconds": 30.0,
        "hints.languages": ("en", "pt"), "routing.model": None, "features.speakers": "prefer"}
    for item in ("routing.fallback=yes", "cloud.retry_max_attempts=0", "routing.prefer=", "routing.prefer"):
        with pytest.raises(ProviderFailure):
            assignments([item])


@pytest.mark.parametrize("values,field", [
    ({"features.max_speakers": 2}, "features.max_speakers"),
    ({"features.speakers": "require", "features.timestamps": "word"}, "features.speakers"),
    ({"features.text_policy": "clean", "features.sound_events": "prefer"}, "features.sound_events"),
    ({"regions.mode": "off", "regions.requires_regions": True}, "regions.requires_regions"),
    ({"custody.custodian": "mediahold"}, "custody.custodian"),
    ({"source.location": "https://example.invalid/watch", "routing.offline": True}, "routing.offline"),
    ({"output.operation_key": "example"}, "output.operation_key"),
    ({"output.bundle_dir": "/srv/bundles/example", "output.force": True}, "output.force"),
])
def test_fields_that_contradict_each_other_are_refused_naming_one(values, field):
    with pytest.raises(ProviderFailure) as refused:
        resolve(call=values)
    assert refused.value.problem.field == field


def test_standard_input_carries_the_audio_or_the_request_and_not_both(capsys):
    assert commands.run_command(["-", "--request", "-", "--json"], stdin=io.StringIO("{}")) == 2
    problem, = json.loads(capsys.readouterr().out)["problems"]
    assert problem["field"] == "--request" and "standard input" in problem["message"]


@pytest.mark.parametrize("command", [commands.plan_command, commands.run_command], ids=["plan", "run"])
@pytest.mark.parametrize("arrival", ["document", "set", "setup"])
def test_stdin_conflict_uses_the_resolved_source(command, arrival, capsys):
    """Refuse double use before asking the audio stream for any bytes."""
    class Guard:
        def read(self, *args):
            pytest.fail("audio read after stdin was claimed for the document")

    argv = ["--request", "-", "--json"]
    document = '{"source":{"location":"-"}}' if arrival == "document" else "{}"
    if arrival == "set":
        argv += ["--set", "source.location=-"]
    elif arrival == "setup":
        configure('[setups.input.source]\nlocation = "-"\n')
        argv += ["--setup", "input"]
    assert command(argv, stdin=io.StringIO(document), audio=Guard()) == 2
    problem, = json.loads(capsys.readouterr().out)["problems"]
    assert problem["field"] == "--request" and "standard input" in problem["message"]


def test_a_prefix_is_an_unknown_option(capsys, policy, source, tmp_path):
    install_assets(policy, tmp_path)
    code, result = planned(capsys, [source, "--offlin"], policy)
    assert code == 2
    problem, = result["problems"]
    assert (problem["code"], problem["field"]) == ("unknown-key", "--offlin")


def test_plan_reads_audio_from_standard_input_and_leaves_no_copy(capsys, policy, tmp_path):
    install_assets(policy, tmp_path)

    class BoundedAudio(io.BytesIO):
        def read(self, length=-1):
            assert 0 < length <= 64 * 1024, "audio reads must be bounded"
            return super().read(length)

    code, result = planned(capsys, ["-"], policy, audio=BoundedAudio(b"example audio"))
    assert code == 0 and result["status"] == "planned" and result["route"].startswith("local:")
    assert result["cost"] == {"estimated_usd": 0.0, "reported_usd": None} and not result["bundle"] and result["text"] is None
    assert not list(Path(support.FIXTURES.parents[1]).glob("standard-input")) and not [
        path for path in Path(__import__("tempfile").gettempdir()).iterdir() if path.name.startswith("depose-stdin-")]


def test_run_returns_the_result_document_and_the_text_is_rendered_from_it(context, tmp_path, capsys):
    base, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    argv = [base["source.location"], "--info-json", base["source.info_json"], "--bundle-dir", base["output.bundle_dir"],
            "--regions", "off", "--json"]
    code = commands.run_command(argv, store=store, policy=policy, runner=FakeTools(duration=1), worker=fake_worker)
    document = json.loads(capsys.readouterr().out)
    result = Result.from_dict(document)
    assert code == 0 == result.exit_code and set(document) == {
        "schema", "operation", "status", "text", "layers", "route", "reported_model", "cost", "timings", "problems",
        "bundle", "request_sha256", "plan", "segments", "duration_seconds", "language", "partial",
        "requested_route", "reused", "provider_inference_seconds", "execution", "coverage"}
    assert (result.schema, result.operation, result.status, result.text) == ("ai-transcribe-result/1", "run", "succeeded", "Example")
    assert result.duration_seconds == 1 and result.language == "en" and not result.partial
    assert [segment.text.strip() for segment in result.segments] == ["Example"]
    assert result.route == "local:faster-whisper:cpu:large-v3" and result.reported_model == "large-v3"
    assert "text" in result.layers and result.cost == Cost(0.0, 0.0) and not result.problems
    assert {"acquire", "prepare", "transcribe", "publish", "total"} <= set(result.timings)
    manifest = json.loads(read_bytes(Path(result.bundle.path) / "manifest.json"))
    assert (result.bundle.job_id, result.bundle.bundle_id) == (manifest["job_id"], manifest["id"])
    assert result.plan["passes"][0]["routes"][0]["route"] == result.route
    assert str(result.request_sha256) == str(engine.recorded_request(Path(result.bundle.path)).digest())
    text, account = render(result)
    assert text == "Example\n" and f"Route: {result.route} (reported model large-v3)" in account
    assert f"Bundle: {result.bundle.path}" in account and "Cost: estimated $0.000000; reported $0.000000" in account


def run_json(capsys, context, *options, worker=None, transport=None, duration=1):
    request, policy, store = context
    argv = [request["source.location"], "--bundle-dir", request["output.bundle_dir"], "--regions", "off",
            "--json", *options]
    code = commands.run_command(argv, policy=policy, store=store, runner=FakeTools(duration=duration),
                                worker=worker, http_transport=transport)
    return code, json.loads(capsys.readouterr().out)


def assert_no_bundle_evidence(result):
    assert all(result[key] is None for key in ("bundle", "text", "route", "reported_model", "plan"))
    assert result["layers"] == []
    assert result["cost"] == {"estimated_usd": None, "reported_usd": None}


def test_a_conflicting_destination_discloses_no_other_jobs_evidence(context, tmp_path, capsys):
    request, policy, store = context
    install_assets(policy, tmp_path, profile="cpu")
    code, first = run_json(capsys, context, worker=fake_worker)
    assert (code, first["text"]) == (0, "Example")
    other = tmp_path / "unrelated.wav"
    other.write_bytes(b"other example audio")
    code, second = run_json(capsys, (request.with_values({"source.location": str(other)}), policy, store),
                            worker=fake_worker)
    assert code == 1 and "publication-conflict" in [item["code"] for item in second["problems"]]
    assert_no_bundle_evidence(second)


def test_a_manifest_changed_after_verification_discloses_no_evidence(context, tmp_path, capsys, monkeypatch):
    _, policy, _ = context
    install_assets(policy, tmp_path, profile="cpu")
    execute = engine.execute

    def replaced(*args, **kwargs):
        outcome = execute(*args, **kwargs)
        path = outcome.bundle / "manifest.json"
        manifest = EvidenceManifest.from_bytes(read_bytes(path))
        path.write_bytes(replace(manifest, producer=replace(manifest.producer, version="example")).to_bytes())
        assert verify_bundle(outcome.bundle) == ()
        return outcome

    monkeypatch.setattr(engine, "execute", replaced)
    code, result = run_json(capsys, context, worker=fake_worker)
    assert code == 1 and [p["code"] for p in result["problems"]] == ["bundle-invalid"]
    assert_no_bundle_evidence(result)


def test_cloud_result_reports_only_observed_primary_identity(context, capsys):
    """The selected model and another pass's reported model cannot stand in for a missing primary observation."""
    request, _, _ = context
    primary = "openai:gpt-transcribe"
    replies = iter([b'{"text":"Primary"}', b'{"text":"Extra","model":"example-extra-served"}'])
    code, first = run_json(capsys, context, "--model", primary, "--also", "openai:example-plain",
                           "--operation-key", "example", transport=lambda _: HTTPResponse(200, next(replies)))
    assert (code, first["route"], first["text"], first["reported_model"]) == (0, primary, "Primary", None)
    code, reused = run_json(capsys, context, "--model", primary, "--also", "openai:example-plain",
                            "--operation-key", "example", transport=lambda _: pytest.fail("job redispatched"))
    assert (code, reused["reported_model"], reused["bundle"]) == (0, None, first["bundle"])
    assert len([p for p in records(Path(request["output.bundle_dir"])) if p.kind == "inference"]) == 2


def test_explicit_extra_pass_is_independent_of_the_primary_use_case(context, capsys):
    request, policy, _ = context
    primary, extra = "openrouter:microsoft/mai-transcribe-2", "openai:example-plain"
    options = ["--for", "technical", "--backend", "openrouter", "--also", extra]
    code, plan = planned(capsys, [request["source.location"], *options], policy)
    assert code == 0 and [p["routes"][0]["route"] for p in plan["plan"]["passes"]] == [primary, extra]
    replies = iter([b'{"text":"Primary","model":"example-primary-served"}', b'{"text":"Extra","model":"example-extra-served"}'])
    code, result = run_json(capsys, context, *options, transport=lambda _: HTTPResponse(200, next(replies)))
    assert (code, result["route"], result["text"], result["reported_model"]) == (0, primary, "Primary", "example-primary-served")
    retained = {f"records/{r.id}.json": r for r in records(Path(request["output.bundle_dir"]))}
    inventory = next(r for r in retained.values() if r.kind == "transcription-passes")
    assert [p["route"] for p in inventory.data["passes"]] == [primary, extra]
    assert len({p["projection_id"] for p in inventory.data["passes"]}) == 2
    assert [retained[p["inference"]["path"]].data["reported_models"] for p in inventory.data["passes"]] == [
        ["example-primary-served"], ["example-extra-served"]]


def test_settings_inspects_effective_values_without_a_source(capsys):
    from depose.cli import main

    path = configure(CURRENT_SETTINGS)
    code = main(["setup", "show", "--json", "--max-cost", "0.1", "--set", "cloud.retry_max_attempts=4"])
    envelope = json.loads(capsys.readouterr().out)
    assert code == 0, envelope
    assert envelope["schema"] == "ai-transcribe-request/1"
    data = envelope
    assert data["file"] == str(path)
    assert data["request"]["cloud"]["max_cost_usd"] == 0.1 and data["request"]["cloud"]["retry_max_attempts"] == 4
    assert data["request"]["regions"]["cloud"]["mode"] == "gate" and data["request"]["features"]["speakers"] == "prefer"
    assert not set(keys_of(data)) & set(PROVENANCE)


def test_what_a_person_sees_is_rendered_from_the_result_document_alone():
    problem = Problem.make(ErrorCode.COST_CEILING_EXCEEDED, "Cloud estimate exceeds the ceiling")
    result = Result("run", "partial", text="Example words", layers=("text", "timing"), route="openrouter:example/steady",
                    reported_model="example/steady-20260101", cost=Cost(0.012, None), timings={"transcribe": 1.5, "total": 2.0},
                    problems=(problem,), bundle=Bundle("/srv/bundles/example", "job-" + "0" * 32))
    text, account = render(Result.from_bytes(result.to_bytes()))
    assert text == "Example words\n"
    assert account.splitlines() == [
        "depose: cost-ceiling-exceeded: Cloud estimate exceeds the ceiling", "Status: partial",
        "Route: openrouter:example/steady (reported model example/steady-20260101)", "Layers: text, timing",
        "Cost: estimated $0.012000", "Timings: transcribe 1.50s, total 2.00s",
        "Job: job-" + "0" * 32, "Bundle: /srv/bundles/example"]


@pytest.mark.parametrize("status,problems,word,code", [
    (Status(Processing.SUCCEEDED, ResultKind.NONEMPTY), (), "succeeded", 0),
    (Status(Processing.FAILED), (), "failed", 1),
    (Status(Processing.FAILED), (ErrorCode.INVALID_REQUEST,), "refused", 2),
    (Status(Processing.FAILED), (ErrorCode.UNKNOWN_KEY,), "refused", 2),
    (Status(Processing.FAILED), (ErrorCode.JOB_OUTDATED,), "refused", 2),
    (Status(Processing.SUCCEEDED, ResultKind.PARTIAL), (), "partial", 3),
    (Status(Processing.UNAVAILABLE), (ErrorCode.INVALID_REQUEST,), "unavailable", 4),
    (Status(Processing.CANCELLED, ResultKind.PARTIAL), (), "cancelled", 130),
])
def test_a_status_has_one_word_and_one_exit_code(status, problems, word, code):
    problems = tuple(Problem.make(problem, "Example") for problem in problems)
    assert status_word(status, problems) == word and Result("run", word).exit_code == code


def test_run_translates_flags_over_the_evidence_setup(monkeypatch, source, tmp_path):
    monkeypatch.setitem(setups.BUILT_IN, "evidence", {"cloud.max_cost_usd": 0.07})
    request = parse_run_request(["--setup", "evidence", source, "--bundle-dir", str(tmp_path / "bundle"), "--model", "openai:gpt-transcribe",
                               "--timestamps", "segment", "--no-fallback", "--set", "cloud.retry_max_attempts=2", "--json"])
    assert request == resolve(setup="evidence", call={
        "source.location": source, "output.bundle_dir": str(tmp_path / "bundle"), "routing.model": "openai:gpt-transcribe",
        "features.timestamps": "segment", "routing.fallback": False, "cloud.retry_max_attempts": 2})
    assert request["cloud.max_cost_usd"] == 0.07
    for argv in ([source, "--bundle-dir", "x", "--engine", "openai"],
                 [source, "--bundle-dir", "x", "--cloud-retry-max-attempts", "2"]):
        with pytest.raises(ProviderFailure):
            parse_run_request(argv)


def test_table_flags_preserve_shell_input_types_and_only_advertise_selected_fields():
    from argparse import ArgumentParser, Namespace
    from contextlib import redirect_stderr
    from depose.request import add_flags, flag_values

    def values(parser, args):
        with redirect_stderr(io.StringIO()):
            try:
                return flag_values(parser.parse_args(args))
            except (SystemExit, AttributeError, TypeError, KeyError, ProviderFailure) as error:
                pytest.fail(f"Declared arguments did not reach the request: {error}")

    def build(only=None):
        parser = ArgumentParser()
        try:
            add_flags(parser, only=only)
        except (AttributeError, ValueError, TypeError) as error:
            pytest.fail(f"Declared flags did not build a parser: {error}")
        return parser

    parser = build()
    assert values(parser, []) == {}
    assert values(parser, ["source.wav", "--language", "en", "--language", "pt", "--speakers",
                           "--max-speakers", "3", "--chunk-seconds", "2.5", "--no-fallback",
                           "--readings", "2", "--layer", "language=prefer", "--layer", "regions=require"]) == {
        "source.location": "source.wav", "hints.languages": ("en", "pt"), "features.speakers": "require",
        "features.max_speakers": 3, "audio.chunk_seconds": 2.5, "routing.fallback": False, "readings": 2,
        "layers": (("language", ("prefer", None)), ("regions", ("require", None))),
    }
    assert values(parser, ["--speakers", "require"]) == {"features.speakers": "require"}
    assert values(parser, ["--readings", "openai:one,openrouter:two"]) == {
        "readings": ("openai:one", "openrouter:two"),
    }
    assert flag_values(Namespace(unrelated="internal", **{"regions.mode": "off"})) == {"regions.mode": "off"}

    restricted = build({"regions.mode", "regions.padding_seconds", "routing.fixture_sha256"})
    assert values(restricted, ["--regions", "gate", "--region-padding-seconds", "0.5"]) == {
        "regions.mode": "gate", "regions.padding_seconds": 0.5,
    }
    for opts in (["--regions", "unknown"], ["--max-speakers", "2"], ["unexpected.wav"]):
        with redirect_stderr(io.StringIO()) as errors, pytest.raises(SystemExit) as refusal:
            restricted.parse_args(opts)
        assert refusal.value.code == 2 and "error:" in errors.getvalue()


def test_request_layers_and_qualified_region_overrides_survive_resolution():
    from depose.request import Request

    older = {"regions.mode": "observe", "regions.cloud.mode": "gate",
             "regions.faster-whisper.padding_seconds": 2,
             "layers": {"regions": {"mode": "optional"}, "language": {"mode": "prefer"}}}
    common = {"regions.mode": "off", "regions.cohere-transcribe.mode": "gate",
              "layers": {"regions": {"mode": "require"}}}
    try:
        request = Request.over(older, common)
    except (ValueError, ProviderFailure) as error:
        pytest.fail(f"Qualified request overlays did not resolve: {error}")
    assert request.region_policy("cloud")["mode"] == "off"
    assert request.region_policy("cohere-transcribe")["mode"] == "gate"
    assert request.region_policy("faster-whisper")["padding_seconds"] == 2
    assert request.region_policy("cloud")["padding_seconds"] == 1
    assert dict(request["layers"]) == {"regions": ("require", None), "language": ("prefer", None)}
    same_layer = Request.over(older, {**common, "regions.cloud.mode": "observe"})
    assert same_layer.region_policy("cloud")["mode"] == "observe"
    assert Request.over(older, {"layers": ()})["layers"] == ()
    assert Request.over(older, {"regions.cloud.mode": None}).region_policy("cloud")["mode"] == "observe"
    with pytest.raises(ProviderFailure) as refusal:
        Request.over({"undefined.request.member": "unused"})
    assert refusal.value.problem.field == "undefined.request.member"


def test_request_boundaries_require_paired_identities_and_reject_only_conflicting_fields(tmp_path):
    from depose.request import CALLER_TAG, Request

    archive_id = "abcdefab-cdef-abcd-efab-cdefabcdef00"
    custody = {"custody.custodian": "mediahold", "custody.root": str(tmp_path), "custody.archive_id": archive_id}
    bundle = {"source.observations": str(tmp_path / "bundle"), "source.observations_sha256": "f" * 64}
    for data in (
        {}, {CALLER_TAG: "tray"}, {"source.location": str(tmp_path / "clip.wav"), "routing.offline": True},
        {"source.location": str(tmp_path / "clip.wav"), "source.info_json": str(tmp_path / "info.json")},
        {"source.location": "https://example.invalid/watch"}, {"source.location": "http://example.invalid/watch"},
        custody, bundle, {"output.retention": "none"}, {"features.speakers": "prefer", "features.timestamps": "word", "features.max_speakers": 2},
        {"features.speakers": "require", "features.timestamps": "segment"},
        {"features.text_policy": "verbatim", "features.sound_events": "prefer"},
        {"features.text_policy": "clean", "features.sound_events": "off"}, {"regions.mode": "off"},
        {"regions.mode": "observe", "regions.requires_regions": True}, {"output.bundle_dir": str(tmp_path / "output")},
    ):
        try:
            request = Request.over(data)
        except (TypeError, KeyError, ValueError, ProviderFailure) as error:
            pytest.fail(f"Independent request options were refused: {error}")
        assert {key: request[key] for key in data} == data

    invalid = (
        ({CALLER_TAG: "two words"}, CALLER_TAG),
        ({"source.observations": bundle["source.observations"]}, "source.observations"),
        ({"source.observations_sha256": bundle["source.observations_sha256"]}, "source.observations"),
        ({**bundle, "source.observations_sha256": "different"}, "source.observations_sha256"),
        ({"source.location": "http://example.invalid/watch", "routing.offline": True}, "routing.offline"),
        ({"source.location": "https://example.invalid/watch", "source.info_json": str(tmp_path / "info.json")}, "source.info_json"),
        ({k: v for k, v in custody.items() if k != "custody.root"}, "custody.custodian"),
        ({"custody.custodian": "mediahold"}, "custody.custodian"),
        ({"custody.archive_id": archive_id}, "custody.custodian"),
        ({"custody.root": str(tmp_path)}, "custody.custodian"),
        ({**custody, "custody.root": "relative"}, "custody.root"),
        ({**custody, "custody.archive_id": archive_id.upper()}, "custody.archive_id"),
        ({"regions.mode": "observe", "regions.requires_regions": True, "regions.cloud.mode": "off"}, "regions.requires_regions"),
        ({"features.max_speakers": 2}, "features.max_speakers"),
        ({"features.speakers": "require", "features.timestamps": "word"}, "features.speakers"),
        ({"features.text_policy": "clean", "features.sound_events": "prefer"}, "features.sound_events"),
        ({"output.operation_key": "synthetic-key"}, "output.operation_key"),
        ({"output.retention": "receipt", "evidence.reference_pcm": True}, "evidence.reference_pcm"),
        ({"output.retention": "receipt", "evidence.retained_audio": True}, "evidence.retained_audio"),
        ({"output.retention": "none", "evidence.retained_audio": True}, "evidence.retained_audio"),
        ({"output.bundle_dir": str(tmp_path / "output"), "output.force": True}, "output.force"),
        ({"output.bundle_dir": str(tmp_path / "output"), "output.primary": True}, "output.primary"),
    )
    for data, field_name in invalid:
        with pytest.raises((ProviderFailure, TypeError, KeyError, ValueError)) as refusal:
            Request.over(data)
        error = refusal.value
        assert type(error) is ProviderFailure
        assert error.problem.code is ErrorCode.INVALID_REQUEST and error.problem.field == field_name


def test_request_storage_preserves_wire_fields_but_elides_only_identity_defaults():
    from depose.domain import Sha256, json_bytes

    plain = Request.over({"source.location": "/example/audio.wav"})
    def document(request, *, identity=False):
        try:
            return request.identity_document() if identity else request.document()
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            pytest.fail(f"Valid request lost its wire document: {error}")

    ordinary = document(plain)
    assert ordinary["output"].get("retention") == "evidence"
    assert "caller_tag" in ordinary["output"] and ordinary["output"]["caller_tag"] is None
    assert ordinary["layers"] == {}
    assert "dictionary_terms" not in ordinary["hints"] and "fixture_sha256" not in ordinary["routing"]
    canonical = document(plain, identity=True)
    assert canonical["output"].keys() == ordinary["output"].keys() - {"retention", "caller_tag"}
    assert "layers" not in canonical and "readings" not in canonical
    assert "setup_order" not in canonical["routing"]
    assert "observations" not in canonical["source"]
    assert Request.from_stored(plain.stored()).document() == ordinary

    pin = "openai:gpt-transcribe"
    digest = "ab" * 32
    qualified = plain.with_values({"output.retention": "none", "output.caller_tag": "tray",
                                   "layers": {"text": f"require@{pin}", "language": "prefer"},
                                   "routing.fixture_sha256": digest, "hints.dictionary_terms": {pin: ["Johann"]}})
    current = document(qualified, identity=True)
    assert current["output"].get("retention") == "none" and current["output"].get("caller_tag") == "tray"
    assert current["layers"] == {"text": {"mode": "require", "route": pin}, "language": {"mode": "prefer"}}
    assert current["routing"].get("fixture_sha256") == digest
    assert current["hints"].get("dictionary_terms") == {pin: ["Johann"]}
    assert qualified.digest() == Sha256.of(json_bytes(current)) != plain.digest()
    assert Request.from_stored(qualified.stored()).document() == qualified.document()


def test_checkpoint_translation_validates_frozen_policy_and_preserves_requested_features():
    from depose import legacy_request
    from depose.request import REGION_ENGINES

    defaults = Request.over({})
    saved = {"source": "/example/checkpoint.wav", "info_json": None,
             "offline": False, "prefer": "local", "fallback": True,
             "max_cost_usd": .20, "price_max_age_days": 90, "gpu_memory_margin_mb": 256,
             "engine": "openai", "model": "gpt-transcribe", "preset": None,
             "cloud_text_frozen": True,
             "cloud_text": {"mai_diarization": False, "regroup_max_gap_seconds": .2,
                            "regroup_max_fragment_seconds": .5},
             "features": {"speakers": {"mode": "prefer", "max_speakers": 3}}}
    saved["policy_sources"] = {key: {"value": saved[key]} for key in
                               ("prefer", "fallback", "max_cost_usd", "gpu_memory_margin_mb")}
    saved["region_policy_sources"] = {family: {
        field.rsplit(".", 1)[-1]: {"source": "default", "value": defaults[field]}
        for field in TABLE if field.startswith(f"regions.{family}.")} for family in REGION_ENGINES}

    def translated(document):
        try:
            return legacy_request.translate(document)
        except (AttributeError, KeyError, TypeError, ValueError, ProviderFailure) as error:
            pytest.fail(f"Qualified checkpoint request was refused: {error}")

    def refused(changes, message):
        with pytest.raises((KeyError, TypeError, ValueError, ProviderFailure)) as error:
            legacy_request.translate({**saved, **changes})
        assert type(error.value) is ValueError and message in str(error.value)

    result = translated({**saved, "cloud_text_legacy": True})
    assert (result["features.speakers"], result["features.max_speakers"]) == ("prefer", 3)
    assert result["routing.model"] == "openai:gpt-transcribe" and result["cloud.mai_diarization"] is False
    diarized = {**saved["cloud_text"], "mai_diarization": True}
    assert translated({**saved, "cloud_text": diarized})["cloud.mai_diarization"] is True
    for absent in (None, {}):
        result = translated({**saved, "features": absent})
        assert result["features.speakers"] == "off"
    refused({"cloud_text": diarized, "cloud_text_legacy": True}, "disagrees with its legacy mode")
    for values in ({"cloud_text_frozen": False},
                   {"cloud_text": {**saved["cloud_text"], "extra": 0}},
                   *({"cloud_text": {key: value for key, value in saved["cloud_text"].items() if key != absent}}
                     for absent in saved["cloud_text"])):
        refused(values, "Checkpoint cloud text policy is incomplete")


def test_field_accept_refuses_untyped_diarization_and_unknown_timing_choice():
    assert TABLE["cloud.mai_diarization"].accept(False) is False
    assert TABLE["features.timestamps"].accept("word") == "word"
    for name, value in (("cloud.mai_diarization", 1), ("cloud.mai_diarization", "true"),
                        ("features.timestamps", "imagined-boundaries"), ("cloud.price_max_age_days", 1.5),
                        ("cloud.price_max_age_days", -1), ("cloud.max_cost_usd", -1),
                        ("cloud.max_cost_usd", True), ("cloud.max_cost_usd", float("inf"))):
        with pytest.raises(ProviderFailure) as error:
            TABLE[name].accept(value)
        assert error.value.problem.field == name and error.value.problem.code is ErrorCode.INVALID_REQUEST


def test_run_command_warns_and_finishes_progress_only_for_human_output(monkeypatch):
    from contextlib import redirect_stderr, redirect_stdout

    from depose import progress

    events = []

    class Progress:
        def __init__(self, stream):
            self.stream = stream
            events.append("progress")

        def finish(self):
            events.append("finish")

    def warn(request):
        assert request["hints.languages"] == ("en",)
        events.append("warn")

    def execute(request, *, audio, progress):
        assert request["source.location"] == "/example/synthetic.wav"
        assert audio is None
        assert (progress is not None) == bool(events)
        events.append("execute")
        return "synthetic outcome"

    def outcome(operation, value):
        assert operation == "run" and value == "synthetic outcome"
        return Result("run", "succeeded", text="Synthetic transcript.")

    monkeypatch.setattr(progress, "Progress", Progress)
    monkeypatch.setattr(commands, "warn_explicit_language_hints", warn)
    monkeypatch.setattr(engine, "execute", execute)
    monkeypatch.setattr(engine, "result", outcome)
    for structured, expected in ((False, ["progress", "warn", "execute", "finish"]), (True, ["execute"])):
        events.clear()
        argv = ["/example/synthetic.wav", "--language", "en", *(["--json"] if structured else [])]
        with redirect_stdout(io.StringIO()) as stdout, redirect_stderr(io.StringIO()) as stderr:
            try:
                returned = commands.run_command(argv)
            except AttributeError as error:
                pytest.fail(f"A valid command output mode lost its progress lifecycle: {error}")
        assert returned == 0 and events == expected
        assert "Synthetic transcript." in stdout.getvalue()
        if structured:
            assert json.loads(stdout.getvalue())["status"] == "succeeded"
            assert stderr.getvalue() == ""
