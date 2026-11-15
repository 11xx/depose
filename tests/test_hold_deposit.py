import pytest
from ai_transcribe.domain import Processing
from support.hold_deposit import HoldCLI
from support.hold_deposit import transcribe


@pytest.mark.landing_cases("schema", "ok", "locator", "corrupt", "duplicate-json", "conflict")
@pytest.mark.parametrize("kind", ["schema", "ok", "issues", "holdings", "locator", "corrupt", "duplicate-json", "conflict"])
def test_fresh_verification_and_receipt_json_are_required(context, tmp_path, kind):
    cli = HoldCLI(tmp_path / "hold")
    def changed(value):
        if kind in ("schema", "ok", "issues", "holdings"):
            value[kind] = {"schema": "other", "ok": False, "issues": [{"code": "missing"}], "holdings": []}[kind]
        if kind in ("ok", "issues"):
            value["holdings"][0]["availability"] = "corrupt"
        elif kind == "locator":
            value["holdings"][0]["locator"] = "example/different.webm"
        return value
    cli.change_verification = changed
    cli.corrupt_bytes = kind == "corrupt"
    cli.duplicate_json = kind == "duplicate-json"
    cli.exit = ("deposit", 5) if kind == "conflict" else None
    result = transcribe(context, cli=cli, custody=cli.config, retain_source=True)
    assert result.status.processing is Processing.SUCCEEDED
    assert result.data["source_custody"]["disposition"] == "retained-locally"
    assert result.data["source_custody"]["hold_state"] == "indeterminate"
