import json

from ai_transcribe import cli


def test_model_list_preserves_inventory_for_dry_run(capsys):
    assert cli.main(["model", "list", "--limit", "1", "--json"]) == 0
    current = json.loads(capsys.readouterr().out)
    assert current.pop("operation") == "model list"
    assert cli.main(["provider", "list", "--limit", "1", "--json"]) == 0
    legacy = json.loads(capsys.readouterr().out)
    assert legacy.pop("operation") == "provider list"
    assert current == legacy
    assert current["schema"] == "ai-transcribe-provider/1"
    assert current["counts"]["returned"] == 1
    data = current["data"]
    assert data["next_cursor"]
    assert data["routes"][0]["checks"]

    assert cli.main(["model", "list", "--limit", "1"]) == 0
    human = capsys.readouterr()
    assert data["routes"][0]["id"] in human.out
    assert data["next_cursor"] in human.out
    assert not human.err


def test_model_list_rejects_malformed_duration(capsys):
    assert cli.main(["model", "list", "--json", "--duration-seconds", "nan"]) == 2
    result = json.loads(capsys.readouterr().out)
    assert result["problems"][0]["code"] == "invalid-request"


def test_model_compare_and_show_share_catalog_features(capsys):
    assert cli.main(["model", "compare", "--json"]) == 0
    comparison = json.loads(capsys.readouterr().out)
    route = next(iter(comparison["features"]))
    assert cli.main(["model", "show", route, "--json"]) == 0
    detail = json.loads(capsys.readouterr().out)
    assert detail["routes"] == {route: comparison["features"][route]}
    assert cli.main(["model", "show", route]) == 0
    assert route in capsys.readouterr().out
    assert cli.main(["model", "show", "invalid-route", "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["problems"][0]["code"] == "invalid-request"
