"""What must hold of every row of the shipped catalog, whatever its rows are."""
import ast
import json
import re
from dataclasses import replace
from datetime import date
from types import SimpleNamespace

import pytest

import support
from ai_transcribe import catalog
from ai_transcribe.adapters.cloud import cloud_adapter
from ai_transcribe.adapters.contract import AudioPayload
from ai_transcribe.adapters.openrouter_timing import wire_contract
from ai_transcribe.catalog import data, presets
from ai_transcribe.catalog.features import support_matrix
from ai_transcribe.cloud import _multipart
from ai_transcribe.cloud_timing import normalize, structured_request
from ai_transcribe.domain import Sha256
from ai_transcribe.provider import ProviderPolicy
from ai_transcribe.setups import resolve
from support.project import fixture

pytestmark = pytest.mark.production_catalog


def declared_rows():
    """Every cloud row as declared, before `cloud_candidates` folds rows that share an id."""
    return (*presets.CATALOG_CANDIDATES, *presets.SPECIAL_CANDIDATES.values(),
            *(row for preset in presets.PRESETS.values() for row in preset.candidates))


def test_the_shipped_catalog_is_the_one_under_test():
    assert catalog.PRESETS is presets.PRESETS
    assert not any(row.model.startswith("example") for row in catalog.cloud_candidates())


def test_the_code_that_reads_the_catalog_names_no_model_the_data_file_defines():
    code = {path.name: path.read_text() for path in data.SHIPPED.parent.glob("*.py")}
    models = {row.model for row in catalog.cloud_candidates()} | {row.model for row in catalog.LOCAL_CANDIDATES}
    models.add(catalog.ALIGNER_MODEL)
    assert models and code
    assert not sorted((name, model) for name, text in code.items() for model in models if model in text)
    family_prefixes = {model.split("/")[0] + "/" for model in models if "/" in model}

    def constant_string(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            left, right = constant_string(node.left), constant_string(node.right)
            if left is not None and right is not None:
                return left + right
        return None

    assert not sorted((name, value) for name, source in code.items() for node in ast.walk(ast.parse(source))
                      if (value := constant_string(node)) in models | family_prefixes)


def test_a_duration_estimate_uses_the_date_of_the_billing_observation_it_cites():
    for row in catalog.cloud_candidates():
        for billed_on in re.findall(r"\bbilled on (\d{4}-\d{2}-\d{2})\b", row.price):
            assert row.price_observed_on == billed_on, (row.model, row.price)


def test_the_support_matrix_and_the_default_requests_are_the_retained_ones():
    features = support.FIXTURES / "features"
    statuses = {route: {name: support["status"] for name, support in row.items()}
                for route, row in support_matrix().items()}
    retained = json.loads((features / "support-matrix.json").read_bytes())
    assert statuses == {route: retained[route] for route in statuses}
    requests = {}
    for row in catalog.cloud_candidates():
        kind = "diarized" if row.capabilities.diarization else "verbose_word" if row.capabilities.timestamps else "json"
        route = f"{row.backend}:{row.model}"
        if row.backend == "openrouter":
            requests[route] = structured_request(row)
        elif row.backend == "openai":
            requests[route] = {"kind": kind,
                               "sha256": str(Sha256.of(_multipart(row.model, kind, b"fixture-audio", "ogg").body))}
        else:
            options = SimpleNamespace(policy=ProviderPolicy(resolve()), speakers=None, languages=(), keywords=())
            wire = cloud_adapter(row.backend).request(row, AudioPayload(b"fixture-audio", "ogg"), options)
            requests[route] = {"kind": "multipart", "sha256": str(Sha256.of(wire.body))}
    retained = json.loads((features / "default-requests.json").read_bytes())
    assert requests == {route: retained[route] for route in requests}


def test_every_priced_row_has_a_dated_price_and_its_sources():
    snapshot = date.fromisoformat(catalog.catalog_snapshot()["date"])
    for row in catalog.cloud_candidates():
        route = f"{row.backend}:{row.model}"
        assert date.fromisoformat(row.price_observed_on) <= snapshot, route
        assert row.price, route
        if row.usd_per_1000min is None:
            assert row.promotion is None, route
            continue
        assert row.usd_per_1000min > 0, route
        assert row.price_sources and all(source.startswith("https://") for source in row.price_sources), route


def test_every_promotion_has_a_last_day_its_sources_and_a_rate_below_the_standard_one():
    snapshot = date.fromisoformat(catalog.catalog_snapshot()["date"])
    for row in catalog.cloud_candidates():
        promotion = row.promotion
        if promotion is None:
            continue
        route = f"{row.backend}:{row.model}"
        assert date.fromisoformat(promotion.observed_on) <= snapshot, route
        assert date.fromisoformat(promotion.observed_on) <= date.fromisoformat(promotion.last_day), route
        assert promotion.sources and all(source.startswith("https://") for source in promotion.sources), route
        assert 0 <= promotion.usd_per_1000min < row.usd_per_1000min, route


def test_route_ids_are_unique():
    rows = {}
    for row in declared_rows():
        assert rows.setdefault((row.backend, row.model), row) is row, f"{row.backend}:{row.model} is declared twice"
    assert len(catalog.cloud_candidates()) == len(rows)
    local = [(row.engine, row.model) for row in catalog.LOCAL_CANDIDATES]
    assert len(local) == len(set(local))


def test_every_preset_and_designation_names_a_row_that_exists():
    routes = {f"{row.backend}:{row.model}": row for row in catalog.cloud_candidates()}
    for name, preset in catalog.PRESETS.items():
        assert preset.name == name and preset.candidates
        models = [row.model for row in preset.candidates]
        assert len(models) == len(set(models)), name
        assert all(row.usd_per_1000min is not None for row in preset.candidates), name
    assert set(catalog.use_case_routes()) == set(presets.USE_CASES)
    assert set(catalog.use_case_routes().values()) <= set(routes)
    assert set(presets.USE_CASE_ALIASES.values()) <= set(presets.USE_CASES)
    assert presets.SPECIAL_CANDIDATES["timestamps"].supports_timing("word")
    assert all(presets.builtin_candidate(row.model) is not None for row in routes.values())


def test_the_retained_rosters_record_each_public_listing():
    """The dated listings preserve route membership across the captured observations."""
    rosters = sorted((json.loads(path.read_text()) for path in (support.FIXTURES / "cloud").glob("openrouter-roster-*.json")),
                     key=lambda roster: roster["observed_on"])
    assert rosters
    for earlier, later in zip(rosters, rosters[1:]):
        assert set(earlier["models"]) <= set(later["models"])
    for roster in rosters:
        date.fromisoformat(roster["observed_on"])
        Sha256.parse(roster["source_sha256"])
        assert len(roster["models"]) == len(set(roster["models"]))


def test_every_retained_qualification_fixture_still_matches_its_row():
    qualified = [row for row in catalog.cloud_candidates() if row.structured_timing]
    assert qualified
    for row in qualified:
        qualification = row.structured_timing
        retained = (support.REPOSITORY / qualification.fixture).read_bytes()
        assert qualification.fixture_sha256 == str(Sha256.of(retained)), row.model
        live = json.loads(retained)
        assert live["http_status"] == 200 and live["observed_on"] == qualification.observed_on
        assert live["requested_model"] == qualification.requested_model == row.model
        if "request_fields" in live:
            assert tuple(live["request_fields"]["timestamp_granularities"]) == qualification.granularities
        else:
            assert live["requested_provider"] == qualification.requested_provider
            assert tuple(live["granularities"]) == qualification.granularities
    for row in catalog.cloud_candidates():
        attempt = row.timing_qualification_attempt
        if attempt:
            assert attempt["fixture_sha256"] == str(Sha256.of((support.REPOSITORY / attempt["fixture"]).read_bytes()))


def test_every_timing_qualification_matches_the_options_its_route_forwards():
    # Rejects a catalog qualification whose route forwards another shape, which could never accept timing.
    from ai_transcribe.cloud_timing import provider_options

    qualified_rows = [row for row in catalog.cloud_candidates() if row.structured_timing]
    assert qualified_rows
    for row in qualified_rows:
        assert provider_options(row) == dict(row.structured_timing.provider_options), row.model


def test_every_retained_qualification_response_is_accepted_as_the_timing_its_row_claims():
    for row in (row for row in catalog.cloud_candidates() if row.structured_timing):
        qualification = row.structured_timing
        live = json.loads((support.REPOSITORY / qualification.fixture).read_bytes())
        assert live["generation"]["model"] == qualification.reported_model, row.model
        assert live["generation"]["provider_name"] == qualification.reported_provider, row.model
        plan, _ = fixture()
        chunk = replace(plan.chunks[0], input_end=live["audio_seconds"], core_end=live["audio_seconds"])
        identity = {"model": qualification.reported_model, "provider": qualification.reported_provider}
        request = live.get("request_fields")
        native, timing = normalize(row, live["response"], chunk, identity=identity,
                                   contract=wire_contract(request) if request else None)
        assert timing.status == "accepted" and native, row.model
        assert bool(native[0]["words"]) == ("word" in qualification.granularities), row.model


def test_every_feature_qualification_matches_its_retained_request():
    for row in catalog.cloud_candidates():
        for feature in row.features.values():
            assert feature.transport == row.backend
            for qualification in feature.qualifications:
                retained = (support.REPOSITORY / qualification.fixture).read_bytes()
                assert str(Sha256.of(retained)) == qualification.fixture_sha256, row.model
                value = json.loads(retained)
                request = value.get("request_fields", value.get("request", {}))
                options = value.get("provider_options", request.get("provider", {}).get("options", {}))
                controls = {key: val for key, val in value.get("request_fields", {}).items()
                            if key not in ("provider", "response_format", "timestamp_granularities")}
                assert controls == qualification.top_level
                if "request_fields" in value:
                    assert request.get("response_format") == qualification.response_format
                    assert tuple(request.get("timestamp_granularities", ())) == qualification.granularities
                assert options == qualification.provider_options, row.model
                assert qualification.matches(
                    transport=row.backend, model=qualification.reported_model, provider=qualification.reported_provider,
                    options=options, top_level=controls, response_format=qualification.response_format,
                    granularities=qualification.granularities), row.model
            if feature.documented:
                assert all(source.startswith("https://") for source in feature.documented.sources), row.model
                date.fromisoformat(feature.documented.observed_on)


def test_every_row_declares_a_usable_media_policy_and_local_rows_stay_free():
    for row in catalog.cloud_candidates():
        policy = row.media_policy
        assert policy.max_chunk_bytes > 0 and policy.max_safe_chunk_seconds > 0, row.model
        assert policy.safe_codec in policy.copy_codecs, row.model
    preset_rows = {id(row) for preset in presets.PRESETS.values() for row in preset.candidates}
    for row in presets.CATALOG_CANDIDATES:
        assert id(row) not in preset_rows and presets.builtin_candidate(row.model) is row, row.model
    for row in catalog.LOCAL_CANDIDATES:
        assert row.backend == "local" and row.usd_per_minute == 0 and row.gpu_memory, row.model
