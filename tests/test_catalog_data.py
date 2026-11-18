"""A catalog data file is read into typed rows, and one that does not hold together is refused."""
from dataclasses import replace
from decimal import Decimal

import pytest

from ai_transcribe.catalog.data import parse
from ai_transcribe.domain import ErrorCode
from ai_transcribe.provider import ProviderQuery
from ai_transcribe.resolution import first_refusal
from support.resolution import plan

DOCUMENT = '''
snapshot_date = "2026-03-02"
use_cases = ["notes"]

[media.plain]
copy_codecs = ["flac"]
max_chunk_bytes = 1000
safe_codec = "flac"
safe_extension = "flac"
safe_segment_format = "flac"
safe_codec_args = ["-c:a", "flac"]
safe_bytes_per_second = 10

[claims.relay.seed]
status = "documented"
statement = "An invented statement."
sources = ["https://example.invalid/features"]
observed_on = "2026-03-01"

[[cloud]]
backend = "openrouter"
model = "example/hourly"
label = "Example Hourly"
note = "An invented route."
media = "plain"
use_cases = { notes = 1 }
claims = ["relay"]

[cloud.price]
description = "invented"
usd = 0.36
per = "hour"
observed_on = "2026-03-01"
sources = ["https://example.invalid/prices"]

[cloud.price.promotion]
usd = 0.00003
per = "second"
last_day = "2026-04-30"
observed_on = "2026-03-02"
sources = ["https://example.invalid/launch"]

[[cloud]]
backend = "openrouter"
model = "example/outside"
label = "Example Outside"
note = "An invented route."
media = "plain"

[cloud.price]
description = "invented"
usd = 0.004
per = "minute"
observed_on = "2026-03-01"
sources = ["https://example.invalid/prices"]

[presets.only]
summary = "Invented."
routes = ["openrouter:example/hourly"]

[special]
timestamps = "openrouter:example/hourly"

[[local]]
model = "example-local"
label = "Example Local"
engine = "faster-whisper"
segment_timing = "native"
word_timing = "native"
languages = ["en"]
auto_select = true

[[local.gpu_memory]]
compute_type = "float16"
peak_mb = 100
provenance = "estimated"
basis = "Invented."

[[unclassified_local_memory]]
compute_type = "float16"
peak_mb = 200
provenance = "estimated"
basis = "Invented."

[aligner]
model = "example-align"
reference_seconds = 10.0
variable_memory_mb = 40

[aligner.memory]
compute_type = "bfloat16"
peak_mb = 100
provenance = "measured"
basis = "Invented."
'''


def test_a_data_file_becomes_rows_priced_per_1000_minutes_in_the_unit_its_source_quotes():
    catalog = parse(DOCUMENT)
    hourly, = catalog.presets["only"].candidates
    assert catalog.special == {"timestamps": hourly} and [row.model for row in catalog.listed] == ["example/outside"]
    assert (hourly.usd_per_1000min, hourly.price_observed_on) == (6.0, "2026-03-01")
    assert (hourly.promotion.usd_per_1000min, hourly.promotion.last_day) == (1.8, "2026-04-30")
    assert catalog.listed[0].usd_per_1000min == 4.0 and catalog.listed[0].promotion is None
    assert hourly.features["seed"].documented.sources == ("https://example.invalid/features",)
    assert catalog.local[0].gpu_memory[0].peak_mb == 100 and catalog.aligner.memory.peak_mb == 100


def test_listed_rate_cannot_round_below_a_callers_ceiling(policy, monkeypatch):
    from ai_transcribe import catalog

    document = DOCUMENT.replace("usd = 0.004\nper = \"minute\"", "usd = 0.000010000004\nper = \"second\"")
    row, = parse(document).listed
    monkeypatch.setattr(catalog, "cloud_candidates", lambda: (row,))
    route, hour = f"{row.backend}:{row.model}", ProviderQuery(3600)
    policy = replace(policy, as_of="2026-03-02").with_overrides(prefer="cloud", max_cost_usd=0.036)
    _, resolved = plan(policy, route=route, query=hour)
    assert not resolved.routes
    refused_route, problem = first_refusal(resolved)
    assert refused_route == route and problem.code is ErrorCode.COST_CEILING_EXCEEDED
    _, resolved = plan(policy.with_overrides(max_cost_usd=0.037), route=route, query=hour)
    assert Decimal(str(resolved.routes[0].route.cost.estimated_usd)) >= Decimal("0.0360000144")


@pytest.mark.parametrize("source_rate", ["1e-400", "0.0000100000000000000000000000001"])
def test_positive_source_rates_round_up_from_the_exact_toml_decimal(source_rate):
    row, = parse(DOCUMENT.replace("usd = 0.004", f"usd = {source_rate}")).listed
    assert row.usd_per_1000min == (0.000001 if source_rate == "1e-400" else 0.010001)


@pytest.mark.parametrize("was,becomes,refusal", [
    ('routes = ["openrouter:example/hourly"]', 'routes = ["openrouter:example/absent"]', "not a cloud row"),
    ('timestamps = "openrouter:example/hourly"', 'timestamps = "openai:example/hourly"', "not a cloud row"),
    ('model = "example/outside"', 'model = "example/hourly"', "declared twice"),
    ('use_cases = { notes = 1 }', 'use_cases = { minutes = 1 }', "does not declare"),
    ('claims = ["relay"]', 'claims = ["absent"]', "not defined"),
    ('last_day = "2026-04-30"\n', '', "needs `last_day`"),
    ('sources = ["https://example.invalid/launch"]\n', '', "needs `sources`"),
    ('sources = ["https://example.invalid/launch"]', 'sources = []', "cites"),
    ('usd = 0.00003\nper = "second"', 'usd = 0.5\nper = "hour"', "undercuts"),
    ('sources = ["https://example.invalid/prices"]\n\n[cloud.price.promotion]', '\n[cloud.price.promotion]', "cites"),
    ('per = "minute"', 'per = "fortnight"', "per one of"),
    ("usd = 0.004", "usd = 0", "positive"),
    ("usd = 0.004", "usd = -1", "positive"),
    ("usd = 0.004", "usd = inf", "finite"),
    ('label = "Example Outside"', 'label = "Example Outside"\nprice_usd = 3', "unknown keys"),
])
def test_a_data_file_that_does_not_hold_together_is_refused(was, becomes, refusal):
    assert DOCUMENT.count(was) == 1
    with pytest.raises(ValueError, match=refusal):
        parse(DOCUMENT.replace(was, becomes))
