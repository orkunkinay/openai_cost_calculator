"""Caller-supplied rates (``rate_overrides``): account-specific, negotiated or unverified prices.

Provider-independent: a stable provider (OpenAI) and an experimental one with an unpriced
dimension (Ofox) go through the same mechanism.
"""

import json
from decimal import Decimal as D

import pytest

from openai_cost_calculator import (
    PricingError,
    ProviderNotEnabledError,
    UnpricedUsageError,
    calculate_cost,
    disable_experimental_provider,
    enable_experimental_provider,
    estimate_response_cost,
)
from openai_cost_calculator.cli import main

OFOX_FLASH = "ofox/deepseek-v4.1-flash"


@pytest.fixture
def ofox_enabled():
    enable_experimental_provider("ofox")
    yield
    disable_experimental_provider("ofox")


def test_without_overrides_costs_are_unchanged():
    cost = calculate_cost("openai", "gpt-4o-mini", input_tokens=1_000_000, output_tokens=1_000_000)
    assert cost.total == D("0.75")
    assert cost.rate_overrides == {} and cost.rate_source is None
    assert {item.rate_origin for item in cost.items} == {"catalog"}


def test_override_replaces_a_catalog_rate_and_records_provenance():
    cost = calculate_cost(
        "openai",
        "gpt-4o-mini",
        input_tokens=1_000_000,
        output_tokens=1_000_000,
        rate_overrides={"input": "0.10"},
        rate_source="enterprise agreement 2026-12",
    )
    assert cost.total == D("0.70")  # 0.10 + 0.60
    origins = {item.dimension: item.rate_origin for item in cost.items}
    assert origins == {"input": "override", "output": "catalog"}
    assert cost.rate_overrides == {"input": D("0.10")}
    assert cost.rate_source == "enterprise agreement 2026-12"
    assert "input priced at 0.1 per 1M tokens from enterprise agreement 2026-12 (catalog rate 0.15)" in cost.assumptions
    assert cost.source_url  # the remaining rates still name the catalog source


def test_an_overridden_rate_feeds_dimensions_that_fall_back_to_it():
    # gpt-4o-mini has no cache-write rate, so cache writes fall back to the input rate.
    cost = calculate_cost("openai", "gpt-4o-mini", cache_write_tokens=1_000_000, rate_overrides={"input": "0.10"})
    (item,) = cost.items
    assert (item.rate_dimension, item.unit_price, item.rate_origin) == ("input", D("0.10"), "override")


def test_override_prices_an_unpriced_dimension(ofox_enabled):
    with pytest.raises(UnpricedUsageError):
        calculate_cost("ofox", OFOX_FLASH, input_tokens=2_000, cached_input_tokens=8_000, output_tokens=1_000)
    cost = calculate_cost(
        "ofox",
        OFOX_FLASH,
        input_tokens=2_000,
        cached_input_tokens=8_000,
        output_tokens=1_000,
        rate_overrides={"cached_input": D("0.0024")},
    )
    assert cost.total == D("0.00072") + D("8000") * D("0.0024") / D("1000000")
    assert any("(catalog rate unverified)" in a for a in cost.assumptions)
    assert cost.rate_source == "caller-supplied"
    # The override applies to that call only: the catalog still treats the rate as unknown.
    with pytest.raises(UnpricedUsageError):
        calculate_cost("ofox", OFOX_FLASH, input_tokens=2_000, cached_input_tokens=8_000, output_tokens=1_000)


def test_zero_is_a_valid_override_and_is_recorded_not_assumed(ofox_enabled):
    cost = calculate_cost(
        "ofox", OFOX_FLASH, cached_input_tokens=8_000, output_tokens=1_000, rate_overrides={"cached_input": 0}
    )
    assert cost.total == D("0.00048")
    assert cost.rate_overrides == {"cached_input": D("0")}


def test_overrides_do_not_bypass_the_experimental_opt_in():
    disable_experimental_provider("ofox")
    with pytest.raises(ProviderNotEnabledError):
        calculate_cost("ofox", OFOX_FLASH, input_tokens=1, rate_overrides={"input": "0.12"})


def test_estimate_response_cost_passes_overrides_through(ofox_enabled):
    response = {
        "model": OFOX_FLASH,
        "usage": {
            "prompt_tokens": 10_000,
            "completion_tokens": 1_000,
            "prompt_tokens_details": {"cached_tokens": 8_000},
        },
    }
    cost = estimate_response_cost(response, provider="ofox", rate_overrides={"cached_input": "0.0024"})
    assert cost.total == D("0.0007392")


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"cache_reads": "0.1"}, "unknown dimension 'cache_reads'"),
        ({"input": 0.1}, "not float"),
        ({"input": True}, "not bool"),
        ({"input": "-0.1"}, "non-negative finite"),
        ({"input": "NaN"}, "non-negative finite"),
        ({"input": "Infinity"}, "non-negative finite"),
        ({"input": "cheap"}, "is not a number"),
    ],
)
def test_invalid_overrides_are_rejected(overrides, message):
    with pytest.raises(PricingError, match=message):
        calculate_cost("openai", "gpt-4o-mini", input_tokens=1, rate_overrides=overrides)


def test_rate_source_without_overrides_is_rejected():
    with pytest.raises(PricingError, match="rate_source describes rate_overrides"):
        calculate_cost("openai", "gpt-4o-mini", input_tokens=1, rate_source="my account")


def test_cli_rate_flags(capsys):
    args = ["pricing", "cost", "openai", "gpt-4o-mini", "--input", "1000000", "--rate", "input=0.10"]
    assert main([*args, "--rate-source", "my account", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["total_usd"] == "0.1"
    assert out["rate_overrides"] == {"input": "0.1"} and out["rate_source"] == "my account"

    assert main(args) == 0
    assert "[your rate]" in capsys.readouterr().out

    assert main(["pricing", "cost", "openai", "gpt-4o-mini", "--input", "1", "--rate", "input"]) == 2
    assert "DIMENSION=USD" in capsys.readouterr().err
