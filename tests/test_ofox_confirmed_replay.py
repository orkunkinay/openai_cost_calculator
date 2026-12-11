"""Ofox's confirmed 2026-12-11 Flash replay, reproduced with the library.

The rates are *historical and route-specific*: Ofox confirmed what the production Hosted
route showed on 2026-12-11 for ``ofox/deepseek-v4.1-flash``. Ofox bills at the rate shown
in the account at call time, so the catalog keeps the cache-read rate unpriced and the
replay is priced with ``rate_overrides``, exactly as a caller would supply their own
account's rates.
"""

import json
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pytest

from openai_cost_calculator import (
    UnpricedUsageError,
    calculate_cost,
    disable_experimental_provider,
    enable_experimental_provider,
    estimate_response_cost,
)
from openai_cost_calculator.catalog import bundled_catalog

FIXTURES = Path(__file__).parent / "fixtures" / "ofox"
CONFIRMED = json.loads((FIXTURES / "flash_confirmed_replay_2026-12-11.json").read_text())
LEDGER = json.loads((FIXTURES / CONFIRMED["ledger_fixture"]).read_text())
REQUESTS = {r["name"]: r for r in LEDGER["requests"]}
RATES = {k: Decimal(v) for k, v in CONFIRMED["rates_usd_per_million"].items()}
SOURCE = f"Ofox-confirmed rates for {CONFIRMED['route']} on {CONFIRMED['date']}"
AT = date.fromisoformat(CONFIRMED["date"])


@pytest.fixture(autouse=True)
def ofox_enabled():
    enable_experimental_provider("ofox")
    yield
    disable_experimental_provider("ofox")


def _display(value: Decimal) -> Decimal:
    return value.quantize(Decimal(1).scaleb(-LEDGER["activity_display_decimals"]), rounding=ROUND_HALF_UP)


@pytest.mark.parametrize("name", ["first", "retry"])
def test_independent_arithmetic_matches_the_expected_totals(name):
    """Integer micro-dollar arithmetic, without the library."""
    row = REQUESTS[name]["activity"]
    micro = (
        row["uncached_input"] * RATES["input"]
        + row["cache_read"] * RATES["cached_input"]
        + row["output"] * RATES["output"]
    )
    total = micro / Decimal(1_000_000)
    assert total == Decimal(CONFIRMED["expected"][name]["unrounded_usd"])
    assert _display(total) == Decimal(row["actual_usd"]) == Decimal(CONFIRMED["expected"][name]["activity_usd"])


@pytest.mark.parametrize("name", ["first", "retry"])
def test_library_reproduces_the_replay_from_token_counts(name):
    row = REQUESTS[name]["activity"]
    cost = calculate_cost(
        "ofox",
        CONFIRMED["route"],
        input_tokens=row["uncached_input"],
        cached_input_tokens=row["cache_read"],
        output_tokens=row["output"],
        at=AT,
        rate_overrides=RATES,
        rate_source=SOURCE,
    )
    assert cost.total == Decimal(CONFIRMED["expected"][name]["unrounded_usd"])
    assert cost.rounded(LEDGER["activity_display_decimals"]) == Decimal(row["actual_usd"])
    assert cost.rate_source == SOURCE and {i.rate_origin for i in cost.items} == {"override"}


@pytest.mark.parametrize("name", ["first", "retry"])
def test_library_reproduces_the_replay_from_the_raw_response(name):
    """Through the usage extractor: cached tokens split out of prompt_tokens, reasoning billed as output."""
    request = REQUESTS[name]
    cost = estimate_response_cost(request["response"], provider="ofox", at=AT, rate_overrides=RATES, rate_source=SOURCE)
    assert cost.resolved_model == request["returned_model"]
    assert cost.total == Decimal(CONFIRMED["expected"][name]["unrounded_usd"])
    quantities = {i.dimension: i.quantity for i in cost.items}
    assert quantities.get("input", 0) == request["activity"]["uncached_input"]
    assert quantities.get("cached_input", 0) == request["activity"]["cache_read"]
    assert quantities.get("output", 0) + quantities.get("reasoning", 0) == request["activity"]["output"]


def test_current_catalog_plus_the_confirmed_cache_rate_gives_the_same_total():
    """The catalog's uncached rates equal the confirmed ones today; only the cache rate is supplied."""
    row = REQUESTS["retry"]["activity"]
    cost = calculate_cost(
        "ofox",
        CONFIRMED["route"],
        input_tokens=row["uncached_input"],
        cached_input_tokens=row["cache_read"],
        output_tokens=row["output"],
        at=AT,
        rate_overrides={"cached_input": RATES["cached_input"]},
        rate_source=SOURCE,
    )
    assert cost.total == Decimal("0.0010054416")
    assert {i.dimension: i.rate_origin for i in cost.items} == {
        "input": "catalog",
        "cached_input": "override",
        "output": "catalog",
    }


def test_without_a_supplied_rate_the_cached_replay_still_has_no_total():
    """One confirmed historical replay does not make the cache rate a catalog price."""
    row = REQUESTS["retry"]["activity"]
    with pytest.raises(UnpricedUsageError) as caught:
        calculate_cost(
            "ofox",
            CONFIRMED["route"],
            input_tokens=row["uncached_input"],
            cached_input_tokens=row["cache_read"],
            output_tokens=row["output"],
            at=AT,
        )
    assert caught.value.known_subtotal == Decimal("0.00100452")
    assert caught.value.unpriced == {"cached_input": 384}


def test_the_confirmed_cache_rate_is_not_applied_to_any_catalog_model():
    for model in bundled_catalog().get("ofox").models:
        for price_set in model.prices:
            assert "cached_input" in price_set.unpriced, model.id
            assert "cached_input" not in price_set.rates, model.id


def test_fixture_is_dated_route_specific_and_matches_the_ledger():
    assert CONFIRMED["route"] == "ofox/deepseek-v4.1-flash" and CONFIRMED["date"] == "2026-12-11"
    assert "not applied to the catalog" in CONFIRMED["_about"]
    for name, expected in CONFIRMED["expected"].items():
        assert REQUESTS[name]["activity"]["actual_usd"] == expected["activity_usd"]
        assert REQUESTS[name]["returned_model"] == CONFIRMED["route"]
