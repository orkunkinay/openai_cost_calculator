"""Ofox Hosted: deterministic regression tests for the bundled catalog.

Rates (https://ofox.ai/hosted and https://ofox.ai/llms-full.txt, 2026-12-11;
confirmed by Ofox for ofox/deepseek-v4.1-flash): uncached input $0.12 and
output $0.48 per 1M tokens.  Cache-read and cache-write rates are unverified,
so they are *unpriced*: a request with cached tokens has no total.

Test A and Test B are the cases supplied with the integration request.
"""

from __future__ import annotations

import json
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

import openai_cost_calculator as occ
from openai_cost_calculator.api import (
    calculate_cost,
    compare_costs,
    estimate_response_cost,
    get_model_pricing,
    list_models,
    list_providers,
)
from openai_cost_calculator.catalog import (
    MissingRateError,
    ModelPricing,
    PriceSet,
    PricingCatalog,
    PricingError,
    ProviderNotEnabledError,
    ProviderPricing,
    UnknownModelError,
    UnpricedUsageError,
    Usage,
    UsageError,
    bundled_catalog,
)
from openai_cost_calculator.providers import EXPERIMENTAL_PROVIDERS_ENV, get_provider

D = Decimal
MODEL = "ofox/deepseek-v4.1-flash"
AT = date(2026, 12, 11)
LEDGER = json.loads((Path(__file__).parent / "fixtures" / "ofox" / "published_ledger_2026-12-11.json").read_text())


@pytest.fixture(autouse=True)
def ofox_enabled(monkeypatch):
    monkeypatch.delenv(EXPERIMENTAL_PROVIDERS_ENV, raising=False)
    occ.enable_experimental_provider("ofox")
    yield
    occ.disable_experimental_provider("ofox")


def _cost(**tokens):
    return calculate_cost("ofox", MODEL, at=AT, **tokens)


def _response(prompt, completion, cached=None, model=MODEL, reasoning=None):
    usage = {"prompt_tokens": prompt, "completion_tokens": completion}
    if cached is not None:
        usage["prompt_tokens_details"] = {"cached_tokens": cached}
    if reasoning is not None:
        usage["completion_tokens_details"] = {"reasoning_tokens": reasoning}
    return {"object": "chat.completion", "model": model, "usage": usage}


def _catalog_with_cache_rate(rate: Decimal) -> PricingCatalog:
    """A hypothetical catalog in which Ofox's cache-read rate is known."""
    data = bundled_catalog().get("ofox")
    assert data is not None
    entry = ModelPricing(
        id=MODEL,
        prices=(PriceSet(rates={"input": D("0.12"), "cached_input": rate, "output": D("0.48")}),),
        source=data.sources[0].id,
    )
    return PricingCatalog([ProviderPricing(provider="ofox", sources=data.sources, models=(entry,))])


# --------------------------------------------------------------------------- supplied test cases


def test_a_uncached_request():
    cost = _cost(input_tokens=10_000, output_tokens=1_000)
    assert cost.by_dimension() == {"input": D("0.00120"), "output": D("0.00048")}
    assert cost.total == D("0.00168")
    assert cost.resolved_model == MODEL and cost.provider == "ofox"
    assert cost.source_url == "https://ofox.ai/llms-full.txt" and cost.verified_at == date(2026, 12, 11)
    (caveat,) = cost.assumptions  # every Ofox total says it is not billing-verified
    assert caveat.startswith("Ofox Hosted (OfoxAI) is an experimental provider") and "reconciled" in caveat
    # The same request as the OpenAI-compatible response Ofox returns.
    assert estimate_response_cost(_response(10_000, 1_000), provider="ofox", at=AT).total == D("0.00168")


def test_b_partially_cached_request_has_no_total_until_the_cache_rate_is_verified():
    usage = Usage.from_totals(total_input_tokens=10_000, cached_input_tokens=8_000, output_tokens=1_000)
    assert (usage.input_tokens, usage.cached_input_tokens) == (2_000, 8_000)  # cached excluded from uncached
    with pytest.raises(UnpricedUsageError) as caught:
        calculate_cost("ofox", MODEL, usage=usage, at=AT)
    error = caught.value
    # $0.00024 uncached input + $0.00048 output; cached tokens are neither free nor charged twice.
    assert {i.dimension: i.cost for i in error.items} == {"input": D("0.00024"), "output": D("0.00048")}
    assert error.known_subtotal == D("0.00072")
    assert error.unpriced == {"cached_input": 8_000}
    assert "8,000 cached_input tokens" in str(error) and "unverified" in str(error)
    # Same result from the response a client would actually receive.
    with pytest.raises(UnpricedUsageError) as from_response:
        estimate_response_cost(_response(10_000, 1_000, cached=8_000), provider="ofox", at=AT)
    assert from_response.value.known_subtotal == D("0.00072")
    assert from_response.value.unpriced == {"cached_input": 8_000}


@pytest.mark.parametrize("rate", [D("0"), D("0.0024"), D("0.006"), D("0.12")])
def test_b_formula_once_a_cache_read_rate_is_known(rate):
    """``total = $0.00072 + 0.008 x rate``, with the rate in USD per 1M tokens."""
    usage = Usage(input_tokens=2_000, cached_input_tokens=8_000, output_tokens=1_000)
    cost = calculate_cost("ofox", MODEL, usage=usage, catalog=_catalog_with_cache_rate(rate), at=AT)
    assert cost.total == D("0.00072") + D("0.008") * rate
    assert cost.by_dimension()["cached_input"] == D("0.008") * rate


# --------------------------------------------------------------------------- edge cases


def test_fully_cached_input_prices_nothing_but_reports_the_output_subtotal():
    with pytest.raises(UnpricedUsageError) as caught:
        estimate_response_cost(_response(10_000, 1_000, cached=10_000), provider="ofox", at=AT)
    assert caught.value.known_subtotal == D("0.00048")
    assert caught.value.unpriced == {"cached_input": 10_000}
    assert [i.dimension for i in caught.value.items] == ["output"]


def test_zero_token_request_costs_exactly_zero():
    cost = _cost()
    assert cost.total == D(0) and cost.items == ()
    assert estimate_response_cost(_response(0, 0, cached=0), provider="ofox", at=AT).total == D(0)


def test_unpriced_error_is_a_missing_rate_and_pricing_error_for_existing_handlers():
    with pytest.raises(MissingRateError):
        _cost(cached_input_tokens=1)
    with pytest.raises(PricingError):
        _cost(cache_write_tokens=1)  # cache writes: unverified too, never charged at the input rate
    with pytest.raises(UnpricedUsageError) as caught:
        calculate_cost("ofox", MODEL, usage=Usage(web_search_calls=2), at=AT)
    assert caught.value.unpriced == {"web_search": 2}


def test_reasoning_tokens_are_billed_as_output():
    """Ofox counts reasoning inside completion_tokens and bills it as output (published ledger)."""
    cost = estimate_response_cost(_response(1_000, 2_000, reasoning=1_500), provider="ofox", at=AT)
    assert cost.by_dimension() == {"input": D("0.00012"), "output": D("0.00024"), "reasoning": D("0.00072")}
    assert cost.total == D("0.00108") == _cost(input_tokens=1_000, output_tokens=2_000).total


@pytest.mark.parametrize(
    "response, message",
    [
        ({"model": MODEL}, "no usage information"),
        ({"model": MODEL, "usage": {}}, "unrecognized usage format"),
        ({"usage": {"prompt_tokens": 1, "completion_tokens": 1}}, "does not name its model"),
    ],
)
def test_missing_usage_fields_are_errors_not_zero_cost(response, message):
    with pytest.raises(PricingError, match=message):
        estimate_response_cost(response, provider="ofox", at=AT)


def test_absent_optional_usage_fields_default_to_zero():
    response = {"model": MODEL, "usage": {"prompt_tokens": 10_000}}  # no completion or details
    assert estimate_response_cost(response, provider="ofox", at=AT).total == D("0.0012")


@pytest.mark.parametrize("bad", [-1, 1.5, True, "10"])
def test_invalid_token_counts_are_rejected(bad):
    with pytest.raises(UsageError):
        _cost(input_tokens=bad)
    with pytest.raises(UsageError):
        estimate_response_cost(_response(bad, 10), provider="ofox", at=AT)
    with pytest.raises(UsageError):
        estimate_response_cost(_response(100, 10, cached=bad), provider="ofox", at=AT)


def test_cached_tokens_exceeding_total_input_are_rejected():
    with pytest.raises(UsageError, match="cannot exceed"):
        Usage.from_totals(total_input_tokens=1_000, cached_input_tokens=1_001, output_tokens=0)
    with pytest.raises(UsageError, match="exceeds the total"):
        estimate_response_cost(_response(1_000, 10, cached=1_001), provider="ofox", at=AT)


# --------------------------------------------------------------------------- precision


def test_arithmetic_is_exact_at_every_scale():
    assert _cost(input_tokens=1).total == D("0.00000012")
    assert _cost(output_tokens=1).total == D("0.00000048")
    assert _cost(input_tokens=1, output_tokens=1).total == D("0.0000006")
    assert _cost(input_tokens=1_000_000_000_000, output_tokens=1).total == D("120000.00000048")
    # 3 x 1 token is exactly 3 x the single-token cost (no float drift).
    assert sum((_cost(input_tokens=1).total for _ in range(3)), D(0)) == _cost(input_tokens=3).total
    assert _cost(input_tokens=403, output_tokens=800).rounded(8) == D("0.00043236")


# --------------------------------------------------------------------------- identifiers


@pytest.mark.parametrize("model", [MODEL, "OFOX/DeepSeek-V4.1-Flash", " ofox/deepseek-v4.1-flash ", "ofox-deepseek-v4.1-flash"])
def test_hosted_model_identifiers_resolve(model):
    assert calculate_cost("ofox", model, input_tokens=1, at=AT).resolved_model == MODEL


@pytest.mark.parametrize("provider", ["ofox", "OfoxAI", "ofox-ai", "ofox_hosted", " Ofox "])
def test_provider_aliases(provider):
    assert get_provider(provider).id == "ofox"


@pytest.mark.parametrize(
    "model",
    [
        "deepseek-v4.1-flash",  # bare upstream name: Hosted or Standard? Ambiguous, so refused.
        "deepseek/deepseek-v4.1-flash",  # Ofox Standard route, billed at $0.30/$1.20
        "deepseek-flash",  # DeepSeek's own id for the upstream model
        "ofox/deepseek-v4-flash",
        "moonshotai/kimi-k3",
    ],
)
def test_non_hosted_identifiers_are_never_priced_at_hosted_rates(model):
    with pytest.raises(UnknownModelError):
        calculate_cost("ofox", model, input_tokens=1, at=AT)


def test_unknown_model_suggests_hosted_ids():
    with pytest.raises(UnknownModelError) as caught:
        calculate_cost("ofox", "ofox/deepseek-v4.1-flsh", input_tokens=1, at=AT)
    assert MODEL in caught.value.suggestions


def test_all_five_hosted_models_are_priced():
    expected = {
        "ofox/deepseek-v4-pro": D("0.528") + D("1.584"),
        "ofox/deepseek-v4.1-flash": D("0.12") + D("0.48"),
        "ofox/glm-5.3": D("0.56") + D("1.76"),
        "ofox/kimi-k3": D("1.50") + D("7.50"),
        "ofox/kimi-k3.1-pro": D("1.40") + D("7.00"),
    }
    assert {m.id for _, m in list_models("ofox")} == set(expected)
    for model, total in expected.items():
        cost = calculate_cost("ofox", model, input_tokens=1_000_000, output_tokens=1_000_000, at=AT)
        assert cost.total == total, model
        assert get_model_pricing("ofox", model).prices[0].unpriced >= {"cached_input", "cache_write"}


# --------------------------------------------------------------------------- isolation and opt-in


def test_deepseek_direct_pricing_is_untouched_and_does_not_resolve_hosted_ids():
    peak = calculate_cost("deepseek", "deepseek-flash", input_tokens=10_000, output_tokens=1_000, period="peak", at=AT)
    assert peak.total == D("0.0042")  # DeepSeek's own peak rates, $0.30/$1.20
    cached = calculate_cost("deepseek", "deepseek-flash", cached_input_tokens=8_000, period="peak", at=AT)
    assert cached.total == D("0.000048")  # DeepSeek's cache rate is never borrowed by Ofox
    with pytest.raises(UnknownModelError):
        calculate_cost("deepseek", MODEL, input_tokens=1, at=AT)


def test_ofox_is_disabled_by_default(monkeypatch):
    occ.disable_experimental_provider("ofox")
    with pytest.raises(ProviderNotEnabledError, match="cache writes and web search are unverified"):
        _cost(input_tokens=1)
    with pytest.raises(ProviderNotEnabledError):
        estimate_response_cost(_response(1, 1), provider="ofox", at=AT)
    assert "ofox" not in {spec.id for spec in list_providers()}
    assert "ofox" not in {provider for provider, _ in list_models()}
    assert not [c for c in compare_costs(MODEL, usage=Usage(input_tokens=1)) if c.provider == "ofox"]
    monkeypatch.setenv(EXPERIMENTAL_PROVIDERS_ENV, "ofox")
    assert _cost(input_tokens=10_000, output_tokens=1_000).total == D("0.00168")


def test_stable_providers_and_defaults_are_unchanged():
    occ.disable_experimental_provider("ofox")
    stable = [spec.id for spec in list_providers()]
    assert stable == [
        "openai", "anthropic", "gemini", "openrouter", "azure", "bedrock", "vertex",
        "deepseek", "together", "groq", "fireworks", "deepinfra", "mistral",
    ]  # fmt: skip
    assert [spec.id for spec in list_providers(include_experimental=True)] == [*stable, "ofox"]
    assert calculate_cost("openai", "gpt-4o-2024-08-06", input_tokens=1_000_000, at=AT).total == D("2.5")


# --------------------------------------------------------------------------- Ofox-published billing evidence


def test_uncached_request_matches_the_debit_ofox_published():
    """Ofox's own Activity row for an uncached request equals our estimate to the last displayed digit.

    This is evidence Ofox published (blog reproduction bundle, 2026-12-11), not a
    debit this project observed; see audit/ofox/.
    """
    first = LEDGER["requests"][0]
    cost = estimate_response_cost(first["response"], provider="ofox", at=AT)
    assert cost.resolved_model == first["returned_model"] == first["requested_model"]
    assert cost.total == D(first["activity"]["actual_usd"]) == D("0.00043236")


def test_cached_request_from_the_published_ledger_is_reported_incomplete():
    retry = LEDGER["requests"][1]
    usage = occ.extract_usage(retry["response"]).usage
    activity = retry["activity"]
    assert (usage.input_tokens, usage.cached_input_tokens) == (activity["uncached_input"], activity["cache_read"])
    assert usage.output_tokens + usage.reasoning_tokens == activity["output"]
    with pytest.raises(UnpricedUsageError) as caught:
        estimate_response_cost(retry["response"], provider="ofox", at=AT)
    known = caught.value.known_subtotal
    assert known == D("0.00100452")
    debit = D(activity["actual_usd"])
    assert debit > known  # the cached tokens were charged: not free
    # The published (unconfirmed) $0.0024 rate reproduces the debit at the displayed precision.
    with_candidate = calculate_cost(
        "ofox", MODEL, usage=usage, catalog=_catalog_with_cache_rate(D("0.0024")), at=AT
    ).rounded(LEDGER["activity_display_decimals"])
    assert with_candidate == debit
