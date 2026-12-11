"""Experimental providers: in the catalog, but pricing nothing until a caller opts in."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

import openai_cost_calculator as occ
from openai_cost_calculator.api import calculate_cost, compare_costs, get_model_pricing, list_models, list_providers
from openai_cost_calculator.catalog import (
    ModelPricing,
    PriceSet,
    PricingCatalog,
    PricingError,
    ProviderNotEnabledError,
    ProviderPricing,
    Source,
    Usage,
)
from openai_cost_calculator.providers import (
    EXPERIMENTAL_PROVIDERS_ENV,
    ProviderSpec,
    disable_experimental_provider,
    enable_experimental_provider,
    is_provider_enabled,
    registry,
)

D = Decimal

LAB = ProviderSpec(
    id="acme-labs",
    display_name="Acme Labs",
    pricing_url="https://acme.example/pricing",
    aliases=("acme",),
    status="experimental",
    status_note="cache pricing is unconfirmed.",
)


def _provider(pid: str, input_price: str) -> ProviderPricing:
    return ProviderPricing(
        provider=pid,
        sources=(Source(id="src", kind="official_docs", url=f"https://{pid}.example/pricing"),),
        models=(
            ModelPricing(
                id="shared-model",
                prices=(PriceSet(rates={"input": D(input_price), "output": D("1")}),),
                source="src",
                canonical_id="vendor/shared-model",
            ),
        ),
        verified_at=date(2026, 12, 1),
    )


CATALOG = PricingCatalog([_provider("acme-labs", "0.5"), _provider("groq", "2")])


@pytest.fixture
def lab(monkeypatch):
    """Register an experimental provider for one test."""
    monkeypatch.setattr(registry, "PROVIDERS", registry.PROVIDERS + (LAB,))
    monkeypatch.setitem(registry._BY_ID, LAB.id, LAB)
    for name in (LAB.id, *LAB.aliases):
        monkeypatch.setitem(registry._BY_ALIAS, name, LAB)
    monkeypatch.delenv(EXPERIMENTAL_PROVIDERS_ENV, raising=False)
    yield LAB
    disable_experimental_provider(LAB.id)


def test_spec_requires_a_known_status_and_a_reason_when_not_stable():
    with pytest.raises(ValueError, match="status must be one of"):
        ProviderSpec(id="x", display_name="X", pricing_url="u", status="beta", status_note="n")
    with pytest.raises(ValueError, match="must explain why"):
        ProviderSpec(id="x", display_name="X", pricing_url="u", status="experimental")


def test_every_bundled_provider_except_documented_ones_is_stable():
    for spec in registry.PROVIDERS:
        assert spec.status in ("stable", "experimental")
        assert is_provider_enabled(spec.id) or spec.experimental


def test_disabled_experimental_provider_refuses_to_price(lab):
    with pytest.raises(ProviderNotEnabledError) as caught:
        calculate_cost("acme", "shared-model", input_tokens=1, catalog=CATALOG)
    message = str(caught.value)
    assert "experimental" in message and "cache pricing is unconfirmed." in message
    assert "enable_experimental_provider('acme-labs')" in message and EXPERIMENTAL_PROVIDERS_ENV in message
    assert isinstance(caught.value, PricingError)
    with pytest.raises(ProviderNotEnabledError):
        get_model_pricing("acme-labs", "shared-model", catalog=CATALOG)


def test_disabled_experimental_provider_is_left_out_of_defaults_but_listable_by_name(lab):
    assert LAB not in list_providers()
    assert LAB in list_providers(include_experimental=True)
    assert [p for p, _ in list_models(catalog=CATALOG)] == ["groq"]
    assert [m.id for _, m in list_models("acme-labs", catalog=CATALOG)] == ["shared-model"]
    costs = compare_costs("vendor/shared-model", usage=Usage(input_tokens=1_000_000), catalog=CATALOG)
    assert [c.provider for c in costs] == ["groq"]


def test_enable_and_disable_in_process(lab):
    assert occ.enable_experimental_provider("ACME") is LAB  # aliases and case are accepted
    assert is_provider_enabled("acme-labs")
    cost = calculate_cost("acme-labs", "shared-model", input_tokens=1_000_000, catalog=CATALOG)
    assert cost.total == D("0.5")
    assert cost.assumptions == ("Acme Labs is an experimental provider: cache pricing is unconfirmed.",)
    costs = compare_costs("vendor/shared-model", usage=Usage(input_tokens=1_000_000), catalog=CATALOG)
    assert [c.provider for c in costs] == ["acme-labs", "groq"]  # cheapest first
    assert LAB in list_providers()
    occ.disable_experimental_provider("acme-labs")
    with pytest.raises(ProviderNotEnabledError):
        calculate_cost("acme-labs", "shared-model", input_tokens=1, catalog=CATALOG)


@pytest.mark.parametrize("value", ["acme-labs", "groq, acme", "unknown-provider acme-labs"])
def test_enable_through_the_environment(lab, monkeypatch, value):
    monkeypatch.setenv(EXPERIMENTAL_PROVIDERS_ENV, value)
    assert calculate_cost("acme-labs", "shared-model", input_tokens=1_000_000, catalog=CATALOG).total == D("0.5")


def test_environment_without_the_provider_keeps_it_disabled(lab, monkeypatch):
    monkeypatch.setenv(EXPERIMENTAL_PROVIDERS_ENV, "groq,,  unknown")
    assert not is_provider_enabled("acme-labs")


def test_enabling_a_stable_provider_is_a_no_op():
    assert enable_experimental_provider("groq").id == "groq"
    disable_experimental_provider("groq")
    assert is_provider_enabled("groq")
