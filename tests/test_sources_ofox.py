"""Contract tests for the Ofox Hosted source (``llms-full.txt``).

The fixture is a trimmed copy of https://ofox.ai/llms-full.txt retrieved on
2026-12-11: the document header, one Ofox *Standard* DeepSeek section (a
control that must be ignored), the five Ofox Hosted sections, and the pricing
rule sentence and tables.  Expected rates were checked by hand against
https://ofox.ai/hosted on the same day.
"""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pytest

from openai_cost_calculator.catalog.validation import validate_model
from openai_cost_calculator.sync.base import FixtureFetcher, merge_duplicate_models
from openai_cost_calculator.sync.sources import ofox, sources_for

FIXTURE = Path(__file__).parent / "fixtures" / "sources" / "ofox_llms_full.md"
D = Decimal

#: https://ofox.ai/hosted, 2026-12-11: uncached input, output (USD per 1M tokens).
HOSTED_PAGE_RATES = {
    "ofox/deepseek-v4-pro": (D("0.528"), D("1.584")),
    "ofox/deepseek-v4.1-flash": (D("0.12"), D("0.48")),
    "ofox/kimi-k3": (D("1.50"), D("7.50")),
    "ofox/kimi-k3.1-pro": (D("1.40"), D("7.00")),
    "ofox/glm-5.3": (D("0.56"), D("1.76")),
}


def _text() -> str:
    return FIXTURE.read_text(encoding="utf-8")


def _parse(text: str):
    result = merge_duplicate_models(ofox.parse(text))
    return {m.id: m for m in result.models}, result.issues


@pytest.fixture(scope="module")
def parsed():
    return _parse(_text())


def test_exactly_the_five_hosted_models_with_hosted_page_rates(parsed):
    models, _ = parsed
    assert set(models) == set(HOSTED_PAGE_RATES)
    for model_id, (uncached, output) in HOSTED_PAGE_RATES.items():
        (price,) = models[model_id].prices
        assert dict(price.rates) == {"input": uncached, "output": output}, model_id
        assert not price.conditions and price.min_input_tokens == 0


def test_mia_supplied_rates_for_the_initial_model(parsed):
    """Rates Ofox supplied directly for ofox/deepseek-v4.1-flash (2026-12)."""
    models, _ = parsed
    assert dict(models["ofox/deepseek-v4.1-flash"].prices[0].rates) == {"input": D("0.12"), "output": D("0.48")}


def test_published_cache_and_tool_rates_are_withheld_not_applied(parsed):
    models, issues = parsed
    for model in models.values():
        (price,) = model.prices
        assert price.unpriced == ofox.PENDING_VERIFICATION
        assert "cached_input" not in price.rates and "web_search" not in price.rates
    notes = {(i.model_id, i.message) for i in issues if not i.blocking}
    assert (
        "ofox/deepseek-v4.1-flash",
        "published cached_input rate $0.0024 (list price $0.006) as of 2026-12-11 withheld pending billing verification",
    ) in notes
    assert not [i for i in issues if i.blocking]


def test_standard_route_and_list_prices_are_never_used(parsed):
    models, _ = parsed
    assert not any(model_id.startswith("deepseek/") for model_id in models)
    flash = models["ofox/deepseek-v4.1-flash"].prices[0].rates
    assert flash["input"] != D("0.30") and flash["output"] != D("1.20")  # list / Standard / DeepSeek peak


def test_metadata_and_validity(parsed):
    models, _ = parsed
    assert models["ofox/deepseek-v4.1-flash"].display_name == "DeepSeek V4.1 Flash"
    assert models["ofox/glm-5.3"].display_name == "GLM-5.3"
    for model in models.values():
        assert model.source == "ofox-llms-full" and model.canonical_id is None
        validate_model(model, provider="ofox")


def test_missing_charged_rate_rule_blocks_everything():
    models, issues = _parse(_text().replace(ofox.CHARGED_RATE_RULE, "Prices are shown below."))
    assert not models
    assert issues and issues[0].blocking and "rate actually charged" in issues[0].message


def test_section_and_table_disagreement_blocks_only_that_model():
    text = _text().replace("| `ofox/kimi-k3` | $1.50 (list $3.00)", "| `ofox/kimi-k3` | $1.60 (list $3.00)")
    models, issues = _parse(text)
    assert "ofox/kimi-k3" not in models and len(models) == 4
    assert any(i.model_id == "ofox/kimi-k3" and i.blocking and "pricing table says 1.60" in i.message for i in issues)


def test_missing_pricing_table_blocks_every_model():
    text = _text().replace("## Ofox token pricing", "## Ofox prices")
    models, issues = _parse(text)
    assert not models
    assert {i.model_id for i in issues if i.blocking} == set(HOSTED_PAGE_RATES)


@pytest.mark.parametrize(
    "replacement, reason",
    [
        ("Output $0.48 per 1M tokens (list price $1.20)", None),  # control: unchanged
        ("Output $0.48 per 1K tokens (list price $1.20)", "unrecognized pricing term"),
        ("Thinking $0.48 per 1M tokens (list price $1.20)", "unrecognized pricing term"),
        ("Web search $0.48 per 1M tokens (list price $1.20)", "expected a price per request"),
        ("Output 0.48 USD per 1M tokens", "unrecognized pricing term"),
    ],
)
def test_unknown_terms_and_units_are_flagged_not_guessed(replacement, reason):
    original = "Output $0.48 per 1M tokens (list price $1.20)"
    models, issues = _parse(_text().replace(original, replacement))
    if reason is None:
        assert "ofox/deepseek-v4.1-flash" in models
        return
    assert "ofox/deepseek-v4.1-flash" not in models and len(models) == 4
    assert any(i.model_id == "ofox/deepseek-v4.1-flash" and reason in i.message for i in issues)


def test_missing_input_or_output_blocks_the_model():
    text = _text().replace("Input $0.12 per 1M tokens (list price $0.30); ", "")
    models, issues = _parse(text)
    assert "ofox/deepseek-v4.1-flash" not in models
    assert any("no input and output rate" in i.message for i in issues if i.model_id == "ofox/deepseek-v4.1-flash")


def test_heading_and_model_id_mismatch_blocks_the_model():
    text = _text().replace("- Model ID: `ofox/glm-5.3`", "- Model ID: `z-ai/glm-5.3`")
    models, issues = _parse(text)
    assert "ofox/glm-5.3" not in models
    assert any(i.model_id == "ofox/glm-5.3" and "disagree" in i.message for i in issues)


def test_redesigned_document_yields_no_models():
    models, issues = _parse(f"# OfoxAI\n\n{ofox.CHARGED_RATE_RULE}\n\nNothing else here.\n")
    assert not models and issues[0].blocking


def test_source_is_registered_and_fetches_the_document():
    (source,) = sources_for(["ofox"])
    assert isinstance(source, ofox.OfoxSource) and source.source.kind == "official_docs"
    fetcher = FixtureFetcher({ofox.URL: _text()})
    assert len(source.fetch(fetcher).models) == 5
    assert fetcher.requested == [ofox.URL]


def test_configured_route_prices():
    text = FIXTURE.with_name("ofox_routed.md").read_text(encoding="utf-8")
    models, issues = _parse(text)
    assert not [i for i in issues if i.blocking]
    (price,) = models["ofox/deepseek-v4.1-flash"].prices
    assert price.rates == {"input": D("0.12"), "output": D("0.48")}
    assert price.unpriced == ofox.PENDING_VERIFICATION


@pytest.mark.parametrize("term", [ofox.ROUTE_RULE, "Ofox configured rate:", "| Ofox configured rate |", "Route"])
def test_configured_route_requires_billing_rule_and_matching_labels(term):
    text = FIXTURE.with_name("ofox_routed.md").read_text(encoding="utf-8")
    models, issues = _parse(text.replace(term, "Unknown"))
    assert not models and any(i.blocking for i in issues)
