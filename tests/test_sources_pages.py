"""Contract tests for DeepSeek, Together, Groq, Fireworks, Mistral and Vertex AI sources.

HTML fixtures are the official pages retrieved on 2026-09-23 with scripts,
styles and attributes stripped (element structure and text are unchanged).
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from openai_cost_calculator.catalog.validation import validate_model
from openai_cost_calculator.sync.base import FixtureFetcher, merge_duplicate_models
from openai_cost_calculator.sync.sources import deepseek, hosts, mistral, vertex

FIXTURES = Path(__file__).parent / "fixtures" / "sources"
D = Decimal


def _text(name):
    return (FIXTURES / name).read_text(encoding="utf-8")


def _models(result, provider="test"):
    merged = merge_duplicate_models(result)
    for model in merged.models:
        validate_model(model, provider=provider)
    return {m.id: m for m in merged.models}, merged.issues


def _rates(model, min_input_tokens=0, on=None, **conditions):
    for price in model.prices:
        if (
            dict(price.conditions) == conditions
            and price.min_input_tokens == min_input_tokens
            and (on is None or price.is_effective(on))
        ):
            return dict(price.rates)
    raise AssertionError(f"no price {conditions} for {model.id}")


# --------------------------------------------------------------------------- DeepSeek


def test_deepseek_peak_and_off_peak_with_legacy_aliases():
    models, issues = _models(deepseek.parse(_text("deepseek_pricing.html")))
    assert issues == []
    flash = models["deepseek-flash"]
    assert _rates(flash, period="peak") == {"cached_input": D("0.006"), "input": D("0.3"), "output": D("1.2")}
    assert _rates(flash, period="off_peak") == {"cached_input": D("0.003"), "input": D("0.15"), "output": D("0.6")}
    assert set(flash.aliases) == {"deepseek-v4-flash", "deepseek-v4-flash-vision-exp"}
    assert _rates(models["deepseek-v4-pro"], period="peak")["output"] == D("3.96")


def test_deepseek_url_keeps_the_trailing_slash():
    assert deepseek.URL.endswith("/pricing/")  # the slashless URL serves a stale page to gzip clients


def test_deepseek_changed_peak_hours_are_flagged():
    page = _text("deepseek_pricing.html").replace("06:00 - 10:00", "07:00 - 11:00")
    result = deepseek.parse(page)
    assert any("peak-hours footnote" in i.message and i.blocking for i in result.issues)


# --------------------------------------------------------------------------- Together / Groq / Fireworks


def test_together_catalog_prices_and_duplicate_tables():
    models, issues = _models(hosts.parse_together(_text("together_models.md")))
    assert issues == []
    assert _rates(models["moonshotai/Kimi-K3"]) == {"input": D("3"), "output": D("15"), "cached_input": D("0.3")}
    # Listed in both the chat and vision tables; the vision row lacks the cached column.
    assert _rates(models["MiniMaxAI/MiniMax-M3"])["cached_input"] == D("0.06")
    assert _rates(models["Prism-ML/Ternary-Bonsai-27B"]) == {"input": D("0"), "output": D("0")}


def test_groq_prices_skip_enterprise_and_non_token_models():
    models, issues = _models(hosts.parse_groq(_text("groq_models.md")))
    assert issues == []
    assert _rates(models["openai/gpt-oss-120b"]) == {"input": D("0.15"), "output": D("0.6")}
    assert "llama-3.3-70b-versatile" not in models  # "Contact sales"
    assert "whisper-large-v3" not in models  # priced per hour


def test_fireworks_standard_priority_fast_us_and_batch():
    models, issues = _models(hosts.parse_fireworks(_text("fireworks_pricing.md")))
    assert issues == []
    kimi = models["accounts/fireworks/models/kimi-k3"]
    assert _rates(kimi) == {"input": D("3"), "cached_input": D("0.3"), "output": D("15")}
    assert _rates(kimi, service_tier="priority")["output"] == D("18.75")
    assert _rates(kimi, service_tier="fast")["input"] == D("4.5")
    assert _rates(kimi, region="us")["input"] == D("4.5")
    assert _rates(kimi, service_tier="batch") == {"input": D("1.5"), "output": D("7.5")}


def test_fireworks_missing_batch_rule_is_flagged():
    page = _text("fireworks_pricing.md").replace("50% of serverless pricing", "a discount")
    result = hosts.parse_fireworks(page)
    assert any("batch pricing rule" in i.message for i in result.issues)
    assert all("batch" not in p.conditions.get("service_tier", "") for m in result.models for p in m.prices)


# --------------------------------------------------------------------------- Mistral


def test_mistral_family_tables_and_regional_modifier():
    models, issues = _models(mistral.parse(_text("mistral_pricing.html")))
    assert [i for i in issues if i.blocking] == []
    large = models["mistral-large-4"]
    assert _rates(large) == {"input": D("0.7"), "output": D("2.1"), "cached_input": D("0.07")}
    assert _rates(large, region="eu")["input"] == D("0.77")
    assert "mistral-large-latest" in large.aliases
    assert _rates(models["mistral-small-4"]) == {"input": D("0.15"), "output": D("0.6")}  # "-" cached price
    assert _rates(models["mistral-embed"]) == {"input": D("0.1")}
    assert "ocr-3" not in models and not any(m.startswith("voxtral") for m in models)  # priced per page/minute
    assert models["glm-5-4"].canonical_id is None  # third-party model hosted by Mistral
    assert all("batch" not in p.conditions.get("service_tier", "") for m in models.values() for p in m.prices)


def test_mistral_batch_sentence_still_generates_half_price_when_present():
    page = _text("mistral_pricing.html") + "<p>Batch</p><p>High-volume processing, at half price</p>"
    models, _ = _models(mistral.parse(page))
    assert _rates(models["mistral-large-4"], service_tier="batch")["output"] == D("1.05")


def test_mistral_old_card_layout_is_flagged_not_guessed():
    result = mistral.parse(
        "<p>Mistral Medium 3.5</p><p>Input (/M tokens)</p><p>$1.5</p><p>Output (/M tokens)</p><p>$7.5</p>"
    )
    assert result.models == [] and any(i.blocking for i in result.issues)


def test_mistral_missing_modifier_sentence_is_flagged_not_guessed():
    page = _text("mistral_pricing.html").replace("Regional inference", "Local processing")
    models, issues = _models(mistral.parse(page))
    assert any("regional inference" in i.message for i in issues)
    assert all(p.conditions.get("region") is None for m in models.values() for p in m.prices)


# --------------------------------------------------------------------------- Vertex AI


@pytest.fixture(scope="module")
def vertex_result():
    return _models(vertex.parse(_text("vertex_pricing.html")))


def test_vertex_claude_region_tabs_and_long_context(vertex_result):
    models, _ = vertex_result
    sonnet = models["claude-sonnet-4-5"]
    assert _rates(sonnet, region="global")["input"] == D("3")
    assert _rates(sonnet, min_input_tokens=200_001, region="global")["input"] == D("6")
    assert _rates(sonnet, region="us-east5")["input"] == D("3.3")  # not offered on the US multi-region
    assert _rates(models["claude-opus-5-5"], region="eu")["output"] == D("22")
    assert models["claude-opus-5-5"].canonical_id == "anthropic/claude-opus-5-5"


def test_vertex_contradictory_rows_are_left_out_and_noted(vertex_result):
    models, issues = vertex_result
    assert [i for i in issues if i.blocking] == []
    notes = {(i.model_id, i.message.split(";")[0]) for i in issues}
    assert ("claude-sonnet-4-5", "the Global table lists contradictory '5m Batch Cache Write' prices") in notes
    tiers = {(p.conditions.get("region"), p.conditions.get("service_tier")) for p in models["claude-sonnet-4-5"].prices}
    assert ("global", "batch") not in tiers and ("global", None) in tiers


def test_vertex_gemini_global_regional_and_scheduled_prices(vertex_result):
    models, _ = vertex_result
    flash = models["gemini-3.8-flash"]
    assert _rates(flash, region="global", on=date(2026, 12, 1))["input"] == D("0.75")
    assert _rates(flash, region="global", on=date(2027, 2, 1))["input"] == D("1.5")
    assert _rates(flash, region="regional", on=date(2026, 12, 1))["input"] == D("0.825")
    pro = models["gemini-2.5-pro"]  # its table has no Region column: region-agnostic prices
    assert _rates(pro, min_input_tokens=200_001)["output"] == D("15")
    assert _rates(pro, service_tier="priority")["input"] == D("2.25")


@pytest.mark.parametrize(
    "cell,expected",
    [
        ("Gemini 4 Argon* through November 30, 2026", ("gemini-4-argon", None, date(2026, 12, 1))),
        ("Gemini 4 Argon (Starting December 1, 2026)", ("gemini-4-argon", date(2026, 12, 1), None)),
        ("Gemini ER 2.0 (through December 31, 2026)", ("gemini-er-2.0", None, date(2027, 1, 1))),
        ("Gemini 4 Argon Cyber Permissive", ("gemini-4-argon-cyber-permissive", None, None)),
    ],
)
def test_vertex_model_cell_date_qualifiers(cell, expected):
    assert vertex._gemini_model(cell) == expected


def test_vertex_partner_models(vertex_result):
    models, _ = vertex_result
    assert _rates(models["deepseek-v3.1"]) == {"input": D("0.6"), "output": D("1.7")}
    assert "deepseek-r1" in models  # "DeepSeek R1 (0528)" -> parenthetical dropped
    assert _rates(models["grok-4.6"], min_input_tokens=200_001)["input"] == D("4")


def test_vertex_tab_count_mismatch_falls_back_to_global_only():
    page = _text("vertex_pricing.html").replace("EU Multi-Region (EU)", "")
    models, issues = _models(vertex.parse(page))
    assert any("region tabs" in i.message for i in issues)
    assert {p.conditions.get("region") for p in models["claude-opus-5-5"].prices} == {"global"}


def test_vertex_fetches_separate_partner_page():
    gemini = """<h2>Gemini 4</h2>
    <table><tr><th>Model</th><th>Type</th><th>Price /1M tokens</th></tr>
    <tr><td>Gemini 4</td><td>Text input</td><td>$2</td></tr></table>"""
    partners = """<h2>Meta's models</h2>
    <table><tr><th>Model</th><th>Type</th><th>Price /1M tokens</th></tr>
    <tr><td>Llama 3.3 70B</td><td>Input</td><td>$0.72</td></tr></table>
    <h2>OpenAI's models</h2>
    <table><tr><th>Model</th><th>Token type</th><th>Price /1M tokens &lt;= 272K</th></tr>
    <tr><td>Regional GPT</td><td>Input</td><td>$8</td></tr></table>"""
    fetcher = FixtureFetcher({vertex.URL: gemini, vertex.PARTNER_URL: partners + _text("vertex_pricing.html")})
    models, issues = _models(vertex.VertexSource().fetch(fetcher))
    assert not [i for i in issues if i.blocking]
    assert _rates(models["gemini-4"])["input"] == D("2")
    assert _rates(models["llama-3.3-70b"])["input"] == D("0.72")
    assert "claude-sonnet-4-5" in models
    assert "regional-gpt" not in models


def test_vertex_deprecation_label_does_not_split_regions():
    assert vertex._claude_model_id("Claude Opus 4.5 (Deprecated)") == vertex._claude_model_id("Claude Opus 4.5")
