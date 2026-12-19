"""Offline tests for billing reconciliation, the Ofox live harness and the Ofox evidence register.

Nothing here contacts Ofox: the harness runs against a scripted transport.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from decimal import Decimal
from pathlib import Path

import pytest

import openai_cost_calculator as occ
from openai_cost_calculator.catalog import bundled_catalog
from openai_cost_calculator.providers import EXPERIMENTAL_PROVIDERS_ENV, get_provider

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
LEDGER = ROOT / "tests" / "fixtures" / "ofox" / "published_ledger_2026-12-11.json"
EVIDENCE = json.loads((ROOT / "audit" / "ofox" / "evidence.json").read_text(encoding="utf-8"))
D = Decimal


def _load(name):
    sys.path.insert(0, str(SCRIPTS))
    try:
        spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module  # dataclasses resolve annotations through sys.modules
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(SCRIPTS))


recon = _load("billing_reconciliation")
harness = _load("validate_ofox_billing")


@pytest.fixture(autouse=True)
def _ofox_disabled_after(monkeypatch):
    monkeypatch.delenv(EXPERIMENTAL_PROVIDERS_ENV, raising=False)
    yield
    occ.disable_experimental_provider("ofox")


# --------------------------------------------------------------------------- reconciliation logic


def test_debit_resolution_comes_from_the_digits_shown():
    assert recon.Debit.from_text("0.00100544", "a").resolution == D("1e-8")
    assert recon.Debit.from_text("42.1357", "a").interval == (D("42.13565"), D("42.13575"))
    assert recon.Debit.from_text("3", "a").resolution == D(1)
    with pytest.raises(ValueError):
        recon.Debit(D("1"), D("0"), "a")


def test_exact_estimate_matches_only_within_display_precision():
    debit = recon.Debit.from_text("0.00043236", "activity")
    assert recon.reconcile(recon.Estimate(D("0.00043236"), True), debit).verdict == "match"
    assert recon.reconcile(recon.Estimate(D("0.000432364"), True), debit).verdict == "match"
    finding = recon.reconcile(recon.Estimate(D("0.00043238"), True), debit)
    assert finding.verdict == "discrepancy" and finding.difference == D("-0.00000002")
    assert "fee or tax" in finding.explanation


def test_incomplete_estimate_bounds_the_unpriced_rate_and_tests_candidates():
    estimate = recon.Estimate(D("0.00100452"), False, {"cached_input": 384})
    finding = recon.reconcile(
        estimate,
        recon.Debit.from_text("0.00100544", "activity"),
        candidates={"published": D("0.0024"), "free": D(0), "list": D("0.006")},
    )
    assert finding.verdict == "implied_rate" and finding.dimension == "cached_input"
    low, high = finding.rate_interval
    assert low < D("0.0024") < high and high - low < D("0.00003")
    assert finding.candidates == {"published": True, "free": False, "list": False}


def test_debit_below_the_priced_subtotal_is_a_discrepancy():
    estimate = recon.Estimate(D("0.001"), False, {"cached_input": 1_000})
    assert recon.reconcile(estimate, recon.Debit.from_text("0.00090000", "a")).verdict == "discrepancy"


def test_coarse_debits_and_several_unknowns_are_inconclusive():
    estimate = recon.Estimate(D("0.00100452"), False, {"cached_input": 384})
    coarse = recon.reconcile(estimate, recon.Debit.from_text("0.0010", "balance"), candidates={"p": D("0.0024")})
    assert coarse.verdict == "inconclusive" and "precision" in coarse.explanation
    two = recon.Estimate(D("0.001"), False, {"cached_input": 10, "cache_write": 10})
    assert recon.reconcile(two, recon.Debit.from_text("0.00200000", "a")).verdict == "inconclusive"


def test_combine_sums_subtotals_and_unpriced_quantities():
    combined = recon.combine(
        [recon.Estimate(D("1"), True), recon.Estimate(D("2"), False, {"cached_input": 5}),
         recon.Estimate(D("3"), False, {"cached_input": 7})]
    )  # fmt: skip
    assert combined == recon.Estimate(D("6"), False, {"cached_input": 12})


# --------------------------------------------------------------------------- the published ledger, end to end


def test_published_ledger_reconciles_through_the_harness():
    results, activity = harness.published_ledger_results(LEDGER)
    report = harness.reconcile_results(results, activity)
    first, retry = report["requests"]
    assert first["finding"]["verdict"] == "match" and first["cache_hit"] is False
    assert retry["finding"]["verdict"] == "implied_rate" and retry["cache_hit"] is True
    consistent = {name for name, ok in retry["finding"]["candidates"].items() if ok}
    assert consistent == {"published, unconfirmed (0.0024)"}
    assert "list price in the models API (0.006)" in retry["finding"]["candidates"]
    assert report["unmatched_activity_rows"] == 0
    assert "implied_rate" in harness.render_markdown(report)


# --------------------------------------------------------------------------- live harness with a scripted transport


class ScriptedOfox:
    """Plays the Ofox API: balance reads and chat completions, recording every call."""

    def __init__(self, completions, used=("10.12340000",), balance_extra='"balance": 89.8766, "total": 100.0'):
        self.completions = list(completions)
        self.used = [D(u) for u in used]
        self.balance_extra = balance_extra
        self.calls = []

    def __call__(self, method, url, headers, body):
        self.calls.append((method, url, dict(headers), body))
        if url.endswith("/user/balance"):
            body_text = f'{{"is_active": true, {self.balance_extra}, "used": {self.used[0]}, "currency": "USD"}}'
            return 200, {}, body_text.encode()
        status, usage, cost = self.completions.pop(0)
        if status == 200:
            self.used[0] += cost
        payload = {"id": f"chatcmpl-{len(self.calls)}", "model": "ofox/deepseek-v4.1-flash",
                   "choices": [{"finish_reason": "stop"}], "usage": usage}  # fmt: skip
        if status != 200:
            payload = {"error": {"message": "upstream unavailable"}}
        return status, {"X-Request-Id": f"req-{len(self.calls)}"}, json.dumps(payload).encode()


def _usage(prompt, completion, cached=None):
    usage = {"prompt_tokens": prompt, "completion_tokens": completion}
    if cached is not None:
        usage["prompt_tokens_details"] = {"cached_tokens": cached}
    return usage


def test_requests_share_an_identical_prefix_and_differ_only_in_the_question():
    requests = harness.build_requests("ofox/deepseek-v4.1-flash", 2_000, 2, 32)
    assert [r["name"] for r in requests] == ["warm-up", "repeat-1", "repeat-2"]
    systems = {r["body"]["messages"][0]["content"] for r in requests}
    questions = {r["body"]["messages"][1]["content"] for r in requests}
    assert len(systems) == 1 and len(questions) == 3
    assert harness.build_prefix(2_000) == next(iter(systems))  # deterministic
    assert all(r["body"]["max_tokens"] == 32 and r["body"]["stream"] is False for r in requests)


def test_worst_case_bounds_a_realistic_run():
    requests = harness.build_requests("ofox/deepseek-v4.1-flash", 6_000, 3, 64)
    worst = harness.worst_case_usd(requests, model="ofox/deepseek-v4.1-flash")
    realistic = 4 * (D(6_000) * D("0.12") + 64 * D("0.48")) / D(1_000_000)
    assert realistic < worst < D("0.02")


def test_run_refuses_without_approval_or_credentials(monkeypatch, tmp_path, capsys):
    transport = ScriptedOfox([])
    with pytest.raises(SystemExit, match="refusing"):
        harness.main(["run", "--approve-spend-usd", "0.000001", "--out", str(tmp_path / "r.json")], transport=transport)
    for name in harness.KEY_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(SystemExit, match="Unverified"):
        harness.main(["run", "--approve-spend-usd", "1", "--out", str(tmp_path / "r.json")], transport=transport)
    assert transport.calls == []  # nothing was sent


def test_run_records_cache_hits_deltas_and_never_absolute_balances(monkeypatch, tmp_path):
    monkeypatch.setenv("OFOX_API_KEY", "sk-test-not-a-real-key-000000000000")
    transport = ScriptedOfox(
        [
            (200, _usage(6_000, 40), D("0.0007392")),  # warm-up: no cache
            (200, _usage(6_000, 40, cached=5_952), D("0.00003924")),  # cache hit, read at $0.0024/M
            (200, _usage(6_000, 40, cached=0), D("0.0007392")),  # identical prefix, but no hit
        ]
    )
    out = tmp_path / "result.json"
    argv = ["run", "--approve-spend-usd", "0.05", "--repeats", "2", "--delay", "0", "--out", str(out)]
    assert harness.main(argv, transport=transport) == 0
    text = out.read_text()
    result = json.loads(text)
    assert [r["cache_hit"] for r in result["requests"]] == [False, True, False]
    assert [r["balance_delta_usd"] for r in result["requests"]] == ["0.00073920", "0.00003924", "0.00073920"]
    assert result["requests"][1]["request_id"] == "req-4" and result["requests"][1]["returned_model"]
    assert result["balance_resolution_usd"] == "1E-8"
    posts = [c for c in transport.calls if c[0] == "POST"]
    assert len(posts) == 3  # one POST per planned request, no retries
    for secret in ("sk-test-not-a-real-key", "10.1234", "89.8766", "100.0"):
        assert secret not in text  # neither the key nor absolute balances are written


def test_run_stops_at_the_first_failed_request(monkeypatch, tmp_path):
    monkeypatch.setenv("OFOXAI_API_KEY", "k")
    transport = ScriptedOfox([(200, _usage(6_000, 40), D("0.0007392")), (503, None, D(0))])
    out = tmp_path / "r.json"
    argv = ["run", "--approve-spend-usd", "0.05", "--repeats", "3", "--delay", "0", "--out", str(out)]
    assert harness.main(argv, transport=transport) == 1
    result = json.loads(out.read_text())
    assert [r["http_status"] for r in result["requests"]] == [200, 503]
    assert "upstream unavailable" in result["requests"][1]["error"]


def test_reconcile_recorded_run_with_activity_export(tmp_path, capsys):
    results = {
        "model": "ofox/deepseek-v4.1-flash",
        "balance_resolution_usd": "1E-8",
        "requests": [
            {"name": "warm-up", "utc": "2026-12-11T10:00:00+00:00", "requested_model": "ofox/deepseek-v4.1-flash",
             "returned_model": "ofox/deepseek-v4.1-flash", "usage": _usage(6_000, 40), "cache_hit": False,
             "balance_delta_usd": "0.00073920"},
            {"name": "repeat-1", "utc": "2026-12-11T10:00:05+00:00", "requested_model": "ofox/deepseek-v4.1-flash",
             "returned_model": "ofox/deepseek-v4.1-flash", "usage": _usage(6_000, 40, cached=5_952),
             "cache_hit": True, "balance_delta_usd": "0.00003924"},
        ],
    }  # fmt: skip
    (tmp_path / "run.json").write_text(json.dumps(results))
    (tmp_path / "activity.csv").write_text(
        "model,uncached_input,cache_read,output,actual_usd\n"
        "ofox/deepseek-v4.1-flash,6000,0,40,0.00073920\n"
        "ofox/deepseek-v4.1-flash,48,5952,40,0.00003924\n"
    )
    argv = ["reconcile", "--results", str(tmp_path / "run.json"), "--activity-csv", str(tmp_path / "activity.csv")]
    argv += ["--json", str(tmp_path / "report.json")]
    assert harness.main(argv) == 0
    report = json.loads((tmp_path / "report.json").read_text())
    assert [r["finding"]["verdict"] for r in report["requests"]] == ["match", "implied_rate"]
    assert report["requests"][1]["finding"]["candidates"]["published, unconfirmed (0.0024)"] is True
    aggregate = report["aggregate"]["all_requests"]
    assert aggregate["verdict"] == "implied_rate" and aggregate["candidates"]["published, unconfirmed (0.0024)"]
    assert "Cache hits observed: 1 of 2" in capsys.readouterr().out


def test_reconcile_exit_status_flags_discrepancies(tmp_path):
    results = {"model": "ofox/deepseek-v4.1-flash", "requests": [
        {"name": "warm-up", "utc": "2026-12-11T10:00:00+00:00", "requested_model": "ofox/deepseek-v4.1-flash",
         "returned_model": "ofox/deepseek-v4.1-flash", "usage": _usage(6_000, 40)}]}  # fmt: skip
    (tmp_path / "run.json").write_text(json.dumps(results))
    (tmp_path / "a.csv").write_text("model,uncached_input,cache_read,output,actual_usd\nm,6000,0,40,0.00080000\n")
    assert (
        harness.main(["reconcile", "--results", str(tmp_path / "run.json"), "--activity-csv", str(tmp_path / "a.csv")])
        == 1
    )


# --------------------------------------------------------------------------- evidence register


def test_register_sources_and_claims_are_well_formed():
    source_ids = {s["id"] for s in EVIDENCE["sources"]}
    assert len(source_ids) == len(EVIDENCE["sources"])
    for claim in EVIDENCE["claims"]:
        for level in ("published", "provider_confirmed", "provider_confirmed_historical", "provider_published_billing"):
            for item in claim.get(level, []):
                assert item["source"] in source_ids, (claim["model"], claim["dimension"], item)
        for test_id in claim.get("math_verified", []):
            path, _, name = test_id.partition("::")
            assert f"def {name}(" in (ROOT / path).read_text(), test_id
        if claim["applied"]:
            assert claim["published"], "an applied rate must at least be officially published"


def test_register_agrees_with_the_bundled_catalog():
    data = bundled_catalog().get("ofox")
    assert data is not None
    models = data.models_by_id()
    for claim in EVIDENCE["claims"]:
        (price,) = models[claim["model"]].prices
        if claim["applied"]:
            assert price.rates[claim["dimension"]] == D(claim["value"]), claim
        else:
            assert claim["dimension"] in price.unpriced, claim


def test_activation_rule_is_enforced():
    """Ofox may only become a default provider once the register shows the required evidence."""
    rule = EVIDENCE["activation"]
    claims = {(c["model"], c["dimension"]): c for c in EVIDENCE["claims"]}
    met = all(
        (rule["model"], dimension) in claims
        and claims[(rule["model"], dimension)]["applied"]
        and all(claims[(rule["model"], dimension)][level] for level in rule["levels"])
        for dimension in rule["dimensions"]
    )
    if not get_provider("ofox").experimental:
        assert met, "ofox is enabled by default without the evidence audit/ofox/evidence.json requires"
    # Staying experimental is always allowed: promotion is a deliberate, reviewed change.


def test_cached_billing_is_still_pending():
    """Documents today's state; update together with evidence.json when the evidence changes.

    Ofox confirmed the Flash cache-read rate only historically (one route, one date); the
    applicable rate is the one shown in the account at call time. That is recorded, but it
    neither applies the rate to the catalog nor counts toward activation.
    """
    claim = next(
        c for c in EVIDENCE["claims"] if (c["model"], c["dimension"]) == ("ofox/deepseek-v4.1-flash", "cached_input")
    )
    assert not claim["applied"] and not claim["provider_confirmed"] and not claim["billing_verified"]
    (historical,) = claim["provider_confirmed_historical"]
    assert (historical["date"], historical["route"]) == ("2026-12-11", "ofox/deepseek-v4.1-flash")
    assert "provider_confirmed_historical" not in EVIDENCE["activation"]["levels"]
    assert get_provider("ofox").experimental
