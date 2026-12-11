#!/usr/bin/env python3
"""Validate Ofox Hosted estimates against what Ofox actually debits.

Three subcommands:

``plan``       Print the exact requests a run would send and their worst-case
               cost.  Sends nothing.
``run``        Opt-in and **paid**.  Sends one warm-up request with a long
               deterministic prefix, then ``--repeats`` requests that share the
               prefix exactly (only the final user line differs), reading the
               account's cumulative spend before and after each one.  Records
               the returned model, usage, finish reason and request id, and
               whether a cache hit *actually* occurred (an identical prefix
               does not guarantee one).  Refuses to start unless
               ``--approve-spend-usd`` covers the computed worst case.
``reconcile``  Offline.  Prices every recorded request with this library and
               compares the estimates with debits: per request from an Activity
               export (``--activity-csv``, 8 decimals in the Ofox console) and in
               aggregate from balance deltas.  Uncached requests must match
               within the debit's display precision; for cached requests the
               library has no total (the cache-read rate is unverified), so the
               debit is used to bound the cache-read rate and to test candidate
               rates (published, zero, uncached, list price).

Requires ``OFOX_API_KEY`` (or ``OFOXAI_API_KEY``) for ``run`` only.  The key
is read from the environment, sent only to the Ofox API and never written.
Output files contain token counts, model ids, request ids and spend *deltas*;
absolute balances are never recorded.  See ``audit/ofox/README.md``.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from billing_reconciliation import Debit, Estimate, Finding, combine, reconcile  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "audit" / "ofox" / "evidence.json"
MODELS_API_SNAPSHOT = ROOT / "audit" / "ofox" / "fixtures" / "models_api_ofox_2026-12-11.json"
DEFAULT_BASE_URL = "https://api.ofox.ai/v1"
DEFAULT_MODEL = "ofox/deepseek-v4.1-flash"
KEY_VARIABLES = ("OFOX_API_KEY", "OFOXAI_API_KEY")
#: Upper bound on prompt tokens per character of synthetic prefix (real: ~0.3).
TOKENS_PER_CHAR_BOUND = Decimal("0.5")
#: Worst case charges prompt tokens at twice the uncached rate, which covers an
#: undisclosed cache-write premium up to 2x (the highest any researched provider bills).
PROMPT_RATE_BOUND = Decimal(2)
RESULT_VERSION = 1


# --------------------------------------------------------------------------- requests


def build_prefix(target_tokens: int) -> str:
    """A deterministic, cache-friendly prefix of roughly ``target_tokens`` tokens."""
    lines = ["You are checking a synthetic inventory. Read every record; the question follows at the end."]
    index = 0
    while sum(len(line) for line in lines) < target_tokens * 3:
        lines.append(f"Record {index:05d}: bin {index % 97:02d}, lot {index * 7919 % 100000:05d}, count {index % 13}.")
        index += 1
    return "\n".join(lines)


def build_requests(model: str, prefix_tokens: int, repeats: int, max_tokens: int) -> List[Dict[str, Any]]:
    prefix = build_prefix(prefix_tokens)
    questions = ["How many records are there? Reply with a number only."]
    questions += [f"What is the bin of record {i:05d}? Reply with a number only." for i in range(1, repeats + 1)]
    return [
        {
            "name": "warm-up" if i == 0 else f"repeat-{i}",
            "body": {
                "model": model,
                "stream": False,
                "max_tokens": max_tokens,
                "messages": [{"role": "system", "content": prefix}, {"role": "user", "content": question}],
            },
        }
        for i, question in enumerate(questions)
    ]


def _occ():
    import openai_cost_calculator as occ

    occ.enable_experimental_provider("ofox")
    return occ


def worst_case_usd(requests: Sequence[Mapping[str, Any]], *, model: str) -> Decimal:
    rates = _occ().get_model_pricing("ofox", model).prices[0].rates
    total = Decimal(0)
    for request in requests:
        characters = sum(len(m["content"]) for m in request["body"]["messages"])
        prompt_tokens = (Decimal(characters) * TOKENS_PER_CHAR_BOUND).to_integral_value()
        total += prompt_tokens * rates["input"] * PROMPT_RATE_BOUND / Decimal(1_000_000)
        total += Decimal(request["body"]["max_tokens"]) * rates["output"] / Decimal(1_000_000)
    return total


# --------------------------------------------------------------------------- HTTP

Transport = Callable[[str, str, Mapping[str, str], Optional[bytes]], Tuple[int, Mapping[str, str], bytes]]


def urllib_transport(
    method: str, url: str, headers: Mapping[str, str], body: Optional[bytes]
) -> Tuple[int, Mapping[str, str], bytes]:
    request = urllib.request.Request(url, data=body, method=method, headers=dict(headers))
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return response.status, dict(response.headers), response.read()
    except urllib.error.HTTPError as error:
        return error.code, dict(error.headers or {}), error.read()


class OfoxClient:
    def __init__(self, key: str, base_url: str = DEFAULT_BASE_URL, transport: Transport = urllib_transport) -> None:
        self._key = key
        self.base_url = base_url.rstrip("/")
        self._transport = transport

    def _headers(self) -> Dict[str, str]:
        return {"Authorization": f"Bearer {self._key}", "Content-Type": "application/json"}

    def used(self) -> Decimal:
        """Cumulative account spend (``used``), parsed exactly from the JSON text."""
        status, _, raw = self._transport("GET", f"{self.base_url}/user/balance", self._headers(), None)
        payload = json.loads(raw.decode("utf-8"), parse_float=Decimal)
        if status != 200 or not isinstance(payload, dict) or "used" not in payload:
            raise RuntimeError(f"balance query failed with HTTP {status}")
        used = payload["used"]
        return used if isinstance(used, Decimal) else Decimal(str(used))

    def chat(self, body: Mapping[str, Any]) -> Tuple[int, Mapping[str, str], Dict[str, Any]]:
        status, headers, raw = self._transport(
            "POST", f"{self.base_url}/chat/completions", self._headers(), json.dumps(body).encode("utf-8")
        )
        try:
            payload = json.loads(raw.decode("utf-8"))
        except ValueError:
            payload = {"error": "non-JSON response"}
        return status, headers, payload if isinstance(payload, dict) else {"error": "unexpected response"}


def _request_id(headers: Mapping[str, str], payload: Mapping[str, Any]) -> Optional[str]:
    for name, value in headers.items():
        if name.lower() in ("x-request-id", "request-id", "x-ofox-request-id"):
            return str(value)
    return str(payload["id"]) if payload.get("id") else None


def _cached(usage: Mapping[str, Any]) -> int:
    details = usage.get("prompt_tokens_details") or {}
    value = details.get("cached_tokens", 0) if isinstance(details, dict) else 0
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def execute(
    client: OfoxClient,
    requests: Sequence[Mapping[str, Any]],
    *,
    model: str,
    delay: float,
    sleep: Callable[[float], None] = time.sleep,
    now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
) -> Dict[str, Any]:
    """Send ``requests`` once each, in order, recording usage and spend deltas."""
    records: List[Dict[str, Any]] = []
    before = client.used()
    resolutions = [before]
    for index, request in enumerate(requests):
        if index:
            sleep(delay)
        sent = now()
        status, headers, payload = client.chat(request["body"])
        after = client.used()
        resolutions.append(after)
        usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else None
        choice = (payload.get("choices") or [{}])[0] if isinstance(payload.get("choices"), list) else {}
        records.append(
            {
                "name": request["name"],
                "utc": sent.isoformat(),
                "http_status": status,
                "requested_model": request["body"]["model"],
                "returned_model": payload.get("model"),
                "request_id": _request_id(headers, payload),
                "finish_reason": choice.get("finish_reason") if isinstance(choice, dict) else None,
                "usage": usage,
                "cache_hit": bool(usage and _cached(usage) > 0),
                "balance_delta_usd": str(after - before),
                "error": None if status == 200 else str(payload.get("error"))[:200],
            }
        )
        before = after
        if status != 200:
            break  # never retry a paid request automatically
    exponents = [int(v.as_tuple().exponent) for v in resolutions if isinstance(v.as_tuple().exponent, int)]
    return {
        "harness": "scripts/validate_ofox_billing.py",
        "version": RESULT_VERSION,
        "model": model,
        "base_url": client.base_url,
        "balance_resolution_usd": str(Decimal(1).scaleb(min(min(exponents, default=0), 0))),
        "requests": records,
    }


# --------------------------------------------------------------------------- reconciliation


def _activity_rows(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    required = {"model", "uncached_input", "cache_read", "output", "actual_usd"}
    if rows and not required <= set(rows[0]):
        raise SystemExit(f"activity CSV needs columns {sorted(required)}")
    return rows


def estimate_for(response: Mapping[str, Any], *, on: date) -> Estimate:
    occ = _occ()
    try:
        cost = occ.estimate_response_cost(response, provider="ofox", at=on)
    except occ.UnpricedUsageError as error:
        return Estimate(error.known_subtotal, False, dict(error.unpriced))
    return Estimate(cost.total, True)


def candidates_for(model: str) -> Dict[str, Decimal]:
    """Cache-read rates worth testing a debit against, each with its provenance."""
    occ = _occ()
    found: Dict[str, Decimal] = {"zero (cache reads free)": Decimal(0)}
    found["uncached input rate (no cache discount)"] = occ.get_model_pricing("ofox", model).prices[0].rates["input"]
    register = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    for claim in register["claims"]:
        if claim["model"] == model and claim["dimension"] == "cached_input" and claim.get("value"):
            found[f"published, unconfirmed ({claim['value']})"] = Decimal(claim["value"])
    snapshot = json.loads(MODELS_API_SNAPSHOT.read_text(encoding="utf-8"))
    for entry in snapshot["data"]:
        listed = entry["pricing"].get("input_cache_read")
        if entry["id"] == model and listed:
            rate = (Decimal(listed) * 1_000_000).normalize()
            found[f"list price in the models API ({rate:f})"] = rate
    return found


def _finding(finding: Finding) -> Dict[str, Any]:
    out = asdict(finding)
    out["difference"] = None if finding.difference is None else str(finding.difference)
    if finding.rate_interval is not None:
        out["rate_interval"] = [str(finding.rate_interval[0]), str(finding.rate_interval[1])]
    return out


def reconcile_results(results: Mapping[str, Any], activity: Sequence[Mapping[str, str]] = ()) -> Dict[str, Any]:
    model = results["model"]
    candidates = candidates_for(model)
    unmatched = list(activity)
    report: Dict[str, Any] = {"model": model, "requests": [], "aggregate": None}
    estimates: List[Estimate] = []
    deltas: List[Decimal] = []
    for record in results["requests"]:
        entry: Dict[str, Any] = {"name": record["name"], "returned_model": record.get("returned_model")}
        if record.get("usage") is None:
            entry["finding"] = {"verdict": "inconclusive", "explanation": "no usage recorded"}
            report["requests"].append(entry)
            continue
        on = datetime.fromisoformat(record["utc"]).date() if record.get("utc") else date.today()
        response = {"model": record.get("returned_model") or record["requested_model"], "usage": record["usage"]}
        estimate = estimate_for(response, on=on)
        estimates.append(estimate)
        entry["cache_hit"] = record.get("cache_hit", _cached(record["usage"]) > 0)
        entry["estimate"] = {
            "exact": estimate.exact,
            "known_subtotal_usd": str(estimate.known_subtotal),
            "unpriced": dict(estimate.unpriced),
        }
        if record.get("returned_model") and record["returned_model"] != record["requested_model"]:
            entry["model_mismatch"] = f"requested {record['requested_model']}, returned {record['returned_model']}"
        cached = _cached(record["usage"])
        key = (str(record["usage"].get("prompt_tokens", 0) - cached), str(cached))
        row = next((r for r in unmatched if (r["uncached_input"], r["cache_read"]) == key), None)
        if row is not None:
            unmatched.remove(row)
            debit = Debit.from_text(row["actual_usd"], "Activity row")
            entry["debit"] = {"usd": row["actual_usd"], "resolution": str(debit.resolution), "source": debit.source}
            entry["finding"] = _finding(reconcile(estimate, debit, candidates=candidates))
        if record.get("balance_delta_usd") is not None:
            deltas.append(Decimal(record["balance_delta_usd"]))
        report["requests"].append(entry)
    if deltas and len(deltas) == len(estimates) and results.get("balance_resolution_usd"):
        resolution = Decimal(results["balance_resolution_usd"])
        # Each delta is the difference of two readings: its uncertainty is a full display unit.
        total = Debit(sum(deltas, Decimal(0)), resolution * 2, "sum of balance deltas")
        uncached = [e for e in estimates if e.exact]
        report["aggregate"] = {
            "all_requests": _finding(reconcile(combine(estimates), total, candidates=candidates)),
            "balance_resolution_usd": str(resolution),
            "uncached_requests": len(uncached),
        }
    report["unmatched_activity_rows"] = len(unmatched)
    report["cache_hits"] = sum(1 for r in results["requests"] if r.get("cache_hit"))
    return report


def render_markdown(report: Mapping[str, Any]) -> str:
    lines = [f"# Ofox billing reconciliation: {report['model']}", ""]
    lines.append(f"Cache hits observed: {report['cache_hits']} of {len(report['requests'])} requests.")
    lines.append("")
    lines += ["| Request | Cache hit | Estimate | Debit | Verdict |", "| --- | --- | --- | --- | --- |"]
    for entry in report["requests"]:
        estimate = entry.get("estimate") or {}
        if estimate.get("exact"):
            shown = f"${estimate['known_subtotal_usd']}"
        elif estimate:
            shown = f"${estimate['known_subtotal_usd']} + {estimate['unpriced']} (unpriced)"
        else:
            shown = "n/a"
        debit = entry.get("debit", {}).get("usd", "not matched")
        verdict = entry.get("finding", {}).get("verdict", "no debit")
        lines.append(f"| {entry['name']} | {entry.get('cache_hit')} | {shown} | {debit} | {verdict} |")
    lines.append("")
    for entry in report["requests"]:
        if "finding" in entry:
            lines.append(f"- **{entry['name']}**: {entry['finding']['explanation']}")
            for name, ok in sorted(entry["finding"].get("candidates", {}).items()):
                lines.append(f"  - {'consistent' if ok else 'ruled out'}: {name}")
    if report.get("aggregate"):
        lines.append(f"- **balance deltas (all requests)**: {report['aggregate']['all_requests']['explanation']}")
    if report.get("unmatched_activity_rows"):
        lines.append(f"- {report['unmatched_activity_rows']} Activity row(s) matched no recorded request.")
    return "\n".join(lines) + "\n"


def published_ledger_results(path: Path) -> Tuple[Dict[str, Any], List[Dict[str, str]]]:
    """Adapt Ofox's published reproduction bundle (as transcribed in tests/fixtures/ofox) to run results."""
    ledger = json.loads(path.read_text(encoding="utf-8"))
    requests = [
        {
            "name": item["name"],
            "utc": ledger["source"]["retrieved"] + "T00:00:00+00:00",
            "requested_model": item["requested_model"],
            "returned_model": item["returned_model"],
            "usage": item["response"]["usage"],
            "cache_hit": _cached(item["response"]["usage"]) > 0,
            "balance_delta_usd": None,
        }
        for item in ledger["requests"]
    ]
    activity = [
        {"model": item["requested_model"], **{k: str(v) for k, v in item["activity"].items()}}
        for item in ledger["requests"]
    ]
    model = requests[0]["requested_model"]
    return {"model": model, "requests": requests}, activity


# --------------------------------------------------------------------------- CLI


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "run"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--model", default=DEFAULT_MODEL)
        cmd.add_argument("--prefix-tokens", type=int, default=6_000, help="approximate shared prefix size")
        cmd.add_argument("--repeats", type=int, default=3, help="requests after the warm-up that reuse the prefix")
        cmd.add_argument("--max-tokens", type=int, default=64, help="output cap per request (reasoning counts)")
    run = sub.choices["run"]
    run.add_argument("--approve-spend-usd", type=Decimal, required=True, help="refuse if the worst case exceeds this")
    run.add_argument("--delay", type=float, default=3.0, help="seconds between requests")
    run.add_argument("--base-url", default=DEFAULT_BASE_URL)
    run.add_argument("--out", type=Path, required=True, help="result JSON (redacted; see audit/ofox/README.md)")
    rec = sub.add_parser("reconcile")
    source = rec.add_mutually_exclusive_group(required=True)
    source.add_argument("--results", type=Path, help="JSON written by `run`")
    source.add_argument("--published-ledger", type=Path, help="Ofox's published bundle (tests/fixtures/ofox/...)")
    rec.add_argument(
        "--activity-csv", type=Path, help="Activity rows: model,uncached_input,cache_read,output,actual_usd"
    )
    rec.add_argument("--json", type=Path, help="also write the report as JSON")
    return parser


def main(argv: Optional[Sequence[str]] = None, *, transport: Transport = urllib_transport) -> int:
    args = _parser().parse_args(argv)
    if args.command in ("plan", "run"):
        if args.repeats < 1 or args.prefix_tokens < 1_100 or args.max_tokens < 1:
            raise SystemExit("need --repeats >= 1, --prefix-tokens >= 1100 (cacheable) and --max-tokens >= 1")
        requests = build_requests(args.model, args.prefix_tokens, args.repeats, args.max_tokens)
        worst = worst_case_usd(requests, model=args.model)
        print(f"{len(requests)} requests to {args.model}; worst-case spend ${worst.quantize(Decimal('0.000001'))}")
        if args.command == "plan":
            print(json.dumps([r["name"] for r in requests]))
            return 0
        if worst > args.approve_spend_usd:
            raise SystemExit(f"refusing: worst case ${worst} exceeds --approve-spend-usd {args.approve_spend_usd}")
        key = next((os.environ[v] for v in KEY_VARIABLES if os.environ.get(v)), None)
        if not key:
            raise SystemExit(f"Unverified: set one of {', '.join(KEY_VARIABLES)} to run against Ofox")
        results = execute(OfoxClient(key, args.base_url, transport), requests, model=args.model, delay=args.delay)
        results["started_utc"] = results["requests"][0]["utc"] if results["requests"] else None
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        hits = sum(1 for r in results["requests"] if r["cache_hit"])
        print(f"wrote {args.out}; cache hits: {hits} of {len(results['requests'])}")
        return 0 if all(r["http_status"] == 200 for r in results["requests"]) else 1

    if args.published_ledger:
        results, activity = published_ledger_results(args.published_ledger)
    else:
        results = json.loads(args.results.read_text(encoding="utf-8"))
        activity = []
    if args.activity_csv:
        activity = _activity_rows(args.activity_csv)
    report = reconcile_results(results, activity)
    print(render_markdown(report), end="")
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    verdicts = [e.get("finding", {}).get("verdict") for e in report["requests"]]
    return 1 if "discrepancy" in verdicts else 0


if __name__ == "__main__":
    sys.exit(main())
