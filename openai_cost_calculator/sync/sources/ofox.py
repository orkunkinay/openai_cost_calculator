"""Ofox Hosted: OfoxAI's machine-readable documentation (``llms-full.txt``).

OfoxAI is a gateway with two routes to the same upstream models, billed
differently: *Ofox Standard* (``deepseek/...``, ``moonshotai/...``) and *Ofox
Hosted* (the ``ofox/`` namespace, sold below the developer's direct rate).
This source prices only the Hosted route.

Why this document, and not the alternatives (evidence in ``audit/ofox/``):

* ``https://ofox.ai/hosted`` is the human-readable offer page.  It shows the
  same uncached-input and output rates, but is a client-rendered app.
* ``https://api.ofox.ai/v1/models`` returns OpenRouter-style ``pricing``, but
  for ``ofox/`` models those are the **list** (direct-developer) prices, not
  the Hosted rates actually charged.  Parsing it would overstate Hosted costs
  by up to 2.5x.
* ``llms-full.txt`` restates every model page as Markdown: per model, a
  ``- Pricing (as of DATE): Ofox configured rate: Input $X per 1M tokens (list price $Y); ...`` line,
  plus a per-vendor pricing table.  Both must agree, including the route when given.

Which rates are applied: only uncached input and output.  The Hosted page
says its rates exclude "cache, tool calls or taxes", and Ofox asked (2026-12)
that cached billing stay pending until verified.  Every other dimension is
therefore emitted as *unpriced* (:attr:`PriceSet.unpriced`) even where the
document publishes a figure; such figures are reported as notes, so the
evidence stays visible in every sync report without reaching the catalog.
"""

from __future__ import annotations

import re
from decimal import Decimal
from typing import Dict, List, Optional, Tuple

from ...catalog.model import ModelPricing, Source
from ..base import Fetcher, SourceResult
from ..text import markdown_tables, parse_money
from .common import present, price_set

URL = "https://ofox.ai/llms-full.txt"
HOSTED_PAGE = "https://ofox.ai/hosted"
SOURCE = Source(
    id="ofox-llms-full",
    kind="official_docs",
    url=URL,
    description=f"OfoxAI machine-readable docs: Ofox Hosted (ofox/...) rates, also shown at {HOSTED_PAGE}",
)

HOSTED_PREFIX = "ofox/"

#: Dimensions whose Ofox Hosted rate is withheld until billing is verified.
#: Remove a dimension here (and regenerate the data) only with the evidence
#: described in ``docs/providers/ofox.md``; the change then shows up in the
#: sync diff as ``unpriced [...] -> [...]`` plus the newly applied rate.
PENDING_VERIFICATION = frozenset({"cached_input", "cache_write", "cache_write_1h", "web_search"})

# Legacy documents identify charged prices globally. Newer ones label each route.
CHARGED_RATE_RULE = "Prices shown are the rate actually charged."

ROUTE_RULE = "Billing is pay-as-you-go, using the configured price for the selected provider route"
HOSTED_ROUTE = "Ofox configured rate"

_LABELS: Dict[str, Tuple[str, str]] = {
    # label (lower case) -> (dimension, required unit)
    "input": ("input", "1M tokens"),
    "output": ("output", "1M tokens"),
    "cache read": ("cached_input", "1M tokens"),
    "cache write": ("cache_write", "1M tokens"),
    "cache write (5 min)": ("cache_write", "1M tokens"),
    "cache write (1 hour)": ("cache_write_1h", "1M tokens"),
    "web search": ("web_search", "request"),
}

_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*$")
_PRICING = re.compile(r"^- Pricing \(as of (?P<date>\d{4}-\d{2}-\d{2})\):\s*(?P<parts>.+)$")
_MODEL_ID = re.compile(r"^- Model ID: `(?P<id>[^`]+)`\s*$")
_PART = re.compile(
    r"^(?P<label>[A-Za-z][A-Za-z ()0-9]*?) \$(?P<price>\d[\d,]*(?:\.\d+)?) per (?P<unit>1M tokens|[a-z]+)"
    r"(?: \(list price \$(?P<list>\d[\d,]*(?:\.\d+)?)\))?$"
)


def _sections(text: str) -> Dict[str, List[str]]:
    """Lines under each ``## ofox/<id>`` heading, up to the next heading of any level."""
    sections: Dict[str, List[str]] = {}
    current: Optional[str] = None
    for line in text.splitlines():
        heading = _HEADING.match(line)
        if heading:
            title = heading.group(2)
            current = title if len(heading.group(1)) == 2 and title.startswith(HOSTED_PREFIX) else None
            if current is not None:
                sections.setdefault(current, [])
            continue
        if current is not None:
            sections[current].append(line)
    return sections


def _first_price(cell: str) -> Optional[Decimal]:
    """``"$0.12 (list $0.30)"`` -> ``Decimal("0.12")`` (the charged rate)."""
    return parse_money(re.sub(r"\s*\(list \$[\d.,]+\)\s*$", "", cell))


def _table_rates(
    text: str, result: SourceResult, routed: bool
) -> Dict[str, Tuple[Optional[Decimal], Optional[Decimal]]]:
    rates: Dict[str, Tuple[Optional[Decimal], Optional[Decimal]]] = {}
    for table in markdown_tables(text):
        if not any(h.lower() == "ofox token pricing" for h in table.headings):
            continue
        route_col = table.column("Route")
        if routed and route_col is None:
            result.issue("Ofox token pricing table is missing the Route column")
            continue
        model_col = table.column("Model")
        input_col, output_col = table.column("Input $/1M"), table.column("Output $/1M")
        if model_col is None or input_col is None or output_col is None:
            result.issue(f"Ofox token pricing table has unexpected columns {table.header}")
            continue
        for row in table.rows:
            model_id = row[model_col].strip("` ")
            if route_col is not None and row[route_col] != HOSTED_ROUTE:
                continue
            if model_id in rates:
                result.issue("duplicate Ofox pricing rows", model_id)
                rates[model_id] = (None, None)
                continue
            try:
                rates[model_id] = (_first_price(row[input_col]), _first_price(row[output_col]))
            except ValueError as exc:
                result.issue(f"unparseable pricing-table cell: {exc}", model_id)
    return rates


def _parse_section(model_id: str, lines: List[str], result: SourceResult, routed: bool) -> Optional[ModelPricing]:
    declared = next((m.group("id") for m in map(_MODEL_ID.match, lines) if m), None)
    if declared != model_id:
        result.issue(f"section heading and Model ID line disagree ({declared!r})", model_id)
        return None
    pricing = [m for m in map(_PRICING.match, lines) if m]
    if len(pricing) != 1:
        result.issue(f"expected one 'Pricing (as of ...)' line, found {len(pricing)}", model_id)
        return None
    as_of = pricing[0].group("date")
    rates: Dict[str, Decimal] = {}
    parts = pricing[0].group("parts")
    if routed:
        prefix = f"{HOSTED_ROUTE}: "
        if not parts.startswith(prefix):
            result.issue("expected the Ofox configured rate on the pricing line", model_id)
            return None
        parts = parts.removeprefix(prefix)
    for part in (p.strip() for p in parts.split(";")):
        match = _PART.match(part)
        known = _LABELS.get(match.group("label").lower()) if match else None
        if match is None or known is None:
            result.issue(f"unrecognized pricing term {part!r}; not guessing its dimension", model_id)
            return None
        dimension, unit = known
        if match.group("unit") != unit:
            result.issue(f"{part!r}: expected a price per {unit}", model_id)
            return None
        price = Decimal(match.group("price").replace(",", ""))
        if dimension in rates and rates[dimension] != price:
            result.issue(f"conflicting {dimension} prices on the pricing line", model_id)
            return None
        rates[dimension] = price
        if dimension in PENDING_VERIFICATION:
            listed = f" (list price ${match.group('list')})" if match.group("list") else ""
            result.note(
                f"published {dimension} rate ${match.group('price')}{listed} as of {as_of} withheld "
                "pending billing verification",
                model_id,
            )
    if "input" not in rates or "output" not in rates:
        result.issue("pricing line has no input and output rate", model_id)
        return None
    sets = present([price_set(rates, unpriced=PENDING_VERIFICATION)])
    return ModelPricing(id=model_id, prices=sets, source=SOURCE.id, display_name=_display_name(lines))


def _display_name(lines: List[str]) -> Optional[str]:
    """The section's first prose line is ``Name — description`` or just ``Name.``"""
    prose = next((line.strip() for line in lines if line.strip() and not line.lstrip().startswith(("-", "`"))), "")
    name = prose.split(" — ", 1)[0].strip()
    name = name[:-1] if name.endswith(".") and " — " not in prose else name
    return name if 0 < len(name) <= 60 else None


def parse(text: str) -> SourceResult:
    result = SourceResult()
    routed = ROUTE_RULE in text
    if not routed and CHARGED_RATE_RULE not in text:
        result.issue(f"neither {CHARGED_RATE_RULE!r} nor the configured route billing rule was found")
        return result
    sections = _sections(text)
    if not sections:
        result.issue(f"no '## {HOSTED_PREFIX}...' model sections found; the document layout may have changed")
        return result
    table = _table_rates(text, result, routed)
    for model_id, lines in sections.items():
        model = _parse_section(model_id, lines, result, routed)
        if model is None:
            continue
        standard = model.prices[0].rates
        listed = table.get(model_id)
        if listed is None:
            result.issue("missing from the Ofox token pricing table; cannot cross-check", model_id)
            continue
        if listed != (standard["input"], standard["output"]):
            result.issue(
                f"model section prices input/output at {standard['input']}/{standard['output']} but the "
                f"pricing table says {listed[0]}/{listed[1]}",
                model_id,
            )
            continue
        result.add(model)
    for model_id in sorted(set(table) - set(sections)):
        result.issue("listed in the Ofox token pricing table but has no model section", model_id)
    return result


class OfoxSource:
    provider = "ofox"
    source = SOURCE

    def fetch(self, fetcher: Fetcher) -> SourceResult:
        return parse(fetcher.get_text(URL))
