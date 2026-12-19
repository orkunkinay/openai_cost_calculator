"""Mistral AI: official API pricing page (server-rendered HTML).

``mistral.ai/pricing/api/`` has one table per model family (generalist, OCR,
audio, embedding, ...) with columns ``Model | Input | Cached input | Output``
in USD per million tokens; ``-`` means the model has no such price.  Rows
priced per page or per minute are skipped.  Service-wide modifiers are stated
once on the page and parsed strictly:

* ``Regional inference (+10%)`` -> ``region="eu"`` prices at 110%;
* ``Batch ... at half price`` -> batch prices at 50%.  The current page shows
  batch prices only behind a client-side tab, so without that sentence no
  batch prices are generated and the checked-in ones are kept.

If the regional sentence stops matching, those prices are not generated and
the run is flagged.  The page shows display names only, so API ids are slugs
of them plus the ``-latest`` aliases in :data:`LATEST_ALIASES` - a small,
hand-maintained table because Mistral moves ``-latest`` pointers between
releases.
"""

from __future__ import annotations

import re
from decimal import Decimal
from typing import Dict, List, Optional

from ...catalog.model import ModelPricing, Source
from ..base import Fetcher, SourceResult
from ..text import html_tables, html_text, parse_money, slugify
from .common import present, price_set, scale

URL = "https://mistral.ai/pricing/api/"
SOURCE = Source(id="mistral-pricing-page", kind="official_docs", url=URL, description="Mistral AI API pricing page")

LATEST_ALIASES: Dict[str, tuple] = {
    "mistral-medium-3-5": ("mistral-medium-latest", "mistral-medium-3.5"),
    "mistral-small-4": ("mistral-small-latest",),
    "mistral-large-4": ("mistral-large-latest",),
    "mistral-large-3": (),
    "codestral": ("codestral-latest",),
    "ministral-3-3b": ("ministral-3b-latest",),
    "ministral-3-8b": ("ministral-8b-latest",),
    "ministral-3-14b": ("ministral-14b-latest",),
    "mistral-embed": ("mistral-embed-latest",),
    "codestral-embed": ("codestral-embed-latest",),
}

_FIRST_PARTY = ("mistral", "ministral", "codestral", "devstral", "magistral", "pixtral", "voxtral", "leanstral")
_BATCH = re.compile(r"Batch\s*High-volume processing, at half price", re.I)
_REGIONAL = re.compile(r"Regional inference\s*\(?\+(?P<pct>\d+)%")
_PER_UNIT = re.compile(r"\d\s*/\s*\S")  # "$4 /1000 Pages", "$0.0035 /Min", "$13 /M Chars"


def _price(cell: str) -> Optional[Decimal]:
    """``"$0.1"`` -> 0.1; ``"-"`` -> None; raises ValueError for anything else."""
    return parse_money(cell)


def model_id(display_name: str) -> str:
    """ "Ministral 3 (8B)" -> "ministral-3-8b"."""
    return slugify(display_name)


def parse(document: str) -> SourceResult:
    result = SourceResult()
    text = " ".join(html_text(document).split())
    batch = _BATCH.search(text)
    regional = _REGIONAL.search(text)
    if regional is None:
        result.issue("regional inference pricing rule not found; those prices were not generated")
    if batch is None:
        result.note("batch pricing is not stated on the page; batch prices were not generated")

    for table in html_tables(document):
        input_col, output_col, cached_col = table.column("input"), table.column("output"), table.column("cached input")
        if input_col is None or output_col is None:
            continue  # moderation and self-hosted tables carry no token prices
        for row in table.rows:
            if len(row) <= max(input_col, output_col):
                continue
            name = row[0]
            if any(_PER_UNIT.search(c) for c in row[1:]):
                continue  # per page / minute / character, outside the token model
            try:
                rates = {"input": _price(row[input_col]), "output": _price(row[output_col])}
                if cached_col is not None and cached_col < len(row):
                    rates["cached_input"] = _price(row[cached_col])
            except ValueError as exc:
                result.issue(f"unrecognized price in row {row!r}: {exc}", slugify(name))
                continue
            rates = {k: v for k, v in rates.items() if v is not None}
            if "input" not in rates:
                continue
            mid = model_id(name)
            sets = [price_set(rates)]
            if batch:
                sets.append(price_set(scale(rates, Decimal("0.5")), service_tier="batch"))
            if regional:
                factor = 1 + Decimal(regional.group("pct")) / 100
                sets += [
                    price_set(
                        scale(dict(s.rates), factor),
                        service_tier=s.conditions.get("service_tier", "standard"),
                        region="eu",
                    )
                    for s in list(sets)
                    if s is not None
                ]
            first_party = name.lower().startswith(_FIRST_PARTY)
            result.add(
                ModelPricing(
                    id=mid,
                    prices=present(sets),
                    source=SOURCE.id,
                    vendor="mistral" if first_party else None,
                    canonical_id=f"mistral/{mid}" if first_party else None,
                    display_name=name,
                    aliases=LATEST_ALIASES.get(mid, ()),
                )
            )
    if not result.models:
        result.issue("no priced models found; the page layout may have changed")
    return result


class MistralSource:
    provider = "mistral"
    source = SOURCE

    def fetch(self, fetcher: Fetcher) -> SourceResult:
        return parse(fetcher.get_text(URL))
