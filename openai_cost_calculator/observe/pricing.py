"""Price a :class:`UsageEvent` with the existing engine and keep the evidence.

Nothing here knows a price.  ``calculate_cost`` returns the total, the line
items and where the rates came from; this module stores that answer so later
catalog updates never rewrite history.  A request the engine cannot price is
recorded as *unpriced*, never as zero.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any, Mapping, Optional

from openai_cost_calculator import calculate_cost
from openai_cost_calculator.catalog import PricingCatalog

from .events import UsageEvent

_ALIASES = re.compile(r"\[[^\]]*\]$")


def _call(
    provider: str,
    model: str,
    e: UsageEvent,
    *,
    catalog: Optional[PricingCatalog],
    cached: bool,
    overrides: Optional[Mapping[str, str]],
    source: Optional[str],
):
    kw: dict[str, Any] = {}
    if cached:
        kw.update(
            input_tokens=e.input,
            cached_input_tokens=e.cache_read,
            cache_write_tokens=e.cache_write_5m,
            cache_write_1h_tokens=e.cache_write_1h,
        )
    else:  # the same tokens as if nothing had been cached
        kw.update(input_tokens=e.input + e.cache_read + e.cache_write_5m + e.cache_write_1h)
    if overrides:
        kw.update(rate_overrides=dict(overrides), rate_source=source)
    tier = e.tier if e.tier in ("priority", "flex", "batch") else None
    return calculate_cost(
        provider,
        model,
        catalog=catalog,
        output_tokens=e.output,
        service_tier=tier,
        at=datetime.fromtimestamp(e.ts, timezone.utc) if e.ts else None,
        **kw,
    )


def price_event(
    e: UsageEvent,
    overrides: Optional[Mapping[str, str]] = None,
    override_source: Optional[str] = None,
    *,
    catalog: Optional[PricingCatalog] = None,
) -> dict[str, Any]:
    """Return storable pricing fields: cost, status, savings and provenance JSON."""
    model = _ALIASES.sub("", e.model)
    try:
        cost = _call(e.provider, model, e, catalog=catalog, cached=True, overrides=overrides, source=override_source)
    except Exception as exc:  # unknown model/provider, unsupported dimension, ...
        return {
            "cost": None,
            "status": "unpriced",
            "savings": None,
            "rate": json.dumps({"error": f"{type(exc).__name__}: {exc}"[:300]}),
        }
    savings: Optional[Decimal] = None
    if e.cache_read or e.cache_write_5m or e.cache_write_1h:
        try:
            savings = (
                _call(
                    e.provider, model, e, catalog=catalog, cached=False, overrides=overrides, source=override_source
                ).total
                - cost.total
            )
        except Exception:
            savings = None
    rate = {
        "resolved_model": cost.resolved_model,
        "source_url": cost.source_url,
        "verified_at": str(cost.verified_at) if cost.verified_at else None,
        "priced_on": str(cost.priced_on) if cost.priced_on else None,
        "conditions": {k: str(v) for k, v in dict(cost.conditions).items()} if cost.conditions else {},
        "assumptions": list(cost.assumptions),
        "overrides": {k: str(v) for k, v in dict(cost.rate_overrides).items()},
        "rate_source": cost.rate_source,
        "unit_prices": {i.dimension: str(i.unit_price) for i in cost.items},
        "items": {i.dimension: str(i.cost) for i in cost.items},  # per-dimension cost, for "why was this expensive"
    }
    return {
        "cost": cost.total,
        "status": "custom" if cost.rate_overrides else "priced",
        "savings": savings,
        "rate": json.dumps(rate, sort_keys=True),
    }
