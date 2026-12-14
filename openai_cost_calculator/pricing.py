"""
Legacy OpenAI pricing store: remote CSV -> in-memory dict (24-hour cache).

This module backs the original ``estimate_cost`` API and keeps its contract:
prices come from the repository's published ``data/gpt_pricing_data.csv``
(refreshed at most daily), local overrides always win, and offline mode uses
local overrides only.  The CSV itself is now generated from the provider
catalog (see :mod:`openai_cost_calculator.legacy`), so it is maintained by the
automated pricing sync rather than by hand.

If the CSV cannot be fetched, the last good copy is kept; without one, the
bundled catalog is used instead of failing every estimate.  A CSV that is
fetched but malformed still raises: bad data must never be used silently.

New code should prefer :func:`openai_cost_calculator.calculate_cost`, which
uses the bundled catalog directly and performs no network I/O.

Pricing CSV may contain tiered rows per (model, date) using `Minimum Tokens`.
If the column is missing, rows are treated as a single tier with minimum 0.
"""

from __future__ import annotations

import csv
import io
import logging
import math
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Tuple



class _LazyRequests:
    """Import ``requests`` on first use: it costs ~70 ms and only the optional remote
    price refresh needs it.  Attribute assignment (as tests do) still works."""

    def __getattr__(self, name):
        import requests as _requests

        return getattr(_requests, name)


requests = _LazyRequests()

logger = logging.getLogger(__name__)

_PRICING_CSV_URL = (
    "https://raw.githubusercontent.com/orkunkinay/openai_cost_calculator/refs/heads/main/data/gpt_pricing_data.csv"
)

# Existing cache for remote CSV
_CACHE: Dict[Tuple[str, str], List[dict]] | None = None
_CACHE_TS = 0
_TTL = 60 * 60 * 24  # 24h

# local, in-process overrides (tiered by minimum_tokens)
# Keys are (model_name, model_date) with YYYY-MM-DD dates.
_LOCAL_OVERRIDES: Dict[Tuple[str, str], Dict[int, dict]] = {}
_LOCK = threading.RLock()
_OFFLINE_ONLY = False  # if True, never fetch remote CSV

def _validate_date_str(date: str) -> None:
    if not isinstance(date, str):
        raise ValueError("model_date must be 'YYYY-MM-DD'")
    try:
        parsed = datetime.strptime(date, "%Y-%m-%d")
    except ValueError as exc:
        raise ValueError("model_date must be 'YYYY-MM-DD'") from exc
    if parsed.strftime("%Y-%m-%d") != date:
        raise ValueError("model_date must be 'YYYY-MM-DD'")

def _normalize_row(
    input_price: float,
    output_price: float,
    cached_input_price: Optional[float],
    *,
    minimum_tokens: int = 0,
) -> dict:
    prices = {
        "input_price": input_price,
        "output_price": output_price,
        "cached_input_price": cached_input_price,
    }
    for name, value in prices.items():
        if value is None and name == "cached_input_price":
            continue
        if isinstance(value, bool):
            raise ValueError(f"{name} must be a finite non-negative number")
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be a finite non-negative number") from exc
        if not math.isfinite(number) or number < 0:
            raise ValueError(f"{name} must be a finite non-negative number")
    if not isinstance(minimum_tokens, int) or isinstance(minimum_tokens, bool) or minimum_tokens < 0:
        raise ValueError("minimum_tokens must be a non-negative integer")
    row = {
        "input_price": float(input_price),
        "output_price": float(output_price),
        "cached_input_price": (
            float(cached_input_price) if cached_input_price is not None else None
        ),
        "minimum_tokens": int(minimum_tokens),
    }
    return row


def _coerce_minimum_tokens(raw_value: str | None) -> int:
    if raw_value is None:
        return 0
    s = str(raw_value).strip()
    if s == "":
        return 0
    value = int(s)
    if value < 0:
        raise ValueError("Minimum Tokens must be non-negative")
    return value


def _sorted_tiers(min_to_row: Mapping[int, dict]) -> List[dict]:
    return [dict(min_to_row[min_tokens]) for min_tokens in sorted(min_to_row.keys())]

def add_pricing_entry(
    model_name: str,
    model_date: str,
    *,
    input_price: float,
    output_price: float,
    cached_input_price: Optional[float] = None,
    minimum_tokens: int = 0,
    replace: bool = True,
) -> None:
    """
    Register or override a single pricing row that will be used by `load_pricing()`.
    Users call this at process start, before they estimate costs.

    Example:
        add_pricing_entry(
            "gpt-4o-mini", "2025-08-01",
            input_price=0.20, output_price=0.60, cached_input_price=0.04
        )
    """
    if not model_name or not isinstance(model_name, str):
        raise ValueError("model_name must be a non-empty string")
    _validate_date_str(model_date)
    row = _normalize_row(
        input_price,
        output_price,
        cached_input_price,
        minimum_tokens=minimum_tokens,
    )

    with _LOCK:
        key = (model_name, model_date)
        by_min = _LOCAL_OVERRIDES.setdefault(key, {})
        if not replace and minimum_tokens in by_min:
            raise KeyError(
                f"Pricing already exists for {key} at minimum_tokens={minimum_tokens}; "
                "set replace=True to override."
            )
        by_min[minimum_tokens] = row

def add_pricing_entries(
    entries: Iterable[tuple],
    *,
    replace: bool = True,
) -> None:
    """
    Bulk add. Supported tuple formats:
      - (model_name, model_date, input_price, output_price, cached_input_price)
      - (model_name, model_date, input_price, output_price, cached_input_price, minimum_tokens)
    """
    with _LOCK:
        for entry in entries:
            if len(entry) == 5:
                model_name, model_date, ip, op, cip = entry
                minimum_tokens = 0
            elif len(entry) == 6:
                model_name, model_date, ip, op, cip, minimum_tokens = entry
            else:
                raise ValueError(
                    "Each entry must be a 5-tuple or 6-tuple: "
                    "(model_name, model_date, input_price, output_price, "
                    "cached_input_price[, minimum_tokens])"
                )
            _validate_date_str(model_date)
            row = _normalize_row(ip, op, cip, minimum_tokens=minimum_tokens)
            key = (model_name, model_date)
            by_min = _LOCAL_OVERRIDES.setdefault(key, {})
            if not replace and minimum_tokens in by_min:
                raise KeyError(
                    f"Pricing already exists for {key} at minimum_tokens={minimum_tokens}; "
                    "set replace=True to override."
                )
            by_min[minimum_tokens] = row

def clear_local_pricing() -> None:
    """Remove all user-added overrides (remote CSV remains unaffected)."""
    with _LOCK:
        _LOCAL_OVERRIDES.clear()

def set_offline_mode(offline: bool = True) -> None:
    """
    If True, `load_pricing()` will NEVER fetch remote CSV—only local overrides are used.
    Useful for air-gapped or pinned environments.
    """
    global _OFFLINE_ONLY
    with _LOCK:
        _OFFLINE_ONLY = bool(offline)

# remote fetch
def _fetch_csv() -> Dict[Tuple[str, str], List[dict]]:
    resp = requests.get(_PRICING_CSV_URL, timeout=5)
    resp.raise_for_status()
    return _parse_csv(resp.text)


def _parse_csv(text: str) -> Dict[Tuple[str, str], List[dict]]:
    reader = csv.DictReader(io.StringIO(text))
    expected = [
        "Model Name",
        "Model Date",
        "Input Price",
        "Cached Input Price",
        "Output Price",
        "Minimum Tokens",
    ]
    legacy = expected[:-1]
    if reader.fieldnames not in (expected, legacy):
        raise ValueError(
            "pricing CSV columns must be: " + ", ".join(expected)
        )
    data: Dict[Tuple[str, str], Dict[int, dict]] = {}
    for row in reader:
        try:
            model_name = (row.get("Model Name") or "").strip()
            model_date = (row.get("Model Date") or "").strip()
            if not model_name:
                raise ValueError("Model Name must not be empty")
            if model_date:
                _validate_date_str(model_date)
            key = (model_name, model_date)
            minimum_tokens = _coerce_minimum_tokens(row.get("Minimum Tokens"))
            if minimum_tokens in data.get(key, {}):
                raise ValueError(
                    f"duplicate tier for {model_name!r}, {model_date!r}, "
                    f"minimum {minimum_tokens}"
                )
            cached_raw = (row.get("Cached Input Price") or "").strip()
            cached_input_price = float(cached_raw) if cached_raw else None
            parsed = _normalize_row(
                input_price=float((row.get("Input Price") or "").strip()),
                output_price=float((row.get("Output Price") or "").strip()),
                cached_input_price=cached_input_price,
                minimum_tokens=minimum_tokens,
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid pricing CSV line {reader.line_num}: {exc}") from exc
        data.setdefault(key, {})[minimum_tokens] = parsed

    if not data:
        raise ValueError("pricing CSV contains no data rows")
    missing_base = [key for key, tiers in data.items() if 0 not in tiers]
    if missing_base:
        model_name, model_date = sorted(missing_base)[0]
        raise ValueError(
            f"pricing for {model_name!r} ({model_date or 'undated'}) has no base tier"
        )
    return {key: _sorted_tiers(by_min) for key, by_min in data.items()}


def validate_pricing_file(path: str | Path) -> int:
    """Validate a pricing CSV and return its number of distinct model/date rows."""
    pricing = _parse_csv(Path(path).read_text(encoding="utf-8"))
    return len(pricing)


def load_pricing_tiered() -> Dict[Tuple[str, str], List[dict]]:
    """
    Authoritative tiered pricing map:
        - Remote CSV (cached ~24h) unless offline mode is enabled.
        - PLUS user overrides, where each (key, minimum_tokens) override wins.
    """
    global _CACHE, _CACHE_TS
    base: Dict[Tuple[str, str], List[dict]] = {}

    if not _OFFLINE_ONLY:
        now = time.time()
        if _CACHE is None or (now - _CACHE_TS) > _TTL:
            try:
                _CACHE = _fetch_csv()
            except requests.RequestException as exc:
                # Availability problems degrade gracefully; a malformed CSV
                # (ValueError) is an integrity problem and still raises.
                if _CACHE is None:
                    from .legacy import legacy_tiered_pricing

                    logger.warning("pricing CSV unavailable (%s); using the bundled catalog", exc)
                    _CACHE = legacy_tiered_pricing()
                else:
                    logger.warning("pricing CSV refresh failed (%s); keeping the cached copy", exc)
            _CACHE_TS = now
        base = {key: [dict(tier) for tier in tiers] for key, tiers in _CACHE.items()}

    with _LOCK:
        for key, local_by_min in _LOCAL_OVERRIDES.items():
            merged_by_min = {int(t["minimum_tokens"]): dict(t) for t in base.get(key, [])}
            for min_tokens, local_row in local_by_min.items():
                merged_by_min[int(min_tokens)] = dict(local_row)
            base[key] = _sorted_tiers(merged_by_min)

    return base

def bundled_rates_for_missing_model(model_name: str) -> Dict[str, List[dict]]:
    if _OFFLINE_ONLY:
        return {}
    from .legacy import legacy_tiered_pricing

    return {
        date: rows for (name, date), rows in legacy_tiered_pricing().items()
        if name == model_name
    }


def load_pricing() -> Dict[Tuple[str, str], dict]:
    """
    Backward-compatible flat pricing view.

    Returns one row per (model, date) by selecting the lowest tier (`minimum_tokens=0` if present).
    For tier-aware resolution, use `load_pricing_tiered()`.
    """
    tiered = load_pricing_tiered()
    flat: Dict[Tuple[str, str], dict] = {}
    for key, tiers in tiered.items():
        if not tiers:
            continue
        row = dict(tiers[0])
        row.pop("minimum_tokens", None)
        flat[key] = row
    return flat

def refresh_pricing() -> None:
    """
    Refresh remote CSV cache immediately. Local overrides are preserved.
    In offline mode this is a no-op for the remote side.
    """
    global _CACHE, _CACHE_TS
    if _OFFLINE_ONLY:
        return
    _CACHE = _fetch_csv()
    _CACHE_TS = time.time()
