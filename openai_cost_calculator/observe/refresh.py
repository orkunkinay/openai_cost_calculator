"""Background catalog refresh for status lines with missing prices."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import time
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from openai_cost_calculator.catalog import PricingCatalog, bundled_catalog
from openai_cost_calculator.catalog.io import provider_from_dict

if TYPE_CHECKING:
    from .snapshot import Snapshot
    from .store import Store

BASE = "https://raw.githubusercontent.com/orkunkinay/openai_cost_calculator/refs/heads/main/openai_cost_calculator/data/pricing"
RETRY_SECONDS = 3600


@lru_cache(maxsize=4)
def _catalog(provider: str, text: str) -> PricingCatalog:
    data = provider_from_dict(json.loads(text))
    if data.provider != provider or data.currency != "USD" or not data.models:
        raise ValueError("unexpected pricing catalog")
    return PricingCatalog([data])


def cached_catalog(store: Store, provider: str) -> Optional[PricingCatalog]:
    text = store.meta("pricing:" + provider)
    if text:
        try:
            return _catalog(provider, text)
        except (ValueError, TypeError, KeyError):
            pass
    return None


def schedule(store: Store, snap: Snapshot) -> None:
    """Claim each provider once across concurrent readers, including on failure."""
    if not (snap.session_all.unpriced or snap.day.unpriced) or os.getenv("OCC_OFFLINE") == "1":
        return
    from openai_cost_calculator import pricing

    from .snapshot import midnight

    if pricing._OFFLINE_ONLY:
        return
    try:
        rows = store.db.execute(
            "SELECT DISTINCT provider FROM events WHERE status='unpriced' AND (session=? OR ts>=?)",
            (snap.session, midnight() if snap.session else snap.window_start),
        ).fetchall()
        due = []
        now = time.time()
        for (provider,) in rows:
            if provider not in bundled_catalog().provider_ids():
                continue
            key = "pricing-check:" + provider
            if float(store.meta(key) or 0) > now - RETRY_SECONDS:
                continue
            claim = store.db.execute(
                "INSERT INTO meta VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value "
                "WHERE CAST(meta.value AS REAL)<=?",
                (key, str(now), now - RETRY_SECONDS),
            )
            if claim.rowcount:
                due.append(provider)
        if due:
            subprocess.Popen(
                [sys.executable, "-m", __name__, str(store.path.resolve()), *due],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
                cwd=str(Path(__file__).resolve().parents[2]),
            )
    except (OSError, sqlite3.Error, ValueError):
        return  # Refresh is best effort. Always render the existing totals.


def refresh(store: Store, provider: str) -> None:
    import requests

    from .config import Overrides, load_config

    if provider not in bundled_catalog().provider_ids():
        return
    overrides = Overrides(load_config().get("rates", {}))
    # A package upgrade or a new local override may already resolve the miss.
    store.fill_missing(provider, overrides, bundled_catalog())
    if not store.db.execute(
        "SELECT 1 FROM events WHERE provider=? AND status='unpriced' LIMIT 1", (provider,)
    ).fetchone():
        return
    response = requests.get(f"{BASE}/{provider}.json", timeout=8)
    response.raise_for_status()
    text = response.content.decode("utf-8")
    catalog = _catalog(provider, text)
    previous = cached_catalog(store, provider)
    if previous:
        old = previous.get(provider)
        new = catalog.get(provider)
        if old and new and old.verified_at and (not new.verified_at or new.verified_at < old.verified_at):
            return
    store.set_meta("pricing:" + provider, text)
    store.fill_missing(provider, overrides, catalog)


if __name__ == "__main__":
    from .store import Store

    db = Store(Path(sys.argv[1]))
    for name in sys.argv[2:]:
        try:
            refresh(db, name)
        except Exception as exc:
            db.diagnose("pricing_refresh", f"{name}: {type(exc).__name__}")
    db.close()
