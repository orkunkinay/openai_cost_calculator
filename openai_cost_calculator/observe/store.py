"""SQLite store for observed usage, price snapshots and display windows.

Design rules
* One row per billable request, keyed by an identity that is stable across log
  rewrites, resumes and forks, so a request is counted once.
* The price applied at observation time is stored with the row (rate JSON);
  catalog updates never rewrite history.  ``reprice`` is explicit.
* "Clear" only inserts a window marker.  Nothing is deleted except by the
  separate, confirmed ``purge`` operation.
"""

from __future__ import annotations

import os
import sqlite3
import time
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any, Iterable, Optional

from openai_cost_calculator.catalog import PricingCatalog

from .events import RequestSeen, TurnStart, UsageEvent
from .pricing import price_event
from .refresh import cached_catalog
from .sources import (
    PARSER_VERSION,
    iter_chunks,
    iter_claude_files,
    iter_codex_files,
    iter_codex_recent,
    parser_for,
)

SCHEMA = 1


PICO = 10**12  # integer units of 1e-12 USD: exact enough for any per-token price, summable in SQL


def pico(value: Any) -> Optional[int]:
    return None if value is None else int((Decimal(str(value)) * PICO).to_integral_value())


def default_db_path() -> Path:
    env = os.environ.get("OCC_OBSERVE_DB")
    if env:
        return Path(env).expanduser()
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    else:
        base = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state")
    return base / "openai-cost-calculator" / "observe.sqlite3"


@dataclass
class Totals:
    cost: Decimal = Decimal("0")
    events: int = 0
    unpriced: int = 0
    custom: int = 0
    input: int = 0
    cache_read: int = 0
    cache_write: int = 0
    output: int = 0
    savings: Decimal = Decimal("0")
    api_equivalent: int = 0
    models: dict[str, Decimal] = field(default_factory=dict)

    @property
    def complete(self) -> bool:
        return self.unpriced == 0


class Store:
    def __init__(self, path: Optional[Path] = None, *, timeout: float = 10) -> None:
        self.path = Path(path) if path else default_db_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(self.path), timeout=timeout, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self._init()

    def close(self) -> None:
        self.db.close()

    def _init(self) -> None:
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS events(
              key TEXT PRIMARY KEY, tool TEXT NOT NULL, session TEXT NOT NULL, agent TEXT, project TEXT,
              ts REAL NOT NULL, model TEXT NOT NULL, provider TEXT NOT NULL,
              input INTEGER NOT NULL, cache_read INTEGER NOT NULL, cache_write_5m INTEGER NOT NULL,
              cache_write_1h INTEGER NOT NULL, output INTEGER NOT NULL, reasoning INTEGER NOT NULL,
              tier TEXT, cost TEXT, status TEXT NOT NULL, savings TEXT, rate TEXT NOT NULL,
              basis TEXT NOT NULL, source TEXT, priced_at REAL NOT NULL, ref TEXT, cost_pico INTEGER, savings_pico INTEGER);
            CREATE TABLE IF NOT EXISTS requests(id TEXT PRIMARY KEY, session TEXT NOT NULL, ts REAL NOT NULL, model TEXT);
            CREATE INDEX IF NOT EXISTS ev_session_ts ON events(session, ts);
            CREATE INDEX IF NOT EXISTS ev_ts ON events(ts);
            CREATE INDEX IF NOT EXISTS ev_project ON events(project, ts);
            CREATE TABLE IF NOT EXISTS turns(session TEXT NOT NULL, ts REAL NOT NULL, turn_id TEXT NOT NULL,
              PRIMARY KEY(session, turn_id));
            CREATE TABLE IF NOT EXISTS sources(path TEXT PRIMARY KEY, offset INTEGER NOT NULL,
              size INTEGER NOT NULL, state TEXT NOT NULL DEFAULT '{}');
            CREATE TABLE IF NOT EXISTS windows(id INTEGER PRIMARY KEY AUTOINCREMENT, scope TEXT NOT NULL,
              ts REAL NOT NULL, label TEXT);
            CREATE TABLE IF NOT EXISTS checkpoints(name TEXT PRIMARY KEY, ts REAL NOT NULL);
            CREATE TABLE IF NOT EXISTS diagnostics(id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL,
              code TEXT NOT NULL, message TEXT NOT NULL);
            """
        )
        cols = {r[1] for r in self.db.execute("PRAGMA table_info(events)")}
        need_backfill = "cost_pico" not in cols
        for col, typ in (("ref", "TEXT"), ("cost_pico", "INTEGER"), ("savings_pico", "INTEGER")):
            if col not in cols:
                try:
                    self.db.execute(f"ALTER TABLE events ADD COLUMN {col} {typ}")
                except sqlite3.OperationalError:  # another process migrated first
                    pass
        if need_backfill:
            self._backfill_pico()
        self.db.execute("CREATE INDEX IF NOT EXISTS ev_ref ON events(ref)")
        if self.meta("schema") is None:
            self.db.execute("INSERT OR IGNORE INTO meta VALUES('schema', ?)", (str(SCHEMA),))
        if self.meta("parser") != PARSER_VERSION:
            self.rescan()
            self.set_meta("parser", PARSER_VERSION)

    def _backfill_pico(self) -> None:
        self.db.execute("BEGIN IMMEDIATE")
        for key, cost, sav in self.db.execute("SELECT key, cost, savings FROM events WHERE cost_pico IS NULL AND cost IS NOT NULL").fetchall():
            self.db.execute("UPDATE events SET cost_pico=?, savings_pico=? WHERE key=?", (pico(cost), pico(sav), key))
        self.db.execute("COMMIT")

    def rescan(self) -> None:
        """Forget read positions and turn boundaries so logs are re-parsed; events are kept (keys dedupe)."""
        self.db.execute("DELETE FROM sources")
        self.db.execute("DELETE FROM turns")

    # --- meta ---------------------------------------------------------------
    def meta(self, key: str) -> Optional[str]:
        row = self.db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row[0] if row else None

    def set_meta(self, key: str, value: str) -> None:
        self.db.execute("INSERT OR REPLACE INTO meta VALUES(?,?)", (key, value))

    def diagnose(self, code: str, message: str) -> None:
        self.db.execute("INSERT INTO diagnostics(ts,code,message) VALUES(?,?,?)", (time.time(), code, message[:400]))
        self.db.execute("DELETE FROM diagnostics WHERE id <= (SELECT MAX(id) FROM diagnostics) - 200")

    # --- ingestion ----------------------------------------------------------
    def ingest_file(self, path: Path, basis_for: Any, overrides: Any = None) -> int:
        """Read new complete lines from one log; returns events inserted/updated."""
        tool, parse = parser_for(path)
        if parse is None:
            return 0
        key = str(path)
        row = self.db.execute("SELECT offset,size,state FROM sources WHERE path=?", (key,)).fetchone()
        import json

        try:
            size = path.stat().st_size
        except OSError:
            return 0
        offset, state = (row["offset"], json.loads(row["state"])) if row else (0, {})
        if row and size < offset:  # truncated/rewritten: restart, dedupe keys protect totals
            offset, state = 0, {}
        if row and size == row["size"] and path.suffix != ".zst":
            return 0
        n = 0
        new_offset = offset
        for lines, end in iter_chunks(path, offset):
            events, turns, seen = parse(lines, key, state)
            n += self._write(events, turns, basis_for, overrides, seen)
            new_offset = end
        self.db.execute("INSERT OR REPLACE INTO sources VALUES(?,?,?,?)", (key, new_offset, size, json.dumps(state)))
        return n

    def _write(self, events: list[UsageEvent], turns: list[TurnStart], basis_for: Any, overrides: Any, seen: Optional[list[RequestSeen]] = None) -> int:
        n = 0
        self.db.execute("BEGIN IMMEDIATE")
        try:
            for t in turns:
                self.db.execute("INSERT OR IGNORE INTO turns VALUES(?,?,?)", (t.session, t.ts, t.turn_id))
            for r in seen or []:
                self.db.execute("INSERT OR IGNORE INTO requests VALUES(?,?,?,?)", (r.id, r.session, r.ts, r.model))
            for e in events:
                old = self.db.execute(
                    "SELECT output, input+cache_read+cache_write_5m+cache_write_1h+output AS tot FROM events WHERE key=?",
                    (e.key,),
                ).fetchone()
                if old and (e.output, e.total_tokens) <= (old["output"], old["tot"]):
                    continue  # already have an equal-or-more complete observation
                ov = overrides.get(e.provider, e.model) if overrides else (None, None)
                p = price_event(e, *ov) if ov and ov[0] else price_event(e)
                if p["status"] == "unpriced":
                    catalog = cached_catalog(self, e.provider)
                    if catalog:
                        p = price_event(e, *(ov or ()), catalog=catalog)
                self.db.execute(
                    "INSERT OR REPLACE INTO events(key,tool,session,agent,project,ts,model,provider,input,cache_read,cache_write_5m,"
                    "cache_write_1h,output,reasoning,tier,cost,status,savings,rate,basis,source,priced_at,ref,cost_pico,savings_pico) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        e.key, e.tool, e.session, e.agent, e.project, e.ts, e.model, e.provider, e.input,
                        e.cache_read, e.cache_write_5m, e.cache_write_1h, e.output, e.reasoning, e.tier,
                        None if p["cost"] is None else str(p["cost"]), p["status"],
                        None if p["savings"] is None else str(p["savings"]), p["rate"],
                        basis_for(e), e.source, time.time(), e.ref, pico(p["cost"]), pico(p["savings"]),
                    ),
                )
                n += 1
            self.db.execute("COMMIT")
        except Exception:
            self.db.execute("ROLLBACK")
            raise
        return n

    def refresh(self, basis_for: Any, overrides: Any = None, session: Optional[str] = None, since: float = 0.0, full: bool = False) -> int:
        """Ingest new log lines.  ``session`` limits the scan to one Claude session (fast path)."""
        n = 0
        files: Iterable[Path]
        if session:
            files = list(iter_claude_files(session))
        else:
            floor = 0.0 if full else since
            files = list(iter_claude_files(None, floor)) + list(iter_codex_files(floor))
        for p in files:
            try:
                n += self.ingest_file(p, basis_for, overrides)
            except Exception as exc:
                self.diagnose("ingest_failed", f"{p.name}: {type(exc).__name__}: {exc}")
        return n

    def codex_refresh_recent(self, basis_for: Any, overrides: Any = None, max_age: float = 3 * 86400) -> int:
        n = 0
        for p in iter_codex_recent(max(1, int(max_age // 86400))):
            try:
                n += self.ingest_file(p, basis_for, overrides)
            except Exception as exc:
                self.diagnose("ingest_failed", f"{p.name}: {exc}")
        return n

    # --- windows ------------------------------------------------------------
    def clear(self, scope: str, label: Optional[str] = None) -> float:
        ts = time.time()
        self.db.execute("INSERT INTO windows(scope,ts,label) VALUES(?,?,?)", (scope, ts, label))
        return ts

    def window_start(self, session: Optional[str]) -> float:
        row = self.db.execute(
            "SELECT MAX(ts) FROM windows WHERE scope IN ('*', ?)", (session or "*",)
        ).fetchone()
        return float(row[0] or 0.0)

    def undo_clear(self, scope: str) -> bool:
        row = self.db.execute("SELECT id FROM windows WHERE scope=? ORDER BY id DESC LIMIT 1", (scope,)).fetchone()
        if row:
            self.db.execute("DELETE FROM windows WHERE id=?", (row[0],))
        return bool(row)

    # --- queries ------------------------------------------------------------
    def totals(self, where: str = "1=1", args: tuple = ()) -> Totals:
        """Aggregate in SQL (one pass, no rows into Python)."""
        r = self.db.execute(
            "SELECT COUNT(*), COALESCE(SUM(cost IS NULL),0), COALESCE(SUM(status='custom'),0), COALESCE(SUM(input),0),"
            " COALESCE(SUM(cache_read),0), COALESCE(SUM(cache_write_5m+cache_write_1h),0), COALESCE(SUM(output),0),"
            " COALESCE(SUM(cost_pico),0), COALESCE(SUM(savings_pico),0), COALESCE(SUM(basis='api_equivalent'),0)"
            f" FROM events WHERE {where}", args).fetchone()
        t = Totals(cost=Decimal(r[7]) / PICO, events=r[0], unpriced=r[1], custom=r[2], input=r[3], cache_read=r[4], cache_write=r[5], output=r[6], savings=Decimal(r[8]) / PICO, api_equivalent=r[9])
        for model, c in self.db.execute(f"SELECT model, SUM(cost_pico) FROM events WHERE {where} AND cost IS NOT NULL GROUP BY model", args):
            t.models[model] = Decimal(c) / PICO
        return t

    GRACE = 120.0  # a request younger than this may simply still be streaming

    def unanswered(self, session: Optional[str] = None, since: float = 0.0) -> int:
        """Requests the agent sent that never reported usage (interrupted/failed): cost is a lower bound."""
        q = ("SELECT COUNT(*) FROM requests r WHERE r.ts>=? AND r.ts<? AND NOT EXISTS (SELECT 1 FROM events e WHERE e.ref=r.id)"
             + (" AND r.session=?" if session else ""))
        args = (since, time.time() - self.GRACE) + ((session,) if session else ())
        return self.db.execute(q, args).fetchone()[0]

    def turn_bounds(self, session: str) -> list[float]:
        return [r[0] for r in self.db.execute("SELECT ts FROM turns WHERE session=? ORDER BY ts", (session,))]

    def purge(self) -> int:
        n = self.db.execute("SELECT COUNT(*) FROM events").fetchone()[0]
        for t in ("events", "turns", "sources", "windows", "checkpoints"):
            self.db.execute(f"DELETE FROM {t}")
        return n

    def reprice(self, basis_for: Any, overrides: Any = None) -> int:
        """Explicitly re-price stored usage with today's catalog (changes history; opt-in)."""
        return self._price_rows(self.db.execute("SELECT * FROM events").fetchall(), overrides)

    def fill_missing(self, provider: str, overrides: Any, catalog: PricingCatalog) -> int:
        rows = self.db.execute(
            "SELECT * FROM events WHERE provider=? AND status='unpriced'", (provider,)
        ).fetchall()
        return self._price_rows(rows, overrides, catalog)

    def _price_rows(
        self, rows: Iterable[sqlite3.Row], overrides: Any, catalog: Optional[PricingCatalog] = None
    ) -> int:
        n = 0
        for r in rows:
            e = UsageEvent(r["key"], r["tool"], r["session"], r["ts"], r["model"], r["provider"], r["input"],
                           r["cache_read"], r["cache_write_5m"], r["cache_write_1h"], r["output"], r["reasoning"],
                           r["agent"], r["project"], r["tier"], r["source"])
            ov = overrides.get(e.provider, e.model) if overrides else (None, None)
            p = price_event(e, *(ov or ()), catalog=catalog)
            if catalog is not None and p["cost"] is None:
                continue
            # A streamed request may have gained tokens while the worker was pricing it.
            cursor = self.db.execute(
                "UPDATE events SET cost=?,status=?,savings=?,rate=?,priced_at=?,cost_pico=?,savings_pico=? "
                "WHERE key=? AND priced_at=?",
                (None if p["cost"] is None else str(p["cost"]), p["status"],
                 None if p["savings"] is None else str(p["savings"]), p["rate"], time.time(),
                 pico(p["cost"]), pico(p["savings"]), e.key, r["priced_at"]),
            )
            n += cursor.rowcount
        return n
