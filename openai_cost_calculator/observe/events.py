from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class UsageEvent:
    """One billable model request observed in an agent's own log.

    Token fields are *disjoint*: ``input`` excludes cache reads and writes, the
    same convention :func:`openai_cost_calculator.calculate_cost` uses.
    """

    key: str  # dedupe identity: the same request seen twice has the same key
    tool: str  # "claude-code" | "codex"
    session: str
    ts: float
    model: str
    provider: str
    input: int = 0
    cache_read: int = 0
    cache_write_5m: int = 0
    cache_write_1h: int = 0
    output: int = 0
    reasoning: int = 0  # informational; already inside ``output``
    agent: Optional[str] = None  # subagent id / nickname, None for the main agent
    project: Optional[str] = None
    tier: Optional[str] = None
    source: Optional[str] = None
    ref: Optional[str] = None  # id of the request record this usage answers (Claude: api-request id)

    @property
    def total_tokens(self) -> int:
        return self.input + self.cache_read + self.cache_write_5m + self.cache_write_1h + self.output

    def dominates(self, other: "UsageEvent") -> bool:
        """True when this observation of the request is at least as complete."""
        return (self.output, self.total_tokens) >= (other.output, other.total_tokens)


@dataclass
class TurnStart:
    session: str
    ts: float
    turn_id: str


@dataclass
class RequestSeen:
    """A request the agent says it sent.  Without a matching UsageEvent it never reported usage
    (interrupted or failed), so the cost shown is a lower bound."""

    id: str
    session: str
    ts: float
    model: str
