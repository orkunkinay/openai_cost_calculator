"""Compare a calculated estimate with what a provider actually debited.

Provider-agnostic and free of I/O, so every provider's validation harness can
reuse it and it can be unit-tested exhaustively.  Two facts drive the design:

* A debit is only known to its **display precision**.  ``0.00100544`` shown
  with 8 decimals means the true charge lies in ``[0.001005435, 0.001005445]``.
  A match is therefore "the estimate lies inside that interval", never an
  equality between rounded numbers, and a balance that moves in steps of
  ``0.0001`` can be *inconclusive* for a request costing a fraction of that.
* An estimate may be **incomplete**: the library refuses to total usage that
  includes a dimension with an unverified rate (``UnpricedUsageError``).  The
  debit then cannot confirm the estimate, but when exactly one dimension is
  unpriced it determines that dimension's rate to within an interval, which
  can be compared with any candidate rate (a published but unconfirmed price,
  zero, the uncached rate, ...).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Dict, Mapping, Optional, Sequence, Tuple

PER_MILLION = Decimal(1_000_000)


@dataclass(frozen=True)
class Debit:
    """An observed charge.  ``resolution`` is one unit of its last displayed digit."""

    amount: Decimal
    resolution: Decimal
    source: str

    def __post_init__(self) -> None:
        if not self.amount.is_finite() or not self.resolution.is_finite() or self.resolution <= 0:
            raise ValueError("debit amount must be finite and resolution positive")

    @property
    def interval(self) -> Tuple[Decimal, Decimal]:
        half = self.resolution / 2
        return self.amount - half, self.amount + half

    @classmethod
    def from_text(cls, text: str, source: str) -> "Debit":
        """``"0.00100544"`` -> amount with resolution ``1e-8`` (from the digits shown)."""
        amount = Decimal(text.strip())
        exponent = amount.as_tuple().exponent
        if not isinstance(exponent, int):
            raise ValueError(f"not a finite amount: {text!r}")
        return cls(amount, Decimal(1).scaleb(min(exponent, 0)), source)


@dataclass(frozen=True)
class Estimate:
    """The library's result for one request: exact, or a subtotal plus unpriced quantities."""

    known_subtotal: Decimal
    exact: bool
    #: dimension -> quantity, for dimensions whose rate is unverified.
    unpriced: Mapping[str, int] = field(default_factory=dict)

    @property
    def total(self) -> Optional[Decimal]:
        return self.known_subtotal if self.exact else None


@dataclass(frozen=True)
class Finding:
    verdict: str  # "match" | "discrepancy" | "implied_rate" | "inconclusive"
    explanation: str
    difference: Optional[Decimal] = None
    #: For "implied_rate": the unpriced dimension and its rate interval (USD per 1M units).
    dimension: Optional[str] = None
    rate_interval: Optional[Tuple[Decimal, Decimal]] = None
    #: candidate name -> whether the debit is consistent with it.
    candidates: Dict[str, bool] = field(default_factory=dict)


def combine(estimates: Sequence[Estimate]) -> Estimate:
    """Sum several requests' estimates (for debits observed only in aggregate)."""
    unpriced: Dict[str, int] = {}
    for estimate in estimates:
        for dimension, quantity in estimate.unpriced.items():
            unpriced[dimension] = unpriced.get(dimension, 0) + quantity
    return Estimate(
        known_subtotal=sum((e.known_subtotal for e in estimates), Decimal(0)),
        exact=all(e.exact for e in estimates),
        unpriced=unpriced,
    )


def reconcile(
    estimate: Estimate,
    debit: Debit,
    *,
    candidates: Optional[Mapping[str, Decimal]] = None,
    unit_size: Decimal = PER_MILLION,
    max_relative_width: Decimal = Decimal("0.25"),
) -> Finding:
    """Explain ``debit`` in terms of ``estimate``.

    ``candidates`` are rates (USD per ``unit_size`` units) to test for the
    single unpriced dimension.  An implied-rate interval wider than
    ``max_relative_width`` of its midpoint (or of the largest candidate) is
    reported as inconclusive: the debit's precision cannot tell candidates apart.
    """
    candidates = dict(candidates or {})
    low, high = debit.interval
    if estimate.exact:
        assert estimate.total is not None
        difference = debit.amount - estimate.total
        if low <= estimate.total <= high:
            return Finding(
                "match",
                f"estimate {estimate.total} lies within the debit's display precision "
                f"[{low}, {high}] from {debit.source}",
                difference,
            )
        return Finding(
            "discrepancy",
            f"debit {debit.amount} (+/- {debit.resolution / 2}) differs from the estimate {estimate.total} "
            f"by {difference}; possible causes: a different rate applied to this account or time, a fee or "
            "tax not in the published rates, usage billed differently from what the response reported, "
            "or other traffic in the same debit",
            difference,
        )

    if high < estimate.known_subtotal:
        return Finding(
            "discrepancy",
            f"debit {debit.amount} is below the {estimate.known_subtotal} charged for the priced dimensions alone: "
            "a priced rate differs from what was billed",
            debit.amount - estimate.known_subtotal,
        )
    if len(estimate.unpriced) != 1:
        return Finding(
            "inconclusive",
            f"{len(estimate.unpriced)} unpriced dimensions ({', '.join(sorted(estimate.unpriced))}) share one "
            "debit; their rates cannot be separated",
        )
    ((dimension, quantity),) = estimate.unpriced.items()
    if quantity <= 0:  # pragma: no cover - Estimate never records zero quantities from the library
        return Finding("inconclusive", f"no {dimension} units to infer a rate from")
    to_rate = unit_size / quantity
    rate_low = max(Decimal(0), (low - estimate.known_subtotal) * to_rate)
    rate_high = (high - estimate.known_subtotal) * to_rate
    consistent = {name: rate_low <= rate <= rate_high for name, rate in candidates.items()}
    scale = max([(rate_low + rate_high) / 2, *candidates.values()], default=Decimal(0))
    width = rate_high - rate_low
    if scale > 0 and width > max_relative_width * scale:
        return Finding(
            "inconclusive",
            f"the debit's precision ({debit.resolution}) only bounds the {dimension} rate to "
            f"[{rate_low:.6g}, {rate_high:.6g}] per {unit_size:,} units over {quantity:,} units; "
            "use more cached tokens or a more precise debit",
            dimension=dimension,
            rate_interval=(rate_low, rate_high),
            candidates=consistent,
        )
    matching = sorted(name for name, ok in consistent.items() if ok)
    return Finding(
        "implied_rate",
        f"debit implies a {dimension} rate in [{rate_low:.6g}, {rate_high:.6g}] per {unit_size:,} units "
        f"over {quantity:,} units; consistent candidates: {', '.join(matching) or 'none'}",
        dimension=dimension,
        rate_interval=(rate_low, rate_high),
        candidates=consistent,
    )
