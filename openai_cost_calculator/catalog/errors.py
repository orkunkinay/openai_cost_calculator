"""Exception hierarchy for provider-agnostic pricing.

All errors derive from :class:`PricingError` (a ``ValueError``) so callers can
catch one type, while tests and applications can still distinguish the
failure modes that need different handling (an unknown model is usually a
configuration problem; a missing rate means the catalog cannot price a usage
dimension the provider reported).
"""

from __future__ import annotations

from decimal import Decimal
from typing import TYPE_CHECKING, Iterable, Mapping, Sequence, Tuple

if TYPE_CHECKING:  # pragma: no cover
    from .costing import LineItem


class PricingError(ValueError):
    """Base class for every provider-agnostic pricing failure."""


class CatalogValidationError(PricingError):
    """Pricing data is malformed or internally inconsistent."""


class UnknownProviderError(PricingError):
    def __init__(self, provider: str, known: Iterable[str]) -> None:
        self.provider = provider
        self.known = tuple(sorted(known))
        super().__init__(f"unknown provider {provider!r}; supported providers: {', '.join(self.known)}")


class ProviderNotEnabledError(PricingError):
    """The provider is experimental and the caller has not opted in to it."""

    def __init__(self, provider: str, display_name: str, reason: str, env_var: str) -> None:
        self.provider = provider
        self.reason = reason
        super().__init__(
            f"provider {provider!r} ({display_name}) is experimental and disabled by default: {reason} "
            f"To price with it anyway, call openai_cost_calculator.enable_experimental_provider({provider!r}) "
            f"or set {env_var}={provider}."
        )


class UnknownModelError(PricingError):
    def __init__(self, provider: str, model: str, suggestions: Sequence[str] = ()) -> None:
        self.provider = provider
        self.model = model
        self.suggestions = tuple(suggestions)
        hint = f"; did you mean: {', '.join(self.suggestions)}?" if self.suggestions else ""
        super().__init__(f"no pricing for model {model!r} on provider {provider!r}{hint}")


class AmbiguousModelError(PricingError):
    def __init__(self, provider: str, model: str, candidates: Sequence[str]) -> None:
        self.provider = provider
        self.model = model
        self.candidates = tuple(candidates)
        super().__init__(
            f"model {model!r} on provider {provider!r} is ambiguous; use one of: {', '.join(self.candidates)}"
        )


class PricingUnavailableError(PricingError):
    """The model is known but no price applies to the requested conditions."""


class MissingRateError(PricingError):
    """Usage includes a dimension the resolved price set does not price."""


class UnpricedUsageError(MissingRateError):
    """Usage includes a dimension whose rate is known to be billed but unverified.

    No accurate total exists, so none is returned.  The error carries what *is*
    known, for callers that want to report it explicitly as incomplete:

    * ``known_subtotal`` - the exact cost of the priced dimensions only.  With
      non-negative rates it is a lower bound on the true cost, not an estimate
      of it;
    * ``items`` - the priced line items making up ``known_subtotal``;
    * ``unpriced`` - each unpriced dimension and its quantity.
    """

    def __init__(
        self,
        message: str,
        *,
        known_subtotal: Decimal,
        items: Tuple["LineItem", ...],
        unpriced: Mapping[str, int],
    ) -> None:
        super().__init__(message)
        self.known_subtotal = known_subtotal
        self.items = items
        self.unpriced = dict(unpriced)


class UsageError(PricingError):
    """Usage counts are malformed (negative, non-integer, inconsistent)."""
