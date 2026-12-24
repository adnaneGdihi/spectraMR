"""The image-normalization strategies and their config: what ``data.processing.normalization_type``
resolves to."""

from __future__ import annotations

import enum
from dataclasses import dataclass

#: The ``data.processing.normalization_type`` spellings this resolver can build.
#: Config vocabulary, NOT enum vocabulary — the two disagree on two members
#: (config ``standard`` is enum ``zscore``), so an error quoting the enum would
#: tell the author to write a value the schema Literal rejects.
#: ``robust_percentile`` is absent by design: it is an alias, folded to
#: ``percentile`` by the table in :meth:`NormalizationStrategy.from_string` --
#: the one licensed gap between the schema Literal and this set, and the one
#: place the fold is spelled (the builder and the predict path used to carry
#: copies; :func:`resolve_image_normalization` is what they call now).
IMPLEMENTED_NORMALIZATION_TYPES: tuple[str, ...] = (
    "none",
    "standard",
    "minmax",
    "percentile",
)


class NormalizationStrategy(str, enum.Enum):  # noqa: UP042 - str() differs under StrEnum
    """Available normalization strategies.

    ``PERCENTILE``
        Divide by a robust percentile of the magnitude.  Phase-preserving.
    ``ZSCORE``
        Zero-mean, unit-std (Gaussian whitening).
    ``MINMAX``
        Rescale to an arbitrary output range ``[out_min, out_max]``.
    ``NONE``
        Identity — return the data unchanged.
    """

    PERCENTILE = "percentile"
    ZSCORE = "zscore"
    MINMAX = "minmax"
    NONE = "none"

    @classmethod
    def from_string(cls, value: str) -> NormalizationStrategy:
        """Parse a strategy name (case-insensitive).

        Args:
            value: Strategy name string.

        Returns:
            Matching ``NormalizationStrategy`` enum member.

        Raises:
            ValueError: If *value* is not a recognised strategy name.
        """
        canonical = value.strip().lower()
        # Config-vocabulary aliases. The schema's `normalization_type` Literal
        # and this enum were named independently and disagree on two members:
        # the config says "robust_percentile" and "standard" where the enum says
        # PERCENTILE and ZSCORE. Both are resolved here rather than at each call
        # site, so the adapter is one table instead of a convention every reader
        # has to re-know — the failure mode that made a fifth SignalDomain
        # vocabulary look necessary.
        canonical = {
            "robust_percentile": "percentile",
            "standard": "zscore",
        }.get(canonical, canonical)
        try:
            return cls(canonical)
        except ValueError:
            valid = ", ".join(m.value for m in cls)
            raise ValueError(
                f"Unknown normalization strategy '{value}'. Valid options: {valid}"
            ) from None


@dataclass(frozen=True)
class NormalizationConfig:
    """Immutable configuration for a normalization pass.

    Attributes:
        strategy: Which normalisation algorithm to apply.
        percentile: Upper quantile for ``PERCENTILE`` strategy (0-1 range).
        out_range: Target output range for ``PERCENTILE`` / ``MINMAX``.
        eps: Small constant for numerical stability.
        clamp: Whether to hard-clamp output to *out_range* (``PERCENTILE`` only).
        min_scale: Minimum allowed scale factor to avoid noise amplification.
    """

    strategy: NormalizationStrategy = NormalizationStrategy.NONE
    percentile: float = 0.99
    out_range: tuple[float, float] = (0.0, 1.0)
    eps: float = 1e-8
    clamp: bool = True
    min_scale: float = 0.0
