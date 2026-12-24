"""The cohort strategy's rules this plugin publishes under, reached in one place.

The rung means, the ``_mean`` / ``_mean_partial`` naming and the zero-filled metric set are
owned by ``DiffusionTrainingStrategy`` and have no public seam yet, so every private read
of them is here and nowhere else in the plugin.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from spectramr.core.cascade_levels import CASCADING_LEVELS

__all__ = [
    "cohort_only_metrics",
    "scores_the_default_cascade",
    "stamp_cohort_means",
    "zf_baseline_metrics",
]


def _cohort_strategy() -> type:
    # Owner: DiffusionTrainingStrategy (infrastructure/training/strategies/diffusion.py); imported late, it is heavy.
    from spectramr.infrastructure.training.strategies.diffusion import DiffusionTrainingStrategy

    return DiffusionTrainingStrategy


def scores_the_default_cascade(levels: Sequence[int | float]) -> bool:
    """Whether ``levels`` are exactly the default cascade, in any order, so ``_mean`` may be used.

    Deliberately stricter than the cohort's "every declared level evaluated": a narrower
    declared ladder must not publish under the cohort's 2/8/32 mean key.
    """
    return sorted(levels) == sorted(CASCADING_LEVELS)


def stamp_cohort_means(
    flat: dict[str, float], levels: Sequence[int | float], bases: Iterable[str]
) -> None:
    """The cohort's ``val_<m>_mean`` and ``val_hfen_vs_zf_mean``, ``_mean_partial`` when incomplete."""
    complete = scores_the_default_cascade(levels)
    owner = _cohort_strategy()
    owner._stamp_accel_mean(flat, list(levels), list(bases), complete=complete)
    owner._stamp_zf_normalised_mean(flat, list(levels), complete=complete)


def zf_baseline_metrics() -> tuple[str, ...]:
    """The metrics the cohort scores the zero-filled measurement on."""
    return tuple(_cohort_strategy()._ZF_BASELINE_METRICS)


def cohort_only_metrics(names: Iterable[str]) -> list[str]:
    """Names that need the diffusion strategy's measurement context and score NaN here."""
    from spectramr.core.metrics.registry import MetricsRegistry

    return sorted(
        n for n in names if MetricsRegistry.is_registered(n) and MetricsRegistry.needs_context(n)
    )
