"""Frozen config sub-block for the no-reference (NR) metric battery.

Composed into :class:`~spectramr.config.schemas.metrics.MetricsConfigSchema` as
the ``nr`` field. It holds only what is read; the offline metrics take their tunables
from ``MetricContext.nr_params``, which no config key feeds.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class NRMetricConfig(BaseModel):
    """No-reference metric battery configuration (spec §4).

    RESEARCH MODE — the NR battery is *validation-pending* and runs ONLY in the
    offline meta-evaluation harness (``spectramr meta-evaluate --nr-battery``),
    never during training. ``enabled_metrics`` here selects the offline battery
    to validate; it is NOT consumed by the training-validation metric loop. The
    ``nr_metrics_research_mode`` audit check warns if a training config lists
    them. See docs/no_reference_metrics.rst.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    # --- research-mode marker (provenance stamp) ---------------------------
    research_mode: bool = Field(
        default=True,
        description=(
            "True while the NR battery is validation-pending. Research-mode "
            "metrics run ONLY via the offline meta-evaluate harness and are "
            "never computed during training. Flip to False only after the §8 "
            "concordance/construct-validity tiers certify the battery."
        ),
    )

    # --- which NR metrics to validate offline (registry keys) --------------
    enabled_metrics: tuple[str, ...] = Field(
        default=(),
        description=(
            "Registry keys of NR metrics for the OFFLINE meta-evaluate sweep "
            "(e.g. ('ndcr', 'hfrw', 'gri')). NOT run during training. Empty ⇒ "
            "use the use-case/CLI default battery. Validated by the "
            "nr_metrics_research_mode audit check (typo + research-mode warning)."
        ),
    )


__all__ = ["NRMetricConfig"]
