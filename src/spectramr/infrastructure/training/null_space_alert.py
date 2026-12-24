"""The null-space alert of SPEC-LIFECYCLE-001 S4, called once per validation event."""

import logging
import math
from dataclasses import dataclass
from typing import Any

from torch import Tensor

from spectramr.config.schemas.null_space_monitor import NULL_SPACE_METRIC
from spectramr.infrastructure.services.metric_keys import early_stop_monitor_candidates

logger = logging.getLogger(__name__)

NULL_SPACE_ALERT_COLUMN = "val_null_space_alert"


@dataclass(frozen=True)
class NullSpaceAlert:
    """Above ``threshold`` it logs ERROR and writes ``val_null_space_alert``; it never stops training."""

    threshold: float

    def check(self, nu: Tensor | float, epoch: int) -> dict[str, float]:
        """Pooled ``nu`` of one validation event -> ``{NULL_SPACE_ALERT_COLUMN: 0.0 | 1.0}``.

        Cost class: host-side once per validation event.
        """
        value = float(nu)
        if math.isnan(value):
            logger.warning(
                "[VAL] epoch %d: the null-space fraction is nan (no valid sample); no alert.", epoch
            )
            return {NULL_SPACE_ALERT_COLUMN: 0.0}
        alert = value > self.threshold
        if alert:
            logger.error(
                "[VAL] epoch %d: null-space fraction %.4f exceeds the threshold %.4f: the output "
                "carries energy the acquisition cannot constrain.",
                epoch,
                value,
                self.threshold,
            )
        return {NULL_SPACE_ALERT_COLUMN: float(alert)}


def null_space_alert_row(config: Any, avg_metrics: dict[str, Any], epoch: int) -> dict[str, float]:
    """The alert column for one validation pass, or ``{}`` when no monitor is declared."""
    monitor = config.metrics.null_space_monitor
    if monitor is None:
        return {}
    keys = [k for k in early_stop_monitor_candidates(NULL_SPACE_METRIC) if k in avg_metrics]
    nu = avg_metrics[keys[0]] if keys else math.nan  # absent reads as nan, which logs a warning
    return NullSpaceAlert(monitor.threshold).check(nu, epoch)
