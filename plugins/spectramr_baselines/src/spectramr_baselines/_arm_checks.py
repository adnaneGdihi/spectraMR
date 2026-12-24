"""Setup-time checks that an arm agrees with the upstream method it trains.

Each reads the frozen config and raises on a declaration this strategy would not honour,
so the disagreement is an error at setup rather than a silent knob (non-negotiable 8).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from spectramr_baselines._cohort_seam import cohort_only_metrics

__all__ = [
    "point_calibration_at_the_run",
    "reject_cohort_only_metrics",
    "reject_objective_mismatch",
]

logger = logging.getLogger(__name__)


def _metric_names(block: Any, field: str) -> list[str]:
    raw = getattr(block, field, None) if block is not None else None
    if isinstance(raw, dict):
        raw = [name for name, enabled in raw.items() if enabled]
    return [str(getattr(n, "value", n)) for n in raw or ()]


def reject_cohort_only_metrics(config: Any, strategy_name: str) -> None:
    """A metric that needs the diffusion strategy's measurement context scores NaN here."""
    names = _metric_names(getattr(config, "metrics", None), "compute")
    validation = getattr(config, "validation", None)
    names += _metric_names(getattr(validation, "scoring", None), "compute")
    refused = cohort_only_metrics(names)
    if refused:
        raise ValueError(
            f"{refused} need the cohort strategy's rung mask and measured k-space "
            f"(registered requires_measurement_context) and are NaN under "
            f"{strategy_name}. Remove them from metrics.compute / validation.scoring.compute."
        )


def declared_loss_names(config: Any) -> set[str]:
    """Enabled entries across the domain loss lists, by canonical name."""
    losses = getattr(config, "losses", None)
    if losses is None:
        return set()
    names: set[str] = set()
    for list_name in ("image_losses", "kspace_losses", "complex_losses", "latent_losses"):
        for entry in getattr(losses, list_name, None) or []:
            if getattr(entry, "enabled", True) and getattr(entry, "name", None):
                names.add(str(entry.name))
    return names


def reject_objective_mismatch(config: Any, adapter: Any) -> None:
    """An arm may not advertise an objective the upstream will not compute.

    The arms keep a declarative ``losses:`` block -- ``LossBuilder.validate`` refuses an
    empty stack at the director's step 3/6 -- but nothing in it reaches the objective here.
    Left unchecked that is an unread knob every arm believes it set. So the declaration is
    read and must AGREE: FDB minimises MSE on x_0, CDiffMR and Shen minimise L1.
    """
    declared = declared_loss_names(config)
    if not declared:
        return
    family = str(adapter.UPSTREAM_LOSS_FAMILY)
    if declared != {family}:
        raise ValueError(
            f"{type(adapter).__name__} minimises {family!r} inside its upstream "
            f"training step, but this arm declares {sorted(declared)}. The "
            "declaration does not reach the objective on this strategy, so a "
            f"disagreement is silent. Declare exactly [{family}] at weight 1.0, or "
            "train this arm on a strategy that owns its loss."
        )


def point_calibration_at_the_run(config: Any, adapter: Any) -> None:
    """Give an upstream that writes calibration to disk somewhere to write it.

    FDB's ``q_sample`` does ``np.save("w.npy")`` into the working directory on every call
    and reads it back at construction, so two runs started from the same shell would seed
    each other. Only adapters that declare the hook are touched.
    """
    if not hasattr(adapter, "set_calibration_dir"):
        return
    output_dir = getattr(getattr(config, "training", None), "output_dir", None)
    if not output_dir:
        return
    target = Path(output_dir) / "upstream_calibration"
    adapter.set_calibration_dir(target)
    logger.info("[upstream-process] %s calibration -> %s", type(adapter).__name__, target)
