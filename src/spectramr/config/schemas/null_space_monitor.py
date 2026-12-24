"""The null-space monitor knob of SPEC-LIFECYCLE-001 S4: ``metrics.null_space_monitor.threshold``."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

#: The registered metric the alert reads; a constant, not a knob.
NULL_SPACE_METRIC = "unobservable_output_fraction"


class NullSpaceMonitorConfig(BaseModel):
    """Above ``threshold`` the pooled null-space fraction logs ERROR; training never stops."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    threshold: float = Field(gt=0.0, le=1.0, description="Alert when pooled nu exceeds this.")


def check_null_space_threshold_declared(metrics: dict[str, Any]) -> None:
    """Raise ``ValueError`` when ``null_space_monitor`` is set without the metric in ``compute``.

    Cost class: host-side once per run.
    """
    if metrics.get("null_space_monitor") is not None and NULL_SPACE_METRIC not in (
        metrics.get("compute") or ()
    ):
        raise ValueError(
            f"metrics.null_space_monitor.threshold is set but {NULL_SPACE_METRIC!r} is not in "
            "metrics.compute: the alert would read a column that is never computed."
        )
