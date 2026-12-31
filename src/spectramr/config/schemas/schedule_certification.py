"""``undersampling.certification``: offline estimates the schedule witnesses judge a ladder on.

The increment, reach and tangential defect of a level need embeddings of the data
(``core/metrics/manifold_diagnostics.py``), so no config surface can compute them. They are
measured once and declared here; ``schedule.step_to_reach_cap`` and
``schedule.tangential_defect_margin`` read them. They never change the forward process.
"""

from __future__ import annotations

from pydantic import Field, FiniteFloat, StrictInt

from spectramr.config.schemas.strictness import StrictSchema

__all__ = ["CertifiedLevelConfig", "ScheduleCertificationConfig"]


class CertifiedLevelConfig(StrictSchema):
    """The estimates of one ladder level, all from the same estimation law."""

    t: StrictInt = Field(ge=0, description="Timestep of the level.")
    delta_hat: FiniteFloat = Field(ge=0, description="Estimated step of the level.")
    tau_hat: FiniteFloat = Field(
        gt=0, description="Estimated reach. The witness caps kappa = delta_hat / tau_hat at 1/2."
    )
    theta_hat: FiniteFloat | None = Field(
        default=None,
        ge=0,
        description="Estimated tangential defect; contraction needs theta_hat < 1 - kappa.",
    )


class ScheduleCertificationConfig(StrictSchema):
    """Measured per-level estimates of the acceleration ladder."""

    per_level: tuple[CertifiedLevelConfig, ...] = Field(
        min_length=1, description="One entry per certified level."
    )
