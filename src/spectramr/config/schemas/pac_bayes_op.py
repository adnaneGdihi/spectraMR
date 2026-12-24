"""Declarations of the ``pac_bayes`` checkpoint operation (R5 PAC-Bayes certificate).

Source 0 is the posterior mean w_Q, source 1 the prior mean w_P.
Do not add ``from __future__ import annotations``: the models are read at runtime.
"""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class PACBayesOpConfig(BaseModel):
    """The block of the operation YAML; every knob is read by the operation and stamped."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    delta: float = Field(default=0.05, gt=0.0, lt=1.0)
    tv_tolerance_tau: float = Field(default=0.05, gt=0.0, le=1.0)
    loss_bound_M: float = Field(default=1.0, gt=0.0)  # noqa: N815
    kl_estimator: Literal["isotropic_gaussian"] = Field(default="isotropic_gaussian")
    posterior_sigma: float = Field(default=1.0e-3, gt=0.0)
    prior_sigma: float = Field(default=1.0e-3, gt=0.0)
    num_mc_samples: int = Field(
        default=8, ge=1, description="Weight draws w ~ Q for the Gibbs risk."
    )
    mc_delta: float = Field(default=0.01, gt=0.0, lt=1.0, description="Confidence of the MC mean.")
    risk_loss: Literal["nmse"] = Field(default="nmse")
    loss_out_of_range: Literal["raise", "truncate"] = Field(default="raise")
    independence_unit: Literal["subject", "sample"] = Field(default="subject")
    seed: int = Field(..., ge=0, description="Seed of the Monte-Carlo weight draws.")
    weight_part: Literal["generator"] = Field(default="generator")

    @model_validator(mode="after")
    def _mc_delta_below_delta(self) -> "PACBayesOpConfig":
        if self.mc_delta >= self.delta:
            raise ValueError("pac_bayes.mc_delta must be smaller than delta.")
        return self


class PACBayesReport(BaseModel):
    """The certificate and what it was computed from (written to the operation report)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    certificate: dict[str, Any]
    weights_sha256: str
    prior_weights_sha256: str
    weight_part: str
    seed: int
    calibration_manifest_sha256: str
