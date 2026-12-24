"""``validation.sampling.residual``: the Stage A null-space residual sampler (``SPEC_PHASE6_STAGE_A.md`` §4).

Validation-only. Under a mode other than ``none`` the cold sampler is called once per batch for
the mean ``mu``, and ``ensemble_samples`` members ``mu + r_i`` are drawn around it through the
registered scale provider and the calibration artifact of the checkpoint being graded.
"""

from __future__ import annotations

from itertools import pairwise
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

#: ``none`` plus every provider ``models/diffusion/residual_scales.py`` registers; a test pins the
#: two sets equal, since ``config`` may not import ``models``.
RESIDUAL_MODES: tuple[str, ...] = ("none", "calibrated_gaussian")


class ResidualSamplingConfigSchema(BaseModel):
    """The Stage A residual: provider, calibration artifact, SNR gate and gap buckets."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    mode: Literal["none", "calibrated_gaussian"] = Field(
        default="none",
        description=(
            "Residual scale provider. `none` (default) leaves validation as it was. "
            "`calibrated_gaussian` draws `ensemble_samples` coil-consistent members around the "
            "single-call mean with a per-cell kappa from the checkpoint's calibration artifact. "
            "Read only by kspace_cold_diffusion validation; refused at predict."
        ),
    )
    calibration: str = Field(
        default="auto",
        min_length=1,
        description=(
            "Calibration artifact path, or `auto`: `<checkpoint>.residual_calibration.json` "
            "beside the checkpoint the validate-only pass resumes from. Written by "
            "`spectramr infer --calibrate-residual`."
        ),
    )
    gate_tau: float = Field(
        default=1.0,
        gt=0,
        allow_inf_nan=False,
        description=(
            "SNR gate: ring j is open where sum|y|^2 / (sigma_s^2 n) - 1 >= gate_tau over its "
            "measured coil-bins. Must equal the artifact's."
        ),
    )
    gap_edges: tuple[int, ...] = Field(
        default=(1, 2, 4),
        min_length=1,
        description=(
            "Phase-encode gap buckets: a line closer than gap_edges[0] to a measured line is "
            "closed, the rest are bucketed at gap_edges[1:]. Must equal the artifact's."
        ),
    )

    calibrate: bool = Field(
        default=False,
        description=(
            "Set by `spectramr infer --calibrate-residual` (never by hand: -O refuses it): the "
            "validate-only pass runs on data.source.calibration_index_path, accumulates the "
            "per-cell sums around the single-call mean and writes the artifact `mode` reads. "
            "Requires mode none; the pass draws nothing."
        ),
    )

    @model_validator(mode="after")
    def _calibration_draws_nothing(self) -> ResidualSamplingConfigSchema:
        if self.calibrate and self.mode != "none":
            raise ValueError(
                f"validation.sampling.residual.calibrate fits the artifact mode={self.mode!r} "
                "would read; a calibration pass draws nothing. Leave mode at none."
            )
        return self

    @field_validator("gap_edges")
    @classmethod
    def _gap_edges_increase(cls, value: tuple[int, ...]) -> tuple[int, ...]:
        if any(e < 1 for e in value) or any(b <= a for a, b in pairwise(value)):
            raise ValueError(f"gap_edges must be strictly increasing ints >= 1, got {value!r}.")
        return value


def residual_mode(sampling: Any) -> str:
    """The declared residual mode of a ``validation.sampling`` block (``none`` when absent)."""
    mode = getattr(getattr(sampling, "residual", None), "mode", None)
    # Only a declared string names a mode: a stub or absent block is no residual.
    return mode if isinstance(mode, str) else "none"


def residual_calibrating(sampling: Any) -> bool:
    """Whether this validate-only pass fits a residual calibration artifact."""
    return getattr(getattr(sampling, "residual", None), "calibrate", None) is True


def reverse_is_stochastic(sampler_sigma: object, sampling: Any) -> bool:
    """Whether validation members differ: the one owner of that decision.

    A residual makes the members stochastic around one deterministic mean; otherwise only the
    C6 reverse noise (``sampler_sigma > 0``) does. Both at once would be two undeclared sources
    of member spread, so that raises.
    """
    try:
        sigma = 0.0 if sampler_sigma is None else float(sampler_sigma)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"sampler_sigma={sampler_sigma!r} is not a number.") from exc
    if residual_mode(sampling) != "none":
        if sigma > 0:
            raise ValueError(
                f"validation.sampling.residual.mode={residual_mode(sampling)!r} draws the "
                f"members around a deterministic mean; sampler_sigma={sigma!r} would add a second "
                "source of spread. Set model.model_kwargs.sampler_sigma to 0."
            )
        return True
    return sigma > 0


__all__ = [
    "RESIDUAL_MODES",
    "ResidualSamplingConfigSchema",
    "residual_calibrating",
    "residual_mode",
    "reverse_is_stochastic",
]
