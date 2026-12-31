"""``validation.scoring.change_probe``: the injected change the ``change_*`` metrics read."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

__all__ = ["ChangeProbeConfigSchema", "PairDifferenceConfigSchema"]

_STRICT = ConfigDict(extra="forbid", frozen=True)


class PairDifferenceConfigSchema(BaseModel):
    """The solve for the change between two visits, read by the ``pair_*`` metrics."""

    model_config = _STRICT

    method: str = Field(
        default="l1_wavelet", description="A spectramr_io Cartesian SENSE solver, by name."
    )
    params: dict[str, Any] = Field(
        default_factory=lambda: {"lam": 0.3},
        description="The solver's parameters; an unknown one raises.",
    )
    debias: bool = Field(
        default=True,
        description="Add back the adjoint of the residual, which undoes the shrinkage of the L1 norm.",
    )


class ChangeProbeConfigSchema(BaseModel):
    """Blobs of relative signal change added to the second repetition of each validation slice."""

    model_config = _STRICT

    relative_change: float = Field(
        default=0.1, gt=0.0, le=1.0, description="Size of the change, as a fraction of the signal."
    )
    blob_sigma_px: float = Field(
        default=3.0, gt=0.0, description="Standard deviation of each Gaussian blob, in pixels."
    )
    spacing_px: int = Field(
        default=24, ge=1, description="Grid spacing of the blobs; at least 6 * blob_sigma_px."
    )
    foreground: float = Field(
        default=0.3,
        gt=0.0,
        lt=1.0,
        description="A blob counts where the local amplitude exceeds this share of the slice's largest.",
    )
    earlier_visit: Literal["reconstructed", "full", "full_mean"] = Field(
        default="reconstructed",
        description=(
            "What the scan with the change is compared with. 'reconstructed': the arm's output on "
            "another repetition. 'full': the fully sampled repetition `heldout_b`; the input is "
            "then the later visit, which suits an arm that also reads an earlier scan. 'full_mean': "
            "the mean of `heldout_b` and `heldout_a`, for an arm that reads two; the shape of a "
            "change is then taken from one of them."
        ),
    )
    pair_difference: PairDifferenceConfigSchema | None = Field(
        default=None,
        description="Also score the difference-first pair; costs one more forward and two solves.",
    )

    @property
    def earlier_scans(self) -> int:
        """Fully sampled earlier scans averaged into the first visit; 0 when it is reconstructed."""
        return {"reconstructed": 0, "full": 1, "full_mean": 2}[self.earlier_visit]

    @model_validator(mode="after")
    def _blobs_do_not_overlap(self) -> ChangeProbeConfigSchema:
        if self.spacing_px < 6 * self.blob_sigma_px:
            raise ValueError(
                f"validation.scoring.change_probe: spacing_px={self.spacing_px} is below "
                f"6 * blob_sigma_px={6 * self.blob_sigma_px:g}, so the changes would overlap."
            )
        if self.earlier_scans and self.pair_difference is not None:
            raise ValueError(
                "validation.scoring.change_probe.pair_difference solves for two undersampled "
                "visits; it needs earlier_visit: reconstructed."
            )
        return self
