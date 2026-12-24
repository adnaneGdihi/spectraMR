"""``run.seeds``: the named seed streams a user may pin; unset means derived from ``run.seed``."""

from __future__ import annotations

from pydantic import BaseModel, Field, StrictInt

_Seed = StrictInt


class RunSeedsSchema(BaseModel):
    model_config = {"extra": "forbid", "frozen": True}

    split: _Seed = Field(
        default=42,
        ge=0,
        lt=2**63,
        description="Root of the data-split streams; fixed across replicates, sweep it deliberately.",
    )
    flow_synthetic: _Seed | None = Field(
        default=None,
        ge=0,
        lt=2**63,
        description="Root of the flow_synthetic phantom, mask and noise streams; unset keeps 0.",
    )
    mask: _Seed | None = Field(default=None, ge=0, lt=2**63, description="Root of the mask stream.")
    noise: _Seed | None = Field(
        default=None, ge=0, lt=2**63, description="Root of the noise stream."
    )
    sampler: _Seed | None = Field(
        default=None, ge=0, lt=2**63, description="Root of the sampler stream."
    )
    twin_degradation: _Seed | None = Field(
        default=None, ge=0, lt=2**63, description="Root of the digital-twin degradation stream."
    )
    hpo_study: _Seed | None = Field(
        default=None, ge=0, lt=2**63, description="Root of the HPO study sampler stream."
    )

    validation: _Seed | None = Field(
        default=None, ge=0, lt=2**63, description="Root of the validation-time stream."
    )
    marker: _Seed | None = Field(
        default=None, ge=0, lt=2**63, description="Fixed fiducial lattice seed (default 0)."
    )
    catalogue_diagonal: _Seed | None = Field(
        default=None, ge=0, lt=2**63, description="Diagonal catalogue probe seed (default 1234)."
    )
    catalogue_garbling: _Seed | None = Field(
        default=None, ge=0, lt=2**63, description="Garbling catalogue probe seed (default 2468)."
    )
    catalogue_nuisance: _Seed | None = Field(
        default=None, ge=0, lt=2**63, description="Nuisance catalogue probe seed (default 4321)."
    )
    line_mask: _Seed | None = Field(
        default=None, ge=0, lt=2**63, description="Line-mask outer draw seed (default 1234)."
    )
    power_iteration: _Seed | None = Field(
        default=None, ge=0, lt=2**63, description="NUFFT Gram power-iteration seed (default 0)."
    )
    rademacher_probe: _Seed | None = Field(
        default=None, ge=0, lt=2**63, description="Unobservable-error probe seed (default 0)."
    )
    esd_probe: _Seed | None = Field(
        default=None, ge=0, lt=2**63, description="ESD ranker probe seed (default 0xC0FFEE)."
    )
    quality_matching_fit: _Seed | None = Field(
        default=None, ge=0, lt=2**63, description="Quality-matching chain fit seed (default 0)."
    )
    spectra_tta_split: _Seed | None = Field(
        default=None, ge=0, lt=2**63, description="SpectraTTA fixed early-stop set seed (default 0)."
    )
    strict: bool = Field(
        default=False,
        description=(
            "Refuse, at admission, an arm that sets a seed field the handler does not control "
            "(core.seed_streams.UNCONTROLLED_SEED_FIELDS)."
        ),
    )


__all__ = ["RunSeedsSchema"]
