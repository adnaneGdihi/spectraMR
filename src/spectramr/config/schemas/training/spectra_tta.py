"""SPECTRA test-time adaptation (TTA) configuration schema (plan §D).

The single training-flavoured SPECTRA paradigm: freeze the pre-trained backbone
and adapt only normalization / adapter parameters per subject, driven by a
self-supervised k-space-consistency objective. Keeping the adaptation surface
small is what bounds the train/infer memory multiplier (gradients + Adam moments
shrink from ``|W|`` to ``|W_adapter| ≪ |W|``), so it can run on the inference
datapath. The ``tta_adapter_only`` Tier-1 audit check enforces the freeze; the
:class:`SpectraTestTimeAdaptationStrategy` enforces it at runtime.
"""


from typing import Literal

from pydantic import BaseModel, Field, model_validator

from ..renames import reject_renamed_keys


class SpectraTTAConfig(BaseModel):
    """SPECTRA test-time adaptation hyperparameters."""

    model_config = {
        "protected_namespaces": (),
        "extra": "forbid",
        "frozen": True,
    }

    _reject_renamed = model_validator(mode="before")(
        classmethod(reject_renamed_keys("training.spectra_tta"))  # type: ignore[arg-type]
    )

    lambda_consistency: float = Field(
        default=1.0,
        gt=0.0,
        description=(
            "Weight on the self-supervised k-space data-consistency objective "
            "(the only TTA loss; must be > 0 or there is nothing to adapt)."
        ),
    )
    freeze_backbone: bool = Field(
        default=True,
        description=(
            "Freeze every non-norm/adapter parameter. Keep True: this is the "
            "bounded-memory guarantee. False is debug-only."
        ),
    )
    objective: Literal["kspace_consistency", "ssdu_holdout", "norm_stats_adapt"] = Field(
        default="kspace_consistency",
        description=(
            "Weight-space TTA objective, pinned to the 'weights' kind of the tto objective "
            "registry. ssdu_holdout needs training.max_iterations and image-domain input; "
            "norm_stats_adapt takes no optimizer step, needs training.max_iterations as its batch "
            "count and a model with BatchNorm-family layers."
        ),
    )
    theta_fraction: float = Field(
        default=0.4, gt=0.0, lt=1.0, description="ssdu_holdout: share of Omega minus Gamma in Theta."
    )
    holdout_fraction: float = Field(
        default=0.1, gt=0.0, lt=1.0, description="ssdu_holdout: share of Omega in the early-stop set Gamma."
    )
    split_seed: int | None = Field(
        default=None,
        ge=0,
        description="Deprecated alias of run.seeds.spectra_tta_split (unset keeps 0): ssdu_holdout's fixed Gamma split seed.",
    )


__all__ = ["SpectraTTAConfig"]
