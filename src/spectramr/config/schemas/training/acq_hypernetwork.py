r"""Schema for LCAH: Lipschitz-Certified Acquisition Hypernetwork (M3).

Defines the ``training.acq_hypernetwork`` sub-block. The strategy
(:class:`~spectramr.infrastructure.training.strategies.hypernetwork_strategy.AcquisitionHypernetworkStrategy`)
trains :class:`~spectramr.models.encoders.lcah_encoder.LCAHEncoder` -- a
spectral-normalised hypernetwork emitting FiLM modulation for a target network,
conditioned on the continuous acquisition vector
:math:`\boldsymbol\varphi=(\mathrm{TE},\mathrm{TR},\mathrm{TI},\alpha,B_0)`.

The discriminating claim is the *certificate*, not the conditioning: with both
networks spectral-normalised,

.. math::

   \bigl\|f_{h_\psi(\boldsymbol\varphi)}(\mathbf x)
       - f_{h_\psi(\boldsymbol\varphi^\ast)}(\mathbf x)\bigr\|
   \;\le\; L_w L_h\,\lVert\boldsymbol\varphi-\boldsymbol\varphi^\ast\rVert ,

so the certified extrapolation radius is reportable at inference at no training
cost. ``model.model_kwargs.use_spectral_norm: false`` is permitted (it is a legitimate
ablation) but the Tier-1 ``spectral_norm_enabled`` check warns, because the
certificate is void without it.

"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..renames import reject_renamed_keys

#: Canonical acquisition-vector layout, matching the SSOT
#: ``ConditioningContext.acquisition`` ordering. Kept here so the schema, the
#: strategy and the ``acq_vector_present`` audit check agree on one spelling.
ACQUISITION_VECTOR_FIELDS: tuple[str, ...] = ("te", "tr", "ti", "fa", "b0")


class AcqHypernetworkConfig(BaseModel):
    """Hyperparameters for the LCAH acquisition hypernetwork."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    # `hyper_hidden` and `spectral_norm` duplicated model.model_kwargs, which builds the
    # network; they are refused here, records in removals.py.
    _reject_renamed = model_validator(mode="before")(
        classmethod(reject_renamed_keys("training.acq_hypernetwork"))  # type: ignore[arg-type]
    )

    hyper_layers: int = Field(
        default=2,
        ge=1,
        le=8,
        description="Depth of the hypernetwork h_psi mapping phi -> FiLM (gamma, beta).",
    )
    target_backbone: str = Field(
        default="lcah_encoder",
        description="Registered model name for the FiLM-modulated target f_theta.",
    )
    lipschitz_target: float | None = Field(
        default=None,
        gt=0.0,
        description=(
            "Optional target for the product L_w*L_h. When set, the strategy "
            "penalises the empirical product above this value."
        ),
    )
    lipschitz_weight: float = Field(
        default=0.0,
        ge=0.0,
        description="Weight on the Lipschitz-budget penalty (0 disables it).",
    )
    lambda_l1: float = Field(
        default=1.0, ge=0.0, description="Weight on the L1 reconstruction term."
    )
    acquisition_key: str = Field(
        default="acquisition",
        description=(
            "Batch key carrying the [B, 5] acquisition vector. The pipeline must "
            "actually emit it -- via data.acquisition_metadata.enabled (per-sample) "
            "or data.multi_contrast.acquisition_params (fixed per contrast). "
            "Tier-1 acq_vector_present enforces one of the two."
        ),
    )
    report_certified_radius: bool = Field(
        default=True,
        description="Emit the certified extrapolation radius during validation.",
    )


__all__ = [
    "ACQUISITION_VECTOR_FIELDS",
    "AcqHypernetworkConfig",
]
