r"""Schema for DL-BAE: Dispersion-Latent Bloch Autoencoder (M4).

Defines the ``training.dispersion_bloch_ae`` sub-block. The strategy
(:class:`~spectramr.infrastructure.training.strategies.dispersion_bloch_ae_strategy.DispersionBlochAEStrategy`)
trains :class:`~spectramr.models.physics_ae.disp_bloch_ae.DispersionBlochAutoencoder`:
an encoder maps a multi-field image stack to a *field-invariant* tissue latent
:math:`\xi=(\rho,\{b_k,\tau_{c,k}\},a_0,c_0)`, and the decoder is the
Bloembergen-Purcell-Pound dispersion law
(:mod:`spectramr.infrastructure.physics.dispersion`) followed by the existing Bloch
render.

Identifiability is a *hard* constraint, not a preference: one magnitude per field
must determine the :math:`2P+3` latent constants per voxel, so the arm needs
:math:`M \ge 2P+3` distinct fields (#2417). ``num_pools``, ``fields_present``,
``init_tau_c`` and ``tau_c_bounds`` are ``model.model_kwargs`` -- the model reads them --
and the Tier-1 ``dispersion_identifiability`` check enforces
``2*num_pools + 3 <= len(fields_present)`` there as an ERROR.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..renames import reject_renamed_keys


class DispersionBlochAEConfig(BaseModel):
    """Hyperparameters for the dispersion-latent Bloch autoencoder (DL-BAE)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    _reject_renamed = model_validator(mode="before")(
        classmethod(reject_renamed_keys("training.dispersion_bloch_ae"))  # type: ignore[arg-type]
    )

    monotonicity_weight: float = Field(
        default=1.0,
        ge=0.0,
        description=(
            "Weight on the dT1/dB0 >= 0 monotonicity penalty. Zero disables the "
            "projection (Tier-1 dispersion_monotonicity_weight_positive warns)."
        ),
    )
    data_consistency_weight: float = Field(
        default=1.0,
        ge=0.0,
        description="Weight on the multi-field data-consistency reconstruction term.",
    )


__all__ = [
    "DispersionBlochAEConfig",
]
