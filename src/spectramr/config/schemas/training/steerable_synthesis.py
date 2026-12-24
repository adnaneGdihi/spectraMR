"""Config schema for the steerable C_4-equivariant synthesis strategy (B-1.4)."""

from __future__ import annotations

from pydantic import model_validator

from spectramr.config.schemas.renames import reject_renamed_keys
from spectramr.config.schemas.strictness import StrictSchema


class SteerableSynthesisConfig(StrictSchema):
    """Knobs for the steerable equivariant cross-field synthesis strategy (B-1.4).

    The equivariance itself is STRUCTURAL on the model (``model_kwargs.use_equivariance``);
    this block only carries the loss weight. The render is an L1 reconstruction of the
    target from the source, conditioned on the source field.
    """

    _reject_renamed = model_validator(mode="before")(
        classmethod(reject_renamed_keys("training.steerable_synthesis"))  # type: ignore[arg-type]
    )
