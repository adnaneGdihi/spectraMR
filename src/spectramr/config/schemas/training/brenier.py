"""Config schema for the Brenier OT-map synthesis strategy (B-1.5)."""

from __future__ import annotations

from pydantic import model_validator

from spectramr.config.schemas.renames import reject_renamed_keys
from spectramr.config.schemas.strictness import StrictSchema


class BrenierSynthesisConfig(StrictSchema):
    """Knobs for the source-conditioned Brenier OT-map strategy (B-1.5).

    The convexity (Brenier guarantee) is STRUCTURAL on the model
    (``model_kwargs.enforce_convexity``); this block only carries the loss weight.
    """

    _reject_renamed = model_validator(mode="before")(
        classmethod(reject_renamed_keys("training.brenier_synthesis"))  # type: ignore[arg-type]
    )
