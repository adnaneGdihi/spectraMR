"""Config schema for the McCann single-potential field-path strategy (B-3.9)."""

from __future__ import annotations

from pydantic import model_validator

from spectramr.config.schemas.renames import reject_renamed_keys
from spectramr.config.schemas.strictness import StrictSchema


class McCannFieldPathConfig(StrictSchema):
    """Knobs for the McCann geodesic field-path strategy (B-3.9).

    The convexity (Brenier guarantee) is STRUCTURAL on the model
    (``model_kwargs.enforce_convexity``); the path function is learnable on the model. This
    block only carries the loss weight.
    """

    _reject_renamed = model_validator(mode="before")(
        classmethod(reject_renamed_keys("training.mccann_field_path"))  # type: ignore[arg-type]
    )
