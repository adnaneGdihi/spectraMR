"""Config for FieldFNOStrategy (MICCAI MRIxFields2026, B-1.6/3.7).

Read by ``FieldFNOStrategy`` via ``config.training.field_fno``. The structural
``field_token_enable`` knob lives on the MODEL (``model.model_kwargs.field_token_enable``);
the one-knob ablation flips it there.
"""

from __future__ import annotations

from pydantic import model_validator

from spectramr.config.schemas.renames import reject_renamed_keys
from spectramr.config.schemas.strictness import StrictSchema


class FieldFNOConfig(StrictSchema):
    """Field-conditioned FNO knobs (B-1.6/3.7)."""

    _reject_renamed = model_validator(mode="before")(
        classmethod(reject_renamed_keys("training.field_fno"))  # type: ignore[arg-type]
    )
