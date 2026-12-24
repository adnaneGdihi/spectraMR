"""Config for FieldConditionedINRStrategy (MICCAI MRIxFields2026, B-2.8).

Read by ``FieldConditionedINRStrategy`` via ``config.training.field_conditioned_inr``.
"""

from __future__ import annotations

from pydantic import Field, model_validator

from spectramr.config.schemas.renames import reject_renamed_keys
from spectramr.config.schemas.strictness import StrictSchema


class FieldConditionedINRConfig(StrictSchema):
    """Field-conditioned INR super-resolution knobs (B-2.8)."""

    _reject_renamed = model_validator(mode="before")(
        classmethod(reject_renamed_keys("training.field_conditioned_inr"))  # type: ignore[arg-type]
    )

    use_field_conditioning: bool = Field(
        default=True,
        description=(
            "Condition the INR style/FiLM on the continuous target field. When False, "
            "a constant (zero) field is passed so the INR is field-agnostic — the "
            "one-knob ablation isolating the value of field conditioning."
        ),
    )
