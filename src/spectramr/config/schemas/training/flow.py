from pydantic import BaseModel, Field, model_validator

from ..renames import reject_renamed_keys


class FlowConfig(BaseModel):
    """Flow matching configuration."""

    model_config = {"protected_namespaces": (), "extra": "forbid", "frozen": True}

    _reject_renamed = model_validator(mode="before")(
        classmethod(reject_renamed_keys("training.flow"))  # type: ignore[arg-type]
    )

    num_inference_steps: int = Field(
        default=50,
        ge=1,
        le=1000,
        description=(
            "Euler steps of the flow sampler at validation; a declared "
            "validation sampler-steps override takes precedence."
        ),
    )
