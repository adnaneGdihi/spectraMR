"""``training.multi_parameter.universal``: the weights of the universal mapping network's further
terms. A block that is absent is off."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

__all__ = ["ContrastTermSchema", "ReplayTermSchema", "TermSchema", "UniversalMappingSchema"]

_FROZEN = ConfigDict(extra="forbid", frozen=True)


class TermSchema(BaseModel):
    model_config = _FROZEN

    weight: float = Field(1.0, gt=0.0, description="Weight of the term in the total loss.")


class ContrastTermSchema(TermSchema):
    contrasts: list[int] | None = Field(
        None,
        description="Indices of the session's contrasts the term reads; unset: all, and one without "
        "a signal formula is refused.",
    )

    @field_validator("contrasts")
    @classmethod
    def distinct(cls, value: list[int] | None) -> list[int] | None:
        if value is not None and (not value or len(set(value)) != len(value) or min(value) < 0):
            raise ValueError(f"contrasts needs distinct indices >= 0, got {value}")
        return value


class ReplayTermSchema(ContrastTermSchema):
    verify: Literal["none", "simulator"] = Field(
        "none",
        description="simulator: validation also scans the predicted maps with the full simulator "
        "(val_replay_simulator); slow.",
    )


class UniversalMappingSchema(BaseModel):
    """Each output block goes with the model_kwargs option of the same output, and one without
    the other is refused; ``replay`` reads the maps alone."""

    model_config = _FROZEN

    synthesis: ContrastTermSchema | None = Field(
        None,
        description="Likelihood of the synthesised contrasts against reference_contrasts "
        "(model_kwargs.synthesis).",
    )
    errors: TermSchema | None = Field(
        None,
        description="Likelihood of the scanner errors against the batch's error_* truth "
        "(model_kwargs.error_outputs).",
    )
    healthy: TermSchema | None = Field(
        None,
        description="Likelihood of the autoencoder on lesion-free items (model_kwargs.healthy).",
    )
    sharpening: TermSchema | None = Field(
        None,
        description="Likelihood of the sharpened images against reference_contrasts "
        "(model_kwargs.sharpening).",
    )
    replay: ReplayTermSchema | None = Field(
        None,
        description="Relative k-space error of the signal formulas of the predicted maps against "
        "contrast_kspace; needs no truth.",
    )
