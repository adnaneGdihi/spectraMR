"""``training.disentangled``: the Bloch-render and gradient knobs of ``DisentangledTrainingStrategy``.

The strategy reads the block through ``strategy_settings.strategy_block``; an arm that omits it
runs the field defaults. The per-contrast maps are validated by the strategy's parsers
(``disentangled_bloch_inputs``), their one owner.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator

from spectramr.config.schemas.renames import reject_renamed_keys

__all__ = ["DisentangledConfigSchema"]


class DisentangledConfigSchema(BaseModel):
    """Knobs ``DisentangledTrainingStrategy`` reads outside the model constructor."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    _reject_renamed = model_validator(mode="before")(
        classmethod(reject_renamed_keys("training.disentangled"))  # type: ignore[arg-type]
    )

    learnable_flip_angle: bool = Field(
        default=False,
        description="Make the gradient-echo Bloch layer's flip angle a trained parameter; "
        "refused when every declared sequence family is spin echo or inversion recovery.",
    )
    bloch_sequence_by_contrast: dict[str, str] | None = Field(
        default=None,
        description="Contrast -> sequence family (SE, IR or GRE) the tissue maps are rendered with.",
    )
    bloch_protocol_by_contrast: dict[str, dict[str, float]] | None = Field(
        default=None,
        description="Contrast -> {TR, TE, TI} in ms the echo-train render takes instead of the "
        "style code's prediction.",
    )
    enable_pcgrad: bool = Field(
        default=False, description="Project conflicting physics and adversarial gradients."
    )
    dipole_pad_z: int = Field(
        default=0, ge=0, description="Slices of zero padding per side for the dipole kernel."
    )
    enable_fno_epg: bool = Field(
        default=False, description="Render echo-train contrasts through the FNO-EPG surrogate."
    )
    fno_epg_weights: str | None = Field(
        default=None,
        description="Path of the fitted surrogate (scripts/physics/pretrain_fno_epg.py); "
        "required by, and only read under, enable_fno_epg.",
    )

    @model_validator(mode="after")
    def _weights_follow_the_flag(self) -> DisentangledConfigSchema:
        if self.enable_fno_epg and not self.fno_epg_weights:
            raise ValueError(
                "enable_fno_epg needs fno_epg_weights, a surrogate fitted to the analytic EPG; a "
                "default-initialised one is a random function. Write one with "
                "scripts/physics/pretrain_fno_epg.py."
            )
        if self.fno_epg_weights and not self.enable_fno_epg:
            raise ValueError("fno_epg_weights is set but enable_fno_epg is not, so nothing reads it")
        return self
