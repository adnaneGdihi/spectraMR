"""Declarations of the ``dice_risk`` checkpoint operation (B-1.7 Dice-risk RCPS certificate).

Do not add ``from __future__ import annotations``: the models are read at runtime.
"""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class DiceRiskOpConfig(BaseModel):
    """The block of the operation YAML; every knob is read by the operation and stamped."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    alpha: float = Field(
        default=0.1, gt=0.0, lt=1.0, description="Expected Dice-risk budget (1 - Dice)."
    )
    delta: float = Field(default=0.05, gt=0.0, lt=1.0)
    segmenter_backend: Literal["label_dice", "synthseg"] = Field(default="label_dice")
    n_classes: int = Field(default=5, ge=2, description="Segmentation class count.")
    independence_unit: Literal["subject", "sample"] = Field(
        default="subject", description="What one Hoeffding draw is (#1707)."
    )
    weight_part: Literal["generator"] = Field(default="generator")


class DiceRiskReport(BaseModel):
    """The certificate and what it was computed from (written to the operation report)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    certificate: dict[str, Any]
    weights_sha256: str
    weight_part: str
    seed: int | None = None
    calibration_manifest_sha256: str
