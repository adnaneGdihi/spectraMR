"""``training.dino`` and ``training.contrastive``: single-image multi-view SSL knobs."""

from __future__ import annotations

from pydantic import Field, model_validator

from ..strictness import StrictSchema


class DinoTrainingConfigSchema(StrictSchema):
    """Read by ``DINOPretrainingStrategy``. No field has a default: the arm declares its recipe."""

    out_dim: int = Field(gt=1, description="Width of the prototype (softmax) head.")
    momentum: float = Field(gt=0.0, le=1.0, description="Teacher EMA momentum at step 0.")
    momentum_final: float = Field(
        gt=0.0, le=1.0, description="Teacher EMA momentum after momentum_steps (cosine schedule)."
    )
    momentum_steps: int = Field(
        ge=1, description="Steps over which the momentum follows the cosine."
    )
    student_temperature: float = Field(gt=0.0, description="Student softmax temperature.")
    teacher_temperature: float = Field(
        gt=0.0, description="Teacher softmax temperature (sharpening); lower than the student's."
    )
    center_momentum: float = Field(
        ge=0.0, lt=1.0, description="EMA rate of the teacher-output centre."
    )
    num_local_crops: int = Field(
        ge=0, description="Small crops the student sees in addition to the two global views."
    )

    @model_validator(mode="after")
    def _momentum_does_not_decrease(self) -> DinoTrainingConfigSchema:
        if self.momentum_final < self.momentum:
            raise ValueError(
                f"dino.momentum_final={self.momentum_final} is below momentum={self.momentum}; "
                "the schedule rises to momentum_final."
            )
        return self


class ContrastiveTrainingConfigSchema(StrictSchema):
    """Read by ``ContrastivePretrainingStrategy`` (SimCLR NT-Xent). No field has a default."""

    temperature: float = Field(gt=0.0, description="NT-Xent softmax temperature.")
    projection_dim: int = Field(ge=1, description="Output width of the projection head.")


__all__ = ["ContrastiveTrainingConfigSchema", "DinoTrainingConfigSchema"]
