"""Meta-learning training configuration schema.

This module defines the schema for meta-learning experiments, specifically
Model-Agnostic Meta-Learning (MAML) and its variants.
"""

from typing import Literal

from pydantic import BaseModel, Field

from ..loss import ReconstructionLossesConfig


class MetaLearningConfig(BaseModel):
    """``training.meta_learning``: the inner-loop knobs ``MetaLearningTrainingStrategy`` reads."""

    model_config = {
        "protected_namespaces": (),
        "extra": "forbid",
        "frozen": True,
    }

    inner_lr: float = Field(default=0.01, gt=0.0, description="Inner-loop (task adaptation) learning rate")
    num_inner_steps: int = Field(default=1, ge=1, description="Inner-loop gradient steps per task")
    first_order: bool = Field(default=False, description="First-order MAML (no second-order gradients)")


class MetaLearningObjectivesConfig(BaseModel):
    """Objectives configuration for meta-learning."""

    model_config = {
        "protected_namespaces": (),
        "extra": "forbid",
        "frozen": True,
    }

    reconstruction: ReconstructionLossesConfig = Field(
        default_factory=ReconstructionLossesConfig,
        description="Reconstruction losses",
    )


class AdaptationConfig(BaseModel):
    """Configuration for inner-loop adaptation."""

    model_config = {
        "protected_namespaces": (),
        "extra": "forbid",
        "frozen": True,
    }

    adaptation_steps: int = Field(
        default=5,
        ge=1,
        description="Number of inner-loop gradient steps",
    )
    adaptation_lr: float = Field(
        default=0.01,
        ge=0.0,
        description="Learning rate for inner-loop adaptation",
    )
    meta_lr: float = Field(
        default=0.001,
        ge=0.0,
        description="Learning rate for outer-loop meta-update",
    )
    task_batch_size: int = Field(
        default=4,
        ge=1,
        description="Number of tasks sampled per meta-update",
    )
    adaptation_layers: str = Field(
        default="both",
        description="Which layers to adapt: 'all', 'heads', 'encoder', 'decoder', or 'both'",
    )
    use_memory_bank: bool = Field(
        default=False,
        description="Use memory bank for task embeddings",
    )
    memory_bank_size: int = Field(
        default=256,
        ge=1,
        description="Size of the memory bank",
    )


class MetaLearningModelConfig(BaseModel):
    """Model configuration for meta-learning."""

    model_config = {
        "protected_namespaces": (),
        "extra": "forbid",
        "frozen": True,
    }

    model_type: Literal["meta_learning_friendly"] = "meta_learning_friendly"
    base_model_type: str = Field(
        default="standard_unet",
        description="Type of the base model to be meta-learned",
    )
    in_channels: int = Field(default=1, ge=1)
    out_channels: int = Field(default=1, ge=1)

    adaptation_config: AdaptationConfig = Field(
        default_factory=AdaptationConfig,
        description="Configuration for inner-loop adaptation",
    )

    @property
    def spatial_dims(self) -> int:
        """Required for shape validation. Meta-learning typically 2D."""
        return 2
