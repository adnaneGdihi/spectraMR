from unittest.mock import MagicMock

import pytest
import torch

from spectramr.config.schemas.model import ModelConfigSchema
from spectramr.config.schemas.optimization import OptimizationConfigSchema
from spectramr.config.schemas.training.base import TrainingStrategyConfigSchema
from spectramr.config.schemas.training.pipeline import (
    ActionSchema,
    MultiStageSchema,
    MultiTrainingConfigSchema,
    StageEnvironmentSchema,
    TrainingStateSchema,
)
from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.training.strategies.pipeline_strategy import (
    MultiTrainingStrategy,
)
from tests.utils.minimal_settings import minimal_settings_for


@pytest.fixture
def multi_stage_settings() -> TrainingSettings:
    """Fixture providing a valid multi-stage TrainingSettings payload."""
    multi_cfg = MultiTrainingConfigSchema(
        stages=[
            MultiStageSchema(
                name="stage1",
                model_type="standard_unet",
                in_channels=1,
                out_channels=1,
                spatial_dims=2,
                model_kwargs={"features": [8, 16], "depth": 1},
                training_state=TrainingStateSchema(freeze_all=True),
            ),
            MultiStageSchema(
                name="stage2",
                model_type="standard_unet",
                in_channels=1,
                out_channels=1,
                spatial_dims=2,
                model_kwargs={"features": [8, 16], "depth": 1},
                training_state=TrainingStateSchema(freeze_all=False),
                stage_config=StageEnvironmentSchema(
                    optimization=OptimizationConfigSchema(
                        optimizer={"learning_rate": 1e-3, "type": "adamw"},
                        precision={"enabled": False}
                    ),
                    # We omit loss to simply test the forward pass mechanics
                ),
            ),
        ],
        routines={
            "train": [
                ActionSchema(
                    action="call",
                    node="stage1",
                    inputs={"x": "batch.input"},
                    outputs={"stage1_out": "output"},
                ),
                ActionSchema(
                    action="assign",
                    target="state.intermediary",
                    source="state.stage1_out",
                ),
                ActionSchema(
                    action="call",
                    node="stage2",
                    inputs={"x": "state.intermediary"},
                ),
            ]
        },
        end_to_end_finetune_epoch=None,
    )

    # The canonical minimal fixture supplies the required sections (data, logging, run).
    base = minimal_settings_for("reconstruction").model_dump(exclude_unset=True)
    return TrainingSettings.model_validate(
        {
            **base,
            "training": TrainingStrategyConfigSchema(
                strategy_class="multi",
                epochs=1,
                device="cpu",
                multi=multi_cfg,
            ),
            "optimization": OptimizationConfigSchema(
                optimizer={"learning_rate": 1e-4, "type": "adamw"},
                precision={"enabled": False}
            ),
            "model": ModelConfigSchema(
                model_type="standard_unet",
                in_channels=1,
                out_channels=1,
                spatial_dims=2,
            ),
        }
    )


def _env(settings: TrainingSettings) -> MagicMock:
    """A TrainingEnvironment stand-in, as in test_pipeline_smoke; stage models are built for real."""
    env = MagicMock()
    env.config = settings
    env.device = torch.device("cpu")
    env.opt_g = None
    return env


def test_multi_stage_strategy_initialization(multi_stage_settings: TrainingSettings) -> None:
    """Test that the MultiTrainingStrategy initializes correctly."""
    strategy = MultiTrainingStrategy(env=_env(multi_stage_settings), device=torch.device("cpu"))

    assert "stage1" in strategy.multi_stages
    assert "stage2" in strategy.multi_stages
    assert len(strategy.routines) == 1
    assert "train" in strategy.routines
    assert len(strategy._stage_optimizers) == 1
    assert "stage2" in strategy._stage_optimizers


def test_multi_stage_strategy_forward(multi_stage_settings: TrainingSettings) -> None:
    """Test that the interpreter can execute a forward pass routine safely."""
    strategy = MultiTrainingStrategy(env=_env(multi_stage_settings), device=torch.device("cpu"))

    dummy_batch = {
        "input": torch.randn(2, 1, 16, 16),
        "target": torch.randn(2, 1, 16, 16),
    }

    # training_step usually does forward + loss + backward
    # But for a smoke test without explicit losses configured,
    # we can directly call _execute_flow to test the interpreter mechanics.
    state = {}
    strategy._execute_flow(
        actions=strategy.routines["train"],
        batch_data=dummy_batch,
        state=state,
        training=True
    )

    # Validate state changes
    assert "stage1_out" in state
    assert "intermediary" in state
    assert "stage2" in state

    assert state["stage1_out"].shape == (2, 1, 16, 16)
    assert state["stage2"].shape == (2, 1, 16, 16)

    # Check requires_grad flag based on frozen state
    assert state["stage1_out"].requires_grad is True  # Detached with requires_grad=True
    assert state["stage2"].requires_grad is True
