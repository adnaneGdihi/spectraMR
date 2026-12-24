"""SPEC-LIFECYCLE-001 X3: the operation YAML schema, read by ``checkpoint_ops.runner``; mounted on no training schema."""

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.checkpoint_op import CheckpointOpConfig


def test_valid_config_is_frozen():
    cfg = CheckpointOpConfig(operation="ema_select", sources=["a.pt"])
    assert cfg.device is None and cfg.block == {} and cfg.output is None
    with pytest.raises(ValidationError):
        cfg.operation = "x"  # type: ignore[misc]


def test_unknown_key_and_missing_sources_raise():
    with pytest.raises(ValidationError):
        CheckpointOpConfig(operation="a", sources=["a.pt"], lr=1)  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        CheckpointOpConfig(operation="a", sources=[])


def test_not_mounted_on_training_or_campaign_schemas():
    from spectramr.config.schemas.campaign import CampaignConfigSchema
    from spectramr.config.settings import TrainingSettings

    for cls in (TrainingSettings, CampaignConfigSchema):
        assert "checkpoint_op" not in cls.model_fields
