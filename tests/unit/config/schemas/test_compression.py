"""The typed blocks of compress_ptq / prune_static validate their enums and refuse unread knobs."""

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from spectramr.config.schemas.checkpoint_op import CheckpointOpConfig
from spectramr.config.schemas.compression import CompressPTQOpConfig, PruneOpConfig
from spectramr.config.schemas.enums import CompressionPruning, CompressionQuantization

OPERATIONS = Path(__file__).resolve().parents[4] / "experiments" / "operations" / "efficiency"
ARM = (
    Path(__file__).resolve().parents[4]
    / "experiments/inprogress/efficiency/experiment_96_model_pruning_&_quantization.yaml"
)


def test_valid_blocks_parse_to_enums():
    ptq = CompressPTQOpConfig.model_validate({"quantization": {"method": "int8_weight"}})
    assert ptq.quantization.method is CompressionQuantization.INT8_WEIGHT
    prune = PruneOpConfig.model_validate({"pruning": {"method": "l1_global", "amount": 0.3}})
    assert prune.pruning.method is CompressionPruning.L1_GLOBAL


def test_experiment_96_operation_yamls_validate_against_their_registered_blocks():
    from spectramr.infrastructure.checkpoint_ops.registry import get_checkpoint_op

    for name in ("prune_static", "compress_ptq"):
        raw = yaml.safe_load((OPERATIONS / f"experiment_96_{name}.yaml").read_text())
        cfg = CheckpointOpConfig.model_validate(raw)
        assert cfg.operation == name
        get_checkpoint_op(name).config.model_validate(cfg.block)


def test_experiment_96_no_longer_declares_the_retired_compression_block():
    assert "compression" not in yaml.safe_load(ARM.read_text())
    stale = {**yaml.safe_load(ARM.read_text()), "compression": {"enabled": True}}
    from spectramr.config.settings import TrainingSettings

    with pytest.raises(ValidationError, match="compression"):
        TrainingSettings.model_validate({k: v for k, v in stale.items() if k != "config_version"})
