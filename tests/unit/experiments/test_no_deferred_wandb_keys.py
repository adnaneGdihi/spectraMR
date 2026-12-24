"""Launchable arms must not declare the deferred W&B keys, which the schema refuses."""

from pathlib import Path

import pytest
import yaml

from spectramr.config.schemas.logging import LoggingConfigSchema
from tests.utils.corpus import tracked_yamls

_ROOT = Path(__file__).resolve().parents[3] / "experiments"
_ARMS = sorted(
    p for tree in ("active", "inprogress", "templates") for p in tracked_yamls(_ROOT / tree)
)


def test_schema_refuses_a_declared_wandb_project():
    with pytest.raises(ValueError, match="wandb"):
        LoggingConfigSchema(wandb_project="spectramr_research")


def test_no_launchable_arm_declares_a_wandb_key():
    offenders = []
    for path in _ARMS:
        logging_block = (yaml.safe_load(path.read_text()) or {}).get("logging")
        if isinstance(logging_block, dict) and any(
            logging_block.get(key) is not None for key in ("wandb_project", "wandb_entity")
        ):
            offenders.append(str(path.relative_to(_ROOT)))
    assert _ARMS
    assert offenders == []
