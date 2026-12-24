"""The SPEC-LIFECYCLE-001 declarations on ``StrategyCapabilities`` keep every construction valid."""

from __future__ import annotations

import ast
import dataclasses
from pathlib import Path

import pytest

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory
from spectramr.models.capabilities import StrategyCapabilities

_SRC = Path(__file__).resolve().parents[3] / "src"


def test_new_fields_default_to_unannotated() -> None:
    caps = StrategyCapabilities()
    assert caps.lifecycle_stage is None
    assert caps.required_witnesses == ()
    assert caps.writes_ops == ()


def test_new_fields_accept_declarations() -> None:
    caps = StrategyCapabilities(
        lifecycle_stage=LifecycleStage.ADAPT,
        required_witnesses=("lora_merge_exact",),
        writes_ops=("compress_qat",),
    )
    assert caps.lifecycle_stage is LifecycleStage.ADAPT
    assert caps.required_witnesses == ("lora_merge_exact",)
    assert caps.writes_ops == ("compress_qat",)


def test_the_dataclass_stays_frozen() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        StrategyCapabilities().lifecycle_stage = LifecycleStage.TUNE  # type: ignore[misc]


def test_new_fields_are_appended_after_the_existing_ones() -> None:
    names = [f.name for f in dataclasses.fields(StrategyCapabilities)]
    # X8 appended compute_budget after the X1/X4 fields.
    assert names[-4:] == ["lifecycle_stage", "required_witnesses", "writes_ops", "compute_budget"]


def test_every_construction_in_src_is_keyword_only() -> None:
    """A positional construction would silently bind to the wrong field once fields move."""
    positional = []
    for path in _SRC.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (
                isinstance(node, ast.Call)
                and getattr(node.func, "id", getattr(node.func, "attr", None))
                == "StrategyCapabilities"
                and node.args
            ):
                positional.append(f"{path}:{node.lineno}")
    assert positional == []


@pytest.mark.parametrize(
    ("key", "stage"),
    [
        ("gan", LifecycleStage.OBJECTIVE),
        ("diffusion", LifecycleStage.OBJECTIVE),
        ("reconstruction", LifecycleStage.OBJECTIVE),
        ("vae", LifecycleStage.OBJECTIVE),
        ("mae", LifecycleStage.PRETRAIN),
    ],
)
def test_real_strategies_resolve_their_declared_stage(key: str, stage: LifecycleStage) -> None:
    """9b61e9d4b7 declared a stage on the training strategies; the other new fields stay empty."""
    caps = TrainingStrategyFactory().get_strategy_capabilities(
        TrainingStrategyFactory().get_strategy_class(_view(key))
    )
    assert isinstance(caps, StrategyCapabilities)
    assert caps.lifecycle_stage is stage
    assert caps.required_witnesses == ()
    assert caps.writes_ops == ()


def _view(key: str):
    from types import SimpleNamespace

    return SimpleNamespace(training=SimpleNamespace(strategy_class=None, training_mode=key))
