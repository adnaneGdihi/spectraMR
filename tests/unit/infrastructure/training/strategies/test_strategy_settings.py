"""The one reader of the strategy-owned blocks, the refusal under another strategy, provenance."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from spectramr.config.schemas.training.guided_sr import GuidedSRConfigSchema
from spectramr.config.settings import TrainingSettings
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.training.strategies.strategy_settings import (
    STRATEGY_BLOCKS,
    refuse_strategy_blocks_without_their_strategy,
    strategy_block,
)
from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory

_ROOT = Path(__file__).resolve().parents[5] / "experiments/inprogress"
_ARM_53 = _ROOT / "ulf_physics/experiment_53_guided_ulf_to_hf_sr.yaml"


def _config(**blocks: object) -> SimpleNamespace:
    return SimpleNamespace(training=SimpleNamespace(**{n: blocks.get(n) for n in STRATEGY_BLOCKS}))


def test_an_omitted_block_reads_the_schema_defaults() -> None:
    for name, schema in STRATEGY_BLOCKS.items():
        assert strategy_block(_config(), name) == schema()


def test_a_declared_block_is_returned_as_declared() -> None:
    block = GuidedSRConfigSchema(lambda_adv=0.1)
    assert strategy_block(_config(guided_sr=block), "guided_sr") is block


def test_each_strategy_names_the_block_it_reads() -> None:
    from spectramr.infrastructure.training.strategies.disentangled_diffusion_strategy import (
        DisentangledDiffusionStrategy,
    )
    from spectramr.infrastructure.training.strategies.disentangled_strategy import (
        DisentangledTrainingStrategy,
    )
    from spectramr.infrastructure.training.strategies.guided_sr_strategy import (
        GuidedSuperResolutionStrategy,
    )

    owners = {
        DisentangledTrainingStrategy: "disentangled",
        DisentangledDiffusionStrategy: "disentangled_diffusion",
        GuidedSuperResolutionStrategy: "guided_sr",
    }
    assert {c.settings_block for c in owners} == set(STRATEGY_BLOCKS)
    for cls, name in owners.items():
        refuse_strategy_blocks_without_their_strategy(
            _config(**{name: STRATEGY_BLOCKS[name]()}), cls
        )


@pytest.mark.parametrize("name", list(STRATEGY_BLOCKS))
def test_a_block_under_another_strategy_is_refused(name: str) -> None:
    """PLANTED: each block declared with a strategy that does not own it."""

    class _Other:
        settings_block = "somewhere_else"

    with pytest.raises(ValueError, match=rf"training\.{name} is read only by"):
        refuse_strategy_blocks_without_their_strategy(
            _config(**{name: STRATEGY_BLOCKS[name]()}), _Other
        )


def test_the_factory_refuses_a_block_under_another_strategy() -> None:
    training = SimpleNamespace(
        strategy_class="gan", training_mode=None, guided_sr=GuidedSRConfigSchema()
    )
    with pytest.raises(ConfigurationError, match=r"training\.guided_sr is read only by"):
        TrainingStrategyFactory().get_strategy_class(SimpleNamespace(training=training))


def test_an_arm_declares_its_block_where_its_strategy_reads_it() -> None:
    settings = TrainingSettings.from_yaml(str(_ARM_53))
    cls = TrainingStrategyFactory().get_strategy_class(settings)
    block = strategy_block(settings, cls.settings_block)
    assert (cls.__name__, block.reference_mode, block.reference_slab_size) == (
        "GuidedSuperResolutionStrategy",
        "random_slab",
        3,
    )


def test_the_block_is_stamped_into_the_resolved_config() -> None:
    from spectramr.infrastructure.validation.resolved_config_artifact import (
        build_resolved_config_payload,
    )

    payload = build_resolved_config_payload(TrainingSettings.from_yaml(str(_ARM_53)))
    assert payload["training"]["guided_sr"]["lambda_recon"] == 10.0
    assert "lambda_recon" not in (payload["model"]["model_kwargs"] or {})
