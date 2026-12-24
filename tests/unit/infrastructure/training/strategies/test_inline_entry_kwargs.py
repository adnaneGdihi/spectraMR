"""List-entry ``kwargs:`` for a term the strategy computes inline are refused, not dropped.

Targets ``spectramr.infrastructure.training.strategies.inline_entry_kwargs``.

Planted shapes (non-negotiable 15): inline name with kwargs RAISES; inline name with empty
kwargs, an inline name the strategy routes, a non-inline name and a registry alias of the
inline name each stay as stated; an unresolvable strategy raises through the builder.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import ClassVar

import pytest
import yaml

from spectramr.config.schemas.loss import LossComponentConfig, LossConfigSchema
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.training.builders.loss_builder import LossBuilder
from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy
from spectramr.infrastructure.training.strategies.inline_entry_kwargs import (
    reject_kwargs_ignored_by_inline_strategy as gate,
)
from tests.utils.corpus import repo_root, tracked_yamls


class _Inline(BaseTrainingStrategy):
    inline_losses: ClassVar[frozenset[str]] = frozenset({"l1", "hfen"})


class _Routed(_Inline):
    routed_loss_kwargs: ClassVar[frozenset[str]] = frozenset({"hfen"})


def _path(cls: type) -> str:
    return f"{__name__}.{cls.__name__}"


def test_inline_name_with_kwargs_is_refused_naming_strategy_loss_and_keys() -> None:
    with pytest.raises(ConfigurationError) as exc:
        gate(_Inline, "hfen", {"sigma": 2.0})
    msg = str(exc.value)
    assert "_Inline" in msg and "'hfen'" in msg and "['sigma']" in msg
    assert "computes loss 'hfen' inline and ignores entry kwargs" in msg


def test_inline_name_with_empty_kwargs_is_allowed() -> None:
    gate(_Inline, "hfen", {})


def test_routed_inline_name_is_allowed_and_routing_is_per_name() -> None:
    gate(_Routed, "hfen", {"sigma": 2.0})
    with pytest.raises(ConfigurationError):
        gate(_Routed, "l1", {"reduction": "sum"})


def test_non_inline_name_is_allowed() -> None:
    gate(_Inline, "ssim", {"win_size": 7})


def test_undeclared_strategy_computes_nothing_inline() -> None:
    gate(BaseTrainingStrategy, "hfen", {"sigma": 2.0})


def test_alias_of_an_inline_name_is_refused() -> None:
    from spectramr.models.losses.weights import NAME_ALIASES

    alias, target = next(iter(NAME_ALIASES.items()))

    class _Aliased(BaseTrainingStrategy):
        inline_losses: ClassVar[frozenset[str]] = frozenset({target})

    with pytest.raises(ConfigurationError):
        gate(_Aliased, alias, {"reduction": "sum"})


def _builder(strategy_class: str | None, **entry: object) -> LossBuilder:
    losses = LossConfigSchema(
        policy={"output_domain": "kspace"},
        image_losses=[LossComponentConfig(name="hfen", weight=1.0, enabled=True, **entry)],
    )
    cfg = SimpleNamespace(
        losses=losses,
        objectives=None,
        training=SimpleNamespace(strategy_class=strategy_class, training_mode=None),
        training_mode=None,
        deep_supervision_weight=0.0,
    )
    return LossBuilder(cfg, device="cpu")  # type: ignore[arg-type]


def test_builder_refuses_through_the_resolved_strategy() -> None:
    with pytest.raises(ConfigurationError, match="ignores entry kwargs"):
        _builder(_path(_Inline), kwargs={"sigma": 2.0})._build_list_based_losses()


def test_builder_accepts_routed_and_empty_kwargs() -> None:
    _builder(_path(_Routed), kwargs={"sigma": 2.0})._build_list_based_losses()
    _builder(_path(_Inline))._build_list_based_losses()


def test_builder_raises_when_the_strategy_cannot_be_resolved() -> None:
    with pytest.raises(ConfigurationError):
        _builder("no.such.Strategy", kwargs={"sigma": 2.0})._build_list_based_losses()


@pytest.mark.slow
def test_no_corpus_arm_with_entry_kwargs_is_refused_today() -> None:
    from spectramr.config.settings import TrainingSettings
    from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory

    lists = ("image_losses", "kspace_losses", "complex_losses", "latent_losses")
    arms = refused = 0
    corpus = repo_root() / "experiments"
    for path in [*tracked_yamls(corpus / "active"), *tracked_yamls(corpus / "inprogress")]:
        with open(path) as fh:
            raw = yaml.safe_load(fh) or {}
        block = raw.get("losses") if isinstance(raw, dict) else None
        if not isinstance(block, dict):
            continue
        entries = [
            e
            for k in lists
            for e in (block.get(k) or [])
            if isinstance(e, dict) and e.get("kwargs") and e.get("enabled", True)
        ]
        if not entries:
            continue
        arms += 1
        cls = TrainingStrategyFactory().get_strategy_class(TrainingSettings.from_yaml(path))
        for e in entries:
            try:
                gate(cls, e["name"], e["kwargs"])
            except ConfigurationError:
                refused += 1
    print(f"corpus arms with entry kwargs: {arms}; refused entries: {refused}")
    assert arms > 0
    assert refused == 0


def test_virtual_fiducial_routes_marker_corruption_kwargs():
    from spectramr.infrastructure.training.strategies.virtual_fiducial_strategy import (
        ConcreteVirtualFiducialStrategy,
    )

    assert "marker_corruption" in ConcreteVirtualFiducialStrategy.routed_loss_kwargs
