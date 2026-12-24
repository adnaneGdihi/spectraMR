"""The one reader of ``training.calibrated_qmap``.

``CalibratedQMapStrategy`` configures its loss, its contrast dropout, its gauge prior and
its fixed series gains from what :func:`resolve_calibrated_qmap` returns; the legacy
``model.model_kwargs`` spellings are refused (``model_kwarg_relocations``).
:func:`refuse_calibrated_qmap_without_its_strategy` refuses the block under any other
strategy.
"""

from __future__ import annotations

from typing import Any

from spectramr.config.schemas.training.calibrated_qmap import CalibratedQMapConfigSchema

__all__ = ["refuse_calibrated_qmap_without_its_strategy", "resolve_calibrated_qmap"]


def _block(config: Any) -> CalibratedQMapConfigSchema | None:
    # The strategy factory also passes a view whose training carries only the strategy names.
    training = config.training
    return getattr(training, "calibrated_qmap", None) if training is not None else None


def resolve_calibrated_qmap(config: Any) -> CalibratedQMapConfigSchema:
    """The arm's gain model, from ``training.calibrated_qmap``.

    Raises:
        ValueError: When the block is not declared.
    """
    block = _block(config)
    if block is None:
        raise ValueError(
            "CalibratedQMapStrategy requires a training.calibrated_qmap block "
            "(gain_mode: calibrated | projected)."
        )
    return block


def refuse_calibrated_qmap_without_its_strategy(config: Any, strategy_cls: type) -> None:
    """Raise when ``training.calibrated_qmap`` is declared but ``strategy_cls`` does not read it."""
    if _block(config) is None:
        return
    from spectramr.infrastructure.training.strategies.calibrated_qmap_strategy import (
        CalibratedQMapStrategy,
    )

    if not issubclass(strategy_cls, CalibratedQMapStrategy):
        raise ValueError(
            f"training.calibrated_qmap is read only by CalibratedQMapStrategy, but the arm "
            f"resolves to {strategy_cls.__name__}. Remove the block or select "
            "training_mode: calibrated_qmap."
        )
