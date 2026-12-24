"""Running-statistic recompute after averaging (SPEC-LIFECYCLE-001 C2, F10)."""

from collections.abc import Iterable, Mapping
from typing import Any

import torch
from pydantic import BaseModel, ConfigDict, Field
from torch import nn
from torch.nn.modules.batchnorm import _NormBase


class NormStatReport(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    applicable: bool  # False when the model has no running-stat norm; never a silent no-op
    n_modules: int = Field(ge=0)
    n_batches: int = Field(ge=0)


class NormStatisticsNotApplicableError(ValueError):
    """The model has no running-statistic norm; ``report`` is the ``applicable=False`` record."""

    def __init__(self, message: str, report: NormStatReport) -> None:
        super().__init__(message)
        self.report = report


def running_stat_modules(model: nn.Module) -> list[_NormBase]:
    """The norms that track running statistics (``running_mean`` is not ``None``)."""
    return [m for m in model.modules() if isinstance(m, _NormBase) and m.running_mean is not None]


def _input_of(batch: Any) -> torch.Tensor:
    if isinstance(batch, Mapping):
        if "input" not in batch:
            raise KeyError(f"norm-statistics batches need an 'input' key; got {sorted(batch)}")
        return batch["input"]
    return batch


def recompute_norm_statistics(
    model: nn.Module, batches: Iterable[Any], *, max_batches: int
) -> NormStatReport:
    """Re-estimate running statistics with ``momentum=None`` over at most ``max_batches`` batches.

    Only norms that track running statistics go to train mode; everything else stays in eval, and
    the model ends in eval. Zero such modules returns ``applicable=False``; no batch raises.
    SPEC-LIFECYCLE-001 C2. One forward per batch under no_grad, no host sync.
    """
    norms = running_stat_modules(model)
    if not norms:
        return NormStatReport(applicable=False, n_modules=0, n_batches=0)
    device = next(model.parameters()).device
    momenta = [m.momentum for m in norms]
    model.eval()
    for m in norms:
        m.reset_running_stats()
        m.momentum = None
        m.train()
    seen = 0
    try:
        with torch.no_grad():
            for batch in batches:
                if seen >= max_batches:
                    break
                model(_input_of(batch).to(device))
                seen += 1
    finally:
        for m, momentum in zip(norms, momenta, strict=True):
            m.momentum = momentum
        model.eval()
    if seen == 0:
        raise ValueError("recompute_norm_statistics saw no batch: the running statistics were reset")
    return NormStatReport(applicable=True, n_modules=len(norms), n_batches=seen)
