"""A diffusion-strategy stub for the pre-DC fidelity terms, weighed by a real loss computer."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import torch

from spectramr.config.schemas.loss import ReconstructionLossesConfig
from spectramr.infrastructure.training.strategies.diffusion import DiffusionTrainingStrategy
from spectramr.models.losses.computers import UnifiedDiffusionLossComputer


def pre_dc_strategy(
    lam_null: float = 0.0, lam_acquired: float = 0.0, l1_form: str | None = None
) -> MagicMock:
    """A stub whose table builds each term whose weight is written and nonzero."""
    written = {"lambda_pre_dc_kspace": lam_null, "lambda_pre_dc_acquired": lam_acquired}
    fields = {k: v for k, v in written.items() if v}
    if l1_form is not None:
        fields["pre_dc_l1_form"] = l1_form
    config = SimpleNamespace(
        losses=SimpleNamespace(reconstruction=ReconstructionLossesConfig(**fields), gan=None),
        model=SimpleNamespace(model_kwargs={}),
    )
    strategy = MagicMock(spec=DiffusionTrainingStrategy)
    strategy._loss_dict_reuse = {}
    # No parameter penalty: a bare MagicMock attribute would read as truthy and declare anchored_l2.
    strategy._parameter_penalty = None
    strategy.config = config
    strategy.loss_computer = UnifiedDiffusionLossComputer(config, torch.device("cpu"))
    strategy._pre_dc_built = lambda: DiffusionTrainingStrategy._pre_dc_built(strategy)
    return strategy


def run_pre_dc(strategy, predicted_output, target, mask=None, acquired=None, base=None):
    """The step's pre-DC half: terms stamped by column, stacked off the table on ``base``."""
    terms, inactive = DiffusionTrainingStrategy._pre_dc_fidelity_terms(
        strategy, predicted_output, target, mask, acquired
    )
    strategy._loss_dict_reuse.update({f"{k}_l1": v.detach() for k, v in terms.items()})
    strategy._loss_dict_reuse.update(inactive)
    total = torch.zeros(()) if base is None else base
    if terms:
        total = total + strategy.loss_computer._stack_components(terms)
    return total
