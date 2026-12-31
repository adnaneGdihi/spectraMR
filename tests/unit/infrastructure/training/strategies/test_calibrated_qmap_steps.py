"""``calibrated_qmap_steps``: the configuration and loss computer of CalibratedQMapStrategy."""

import inspect
from types import SimpleNamespace

import torch

from spectramr.infrastructure.training.strategies.calibrated_qmap_steps import RenderLoss
from spectramr.infrastructure.training.strategies.calibrated_qmap_strategy import (
    CalibratedQMapStrategy,
)


def test_the_render_loss_sums_the_series_and_logs_no_column_of_its_own() -> None:
    owner = SimpleNamespace(
        _gauge_prior=None,
        _gain=lambda k: None,
        _loss=lambda pred, target, context: (context["render"] - target).sum(),
    )
    y = torch.zeros(1, 3, 2, 2)
    out = RenderLoss(owner).compute(
        y, y, renders=[torch.ones(1, 1, 2, 2)] * 3, x=y, noise_power=None, masks=[y] * 3
    )
    assert float(out.total) == 12.0
    assert out.components == {}


def test_the_configuration_method_delegates_to_the_moved_function() -> None:
    source = inspect.getsource(CalibratedQMapStrategy._configure_calibrated_qmap)
    assert "configure_calibrated_qmap(self)" in source
