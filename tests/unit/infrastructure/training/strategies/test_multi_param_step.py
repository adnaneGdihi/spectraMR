"""The map step: weighted map losses on the engine, or the image engine for one tensor."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import torch

from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.infrastructure.training.strategies.engine.parts import StepResult
from spectramr.infrastructure.training.strategies.engine.terms import ValueTerm
from spectramr.infrastructure.training.strategies.multi_param_step import MapOrImageStep
from tests.utils.weight_table_stub import weight_table

_STEP: Any = TrainingStepInput(
    input_batch=torch.zeros(1), target_batch=None, epoch=0, iteration=0, batch=None, extras={}
)


def _no_image() -> Any:
    raise AssertionError("a map step built the image engine")


def test_map_losses_and_terms_sum_to_the_engine_total() -> None:
    a, b = torch.tensor(2.0, requires_grad=True), torch.tensor(3.0)
    losses = {"loss_t1": a, "loss_t2": b, "loss_total": a + b}
    term = ValueTerm("loss_prior", lambda ctx: torch.tensor(4.0), 0.5)
    result = MapOrImageStep(
        lambda step: (torch.ones(1), losses), _no_image, weight_table({}), (term,)
    ).run(_STEP)
    assert {k: float(v) for k, v in result.losses.items()} == {
        "g_total_loss": 7.0,
        "loss_t1": 2.0,
        "loss_t2": 3.0,
        "loss_prior": 2.0,
    }
    result.losses["g_total_loss"].backward()
    assert a.grad == 1


def test_a_single_tensor_backbone_runs_the_image_engine() -> None:
    image = StepResult({"g_total_loss": torch.ones(1)}, torch.ones(1), None)
    engine: Any = SimpleNamespace(run=lambda step: image)
    routed = MapOrImageStep(lambda step: None, lambda: engine, weight_table({}), ())
    assert routed.run(_STEP) is image
