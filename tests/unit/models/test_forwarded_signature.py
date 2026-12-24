"""``reports_backbone_signature``: the signature of the backbone, the weights of the instance."""

from __future__ import annotations

import copy
import inspect

import torch
from torch import nn

from spectramr.models.forwarded_signature import reports_backbone_signature


class _Backbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(1))

    def forward(self, x: torch.Tensor, timesteps: torch.Tensor | None = None) -> torch.Tensor:
        return x * self.scale


class _Wrapper(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = _Backbone()

    @reports_backbone_signature
    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        return self.backbone(x, *args, **kwargs)


def _names(function) -> list[str]:
    return list(inspect.signature(function).parameters)


def test_the_instance_reports_the_backbone_and_the_class_reports_itself() -> None:
    assert _names(_Wrapper().forward) == ["x", "timesteps"]
    assert _names(_Wrapper.forward) == ["self", "x", "args", "kwargs"]


def test_copies_and_data_parallel_replicas_run_their_own_weights() -> None:
    model = _Wrapper()
    for other in (copy.deepcopy(model), model._replicate_for_data_parallel()):
        other.backbone = _Backbone()
        nn.init.zeros_(other.backbone.scale)
        assert other(torch.ones(2)).sum() == 0
        assert _names(other.forward) == ["x", "timesteps"]
    assert model(torch.ones(2)).sum() == 2


def test_a_backbone_forward_set_on_the_instance_keeps_its_first_parameter() -> None:
    model = _Wrapper()
    model.backbone.forward = lambda x, mask=None: x
    assert _names(model.forward) == ["x", "mask"]


def test_the_wrapper_compiles_to_the_same_output() -> None:
    model, x = _Wrapper(), torch.randn(3)
    compiled = torch.compile(model, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(x), model(x))
