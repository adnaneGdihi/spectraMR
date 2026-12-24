"""``AnchoredL2Penalty`` acceptance tests (SPEC-LIFECYCLE-001 F5, F6).

The ``ParameterPenaltyHook.from_config`` plant is green: the hook is wired into the base closure.
"""

import ast
import inspect
import subprocess
import sys

import pytest
import torch
from torch import nn

from spectramr.infrastructure.checkpointing.restore import CheckpointPartMissingError
from spectramr.infrastructure.training.parameter_penalty import ParameterPenaltyHook
from spectramr.models.losses import anchored_l2, registry
from spectramr.models.losses.anchored_l2 import AnchoredL2Penalty

_HOST_SYNCS = {"item", "cpu", "numpy", "tolist"}


def host_syncs(source: str) -> list[str]:
    """Names of the host-sync method calls in ``source``."""
    return [
        n.func.attr
        for n in ast.walk(ast.parse(source))
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr in _HOST_SYNCS
    ]


def _toy() -> nn.Module:
    m = nn.Sequential(nn.Linear(2, 2, bias=False), nn.Linear(2, 1, bias=False))
    with torch.no_grad():
        m[0].weight.copy_(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
        m[1].weight.copy_(torch.tensor([[0.5, -0.5]]))
    return m


def test_the_penalty_is_reachable_from_a_cold_import_of_the_loss_package() -> None:
    assert registry.is_registered("anchored_l2")
    out = subprocess.run(
        [sys.executable, "-c",
         "import spectramr.models.losses as l;"
         "print(l.registry.is_registered('anchored_l2'))"],
        capture_output=True, text=True, check=True,
    )
    assert out.stdout.strip().splitlines()[-1] == "True"


def test_a_call_without_model_is_a_type_error() -> None:
    with pytest.raises(TypeError):
        AnchoredL2Penalty("uniform", 1.0)()  # type: ignore[call-arg]


def test_an_unknown_importance_or_a_non_positive_weight_raises() -> None:
    with pytest.raises(ValueError, match="importance"):
        AnchoredL2Penalty("diagonal", 1.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="weight"):
        AnchoredL2Penalty("uniform", 0.0)


def test_the_host_sync_detector_flags_a_planted_item() -> None:
    assert host_syncs("def f(x):\n    return x.sum().item()\n") == ["item"]
    assert host_syncs("def f(x):\n    return x.cpu().numpy()\n") == ["numpy", "cpu"]
    assert host_syncs("def f(x):\n    return x.sum()\n") == []


def test_the_penalty_has_a_nonzero_gradient_after_two_optimiser_steps() -> None:
    model = _toy()
    penalty = AnchoredL2Penalty("uniform", 1.0)
    penalty.bind(model)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    for _ in range(2):
        opt.zero_grad()
        model(torch.ones(1, 2)).sum().backward()
        opt.step()
    opt.zero_grad()
    value = penalty(model=model)
    assert value.requires_grad
    value.backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


def test_the_penalty_has_no_host_sync_in_its_source() -> None:
    model = _toy()
    penalty = AnchoredL2Penalty("uniform", 1.0)
    penalty.bind(model)
    penalty(model=model)
    assert host_syncs(inspect.getsource(anchored_l2.AnchoredL2Penalty)) == []


def test_the_anchor_is_the_trainable_snapshot_after_transfer_init() -> None:
    model = _toy()
    with torch.no_grad():  # transfer-init overwrites the fresh weights
        model[0].weight.fill_(7.0)
    model[1].weight.requires_grad_(False)
    penalty = AnchoredL2Penalty("uniform", 1.0)
    penalty.bind(model)
    assert list(penalty.anchor) == ["0.weight"]
    assert torch.equal(penalty.anchor["0.weight"], torch.full((2, 2), 7.0))


def test_fisher_importance_with_no_fisher_in_the_parent_names_the_parent(tmp_path) -> None:
    from spectramr.config.schemas.training.fine_tune import AnchorSchema
    from tests.unit.infrastructure.training._anchor_support import write_parent

    parent = write_parent(tmp_path, _toy())  # a real parent that holds no fisher_diagonal
    with pytest.raises(CheckpointPartMissingError, match=r"step_00000010\.pt"):
        ParameterPenaltyHook.from_config(
            _toy(), AnchorSchema(importance="fisher", weight=1.0), parent_path=parent
        )


def test_a_trainable_parameter_without_a_fisher_entry_raises() -> None:
    model = _toy()
    penalty = AnchoredL2Penalty("fisher", 1.0)
    with pytest.raises(ValueError, match=r"1\.weight"):
        penalty.bind(model, {"0.weight": torch.ones(2, 2)})


def test_l2_sp_is_the_uniform_importance_with_fisher_one() -> None:
    model = _toy()
    uniform = AnchoredL2Penalty("uniform", 2.0)
    uniform.bind(model)
    fisher = AnchoredL2Penalty("fisher", 2.0)
    fisher.bind(model, {n: torch.ones_like(p) for n, p in model.named_parameters()})
    with torch.no_grad():
        model[0].weight.add_(0.3)
    assert torch.allclose(uniform(model=model), fisher(model=model))


def test_the_penalty_equals_lambda_half_sum_f_dtheta_squared_on_three_parameters() -> None:
    model = nn.Linear(3, 1, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[1.0, 2.0, 3.0]]))
    penalty = AnchoredL2Penalty("fisher", 0.8)
    penalty.bind(model, {"weight": torch.tensor([[0.5, 1.0, 2.0]])})
    with torch.no_grad():
        model.weight.add_(torch.tensor([[0.1, -0.2, 0.3]]))
    expected = 0.5 * 0.8 * (0.5 * 0.01 + 1.0 * 0.04 + 2.0 * 0.09)
    assert abs(penalty(model=model).item() - expected) < 1e-6


def test_the_penalty_excludes_frozen_parameters() -> None:
    model = _toy()
    model[1].weight.requires_grad_(False)
    penalty = AnchoredL2Penalty("uniform", 1.0)
    penalty.bind(model)
    with torch.no_grad():
        model[1].weight.add_(5.0)
    assert penalty(model=model).item() == 0.0
