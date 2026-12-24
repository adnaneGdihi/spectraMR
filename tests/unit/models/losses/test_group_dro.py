"""``GroupDROLoss`` (SPEC-LIFECYCLE-001 F7): registered, selectable from YAML, GPU-resident."""

import inspect
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from spectramr.models.losses import group_dro, registry
from spectramr.models.losses.group_dro import GroupDROLoss
from tests.unit.models.losses.test_anchored_l2_proto import host_syncs


def _batch() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    target = torch.zeros(4, 1)
    prediction = torch.tensor([[0.0], [0.0], [3.0], [3.0]])  # group 1 is the bad one
    return prediction, target, torch.tensor([0, 0, 1, 1])


def test_the_loss_is_reachable_from_a_cold_import_of_the_losses_package() -> None:
    code = "import spectramr.models.losses as m; print(m.registry.is_registered('group_dro'))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip().splitlines()[-1] == "True"


def test_q_starts_uniform_and_round_trips_through_the_state_dict() -> None:
    loss = GroupDROLoss("charbonnier", 3, 0.5)
    assert torch.allclose(loss.q, torch.full((3,), 1 / 3))
    other = GroupDROLoss("charbonnier", 3, 0.5)
    other.q.copy_(torch.tensor([0.5, 0.25, 0.25]))
    loss.load_loss_state_dict(other.loss_state_dict())
    assert torch.equal(loss.q, other.q)
    with pytest.raises(RuntimeError, match="num_groups"):
        GroupDROLoss("charbonnier", 2, 0.5).load_loss_state_dict(other.loss_state_dict())


def test_the_strategy_state_seam_finds_the_loss_as_stateful() -> None:
    from spectramr.infrastructure.training.strategies.base_support.owned_state import (
        _stateful_losses,
    )

    host = SimpleNamespace(env=SimpleNamespace(losses={"dro": GroupDROLoss("charbonnier", 2, 0.1)}))
    assert list(_stateful_losses(host)) == ["dro"]


def test_bad_constructor_numbers_raise() -> None:
    with pytest.raises(ValueError, match="num_groups"):
        GroupDROLoss("charbonnier", 0, 0.1)
    with pytest.raises(ValueError, match="step_size"):
        GroupDROLoss("charbonnier", 2, 0.0)


def test_an_inner_loss_without_reduction_raises() -> None:
    with pytest.raises(ValueError, match="reduction"):
        GroupDROLoss("lipschitz_spectral_penalty", 2, 0.1).build_inner()


def test_a_batch_without_group_index_raises() -> None:
    prediction, target, _ = _batch()
    with pytest.raises(ValueError, match="group_index"):
        GroupDROLoss("charbonnier", 2, 0.5)(prediction, target)


def test_an_out_of_vocabulary_index_raises() -> None:
    prediction, target, _ = _batch()
    with pytest.raises(ValueError, match="-1"):
        GroupDROLoss("charbonnier", 2, 0.5)(
            prediction, target, group_index=torch.tensor([0, 0, 1, -1])
        )


def test_the_worst_group_weight_rises_after_a_bad_groups_loss() -> None:
    prediction, target, index = _batch()
    loss = GroupDROLoss("charbonnier", 2, 0.5)
    loss(prediction, target, group_index=index)
    assert loss.q[1] > loss.q[0]
    assert abs(loss.q.sum().item() - 1.0) < 1e-6


def test_q_survives_a_save_and_restore_round_trip() -> None:
    prediction, target, index = _batch()
    src = GroupDROLoss("charbonnier", 2, 0.5)
    src(prediction, target, group_index=index)
    dst = GroupDROLoss("charbonnier", 2, 0.5)
    dst.load_loss_state_dict(src.loss_state_dict())
    assert torch.equal(dst.q, src.q)
    assert not torch.allclose(dst.q, torch.full((2,), 0.5))


def test_the_loss_has_no_host_sync_in_its_source() -> None:
    prediction, target, index = _batch()
    GroupDROLoss("charbonnier", 2, 0.5)(prediction, target, group_index=index)
    assert host_syncs(textwrap.dedent(inspect.getsource(group_dro.GroupDROLoss.forward))) == []


def test_the_inner_attribute_is_a_module_slot() -> None:
    assert GroupDROLoss("charbonnier", 2, 0.5).inner is None
    assert isinstance(GroupDROLoss("charbonnier", 2, 0.5), nn.Module)


def test_an_unknown_inner_loss_raises() -> None:
    with pytest.raises(ValueError, match="registered"):
        GroupDROLoss("no_such_loss", 2, 0.1)


def test_a_misspelled_knob_is_refused_by_the_builder_contract() -> None:
    with pytest.raises(RuntimeError, match="stepsize"):
        registry.LossRegistry.create("group_dro", inner="charbonnier", num_groups=2, stepsize=0.1)


def test_validation_does_not_move_q_and_pops_the_worst_group() -> None:
    prediction, target, index = _batch()
    loss = GroupDROLoss("charbonnier", 2, 0.5)
    with torch.no_grad():
        value = loss(prediction, target, group_index=index)
    assert torch.allclose(loss.q, torch.full((2,), 0.5))
    assert abs(value.item() - 0.5 * 3.0) < 1e-2
    worst, group = loss.pop_worst_group_loss()
    assert group.item() == 1 and abs(worst.item() - 3.0) < 1e-2
    assert torch.isnan(loss.pop_worst_group_loss()[0])


def test_the_loss_value_is_the_q_weighted_group_mean_and_has_a_gradient() -> None:
    prediction, target, index = _batch()
    prediction.requires_grad_(True)
    loss = GroupDROLoss("charbonnier", 2, 1.0)
    value = loss(prediction, target, group_index=index)
    q1 = torch.softmax(torch.tensor([0.0, 3.0]), 0)[1]
    assert abs(value.item() - (1 - q1.item()) * 0.0 - q1.item() * 3.0) < 1e-2
    value.backward()
    assert prediction.grad is not None and prediction.grad[2:].abs().sum() > 0
