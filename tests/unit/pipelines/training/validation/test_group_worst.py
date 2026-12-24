"""The worst-group validation column of a group_dro run (SPEC-LIFECYCLE-001 F7)."""

from types import SimpleNamespace

import pytest
import torch

from spectramr.models.losses.group_dro import GroupDROLoss
from spectramr.pipelines.training.validation.group_worst import (
    WORST_GROUP_KEY,
    inject_worst_group_loss,
)


def _strategy(*losses) -> SimpleNamespace:
    return SimpleNamespace(env=SimpleNamespace(losses={f"l{i}": m for i, m in enumerate(losses)}))


def test_a_run_without_group_dro_adds_nothing() -> None:
    accum, finite, seen = {}, {}, {}
    inject_worst_group_loss(_strategy(), accum, finite, seen, 4)
    assert accum == {}


def test_the_pass_mean_of_the_injected_column_is_the_worst_group_loss() -> None:
    loss = GroupDROLoss("charbonnier", 2, 0.5)
    with torch.no_grad():
        loss(
            torch.tensor([[0.0], [0.0], [3.0], [3.0]]),
            torch.zeros(4, 1),
            group_index=torch.tensor([0, 0, 1, 1]),
        )
    accum, finite, seen = {}, {}, {}
    inject_worst_group_loss(_strategy(loss), accum, finite, seen, 4)
    mean = accum[WORST_GROUP_KEY] / finite[WORST_GROUP_KEY]
    assert abs(mean.item() - 3.0) < 1e-2
    assert (accum["val_worst_group_index"] / finite["val_worst_group_index"]).item() == 1.0


def test_two_group_dro_losses_raise() -> None:
    with pytest.raises(ValueError, match="one worst group"):
        inject_worst_group_loss(
            _strategy(GroupDROLoss("charbonnier", 2, 0.5), GroupDROLoss("charbonnier", 2, 0.5)),
            {},
            {},
            {},
            4,
        )
