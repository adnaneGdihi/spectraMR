"""SPEC-LIFECYCLE-001 Q7: the 2:4 amount rule and the regrowth check (prototype, strict xfail)."""

import pytest
import torch
from torch import nn

from spectramr.models.quantization import pruning as p


def test_the_fixed_semi_structured_amount_is_half() -> None:
    assert p.SEMI_STRUCTURED_AMOUNT == 0.5


def test_semi_structured_2_4_is_fixed_at_half() -> None:
    assert p.resolve_prune_amount("semi_structured_2_4", None) == 0.5
    assert p.resolve_prune_amount("semi_structured_2_4", 0.5) == 0.5


def test_semi_structured_2_4_with_any_other_amount_raises() -> None:
    with pytest.raises(ValueError, match=r"0\.5"):
        p.resolve_prune_amount("semi_structured_2_4", 0.3)


def test_a_pruned_weight_that_regrows_after_one_optimiser_step_is_caught() -> None:
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 4))
    mask = torch.zeros(4, 4, dtype=torch.bool)
    mask[:, :2] = True  # True = pruned
    with torch.no_grad():
        model[0].weight[mask] = 0.0
    assert p.pruned_weights_regrown(model, {"0": mask}) == []
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    model(torch.randn(3, 4)).sum().backward()
    opt.step()  # nothing masks the gradient, so the pruned entries move
    assert p.pruned_weights_regrown(model, {"0": mask}) == ["0"]


def test_unknown_method_and_missing_amount_raise() -> None:
    with pytest.raises(ValueError, match="unknown"):
        p.resolve_prune_amount("magnitude", 0.3)
    with pytest.raises(ValueError, match="amount"):
        p.resolve_prune_amount("l2_filter", None)
    assert p.resolve_prune_amount("l2_filter", 0.25) == 0.25


def test_l2_filter_masks_prune_whole_low_norm_filters_and_skip_physics() -> None:
    from typing import ClassVar

    class _Dc(nn.Module):
        IS_PHYSICS_MODULE: ClassVar[bool] = True

        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(2, 2, 1)

    model = nn.ModuleDict({"c": nn.Conv2d(1, 4, 3), "dc": _Dc(), "up": nn.ConvTranspose2d(4, 4, 2)})
    with torch.no_grad():
        model["c"].weight[1].mul_(0.01)
        model["up"].weight[:, 2].mul_(0.01)
    masks = p.l2_filter_masks(model, 0.25)
    assert set(masks) == {"c", "up"}  # dc.conv is physics
    assert masks["c"][1].all() and masks["c"].flatten(1).all(dim=1).sum() == 1
    assert masks["up"][:, 2].all() and masks["up"].transpose(0, 1).flatten(1).all(dim=1).sum() == 1


def test_masked_fine_tune_recovers_loss_and_never_regrows() -> None:
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4))
    x = torch.randn(64, 8)
    y = torch.randn(64, 8) @ torch.randn(8, 4) * 0 + x[:, :4]
    masks = p.l2_filter_masks(model, 0.5, exclude=("2",))
    p.apply_masks(model, masks)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    first = None
    for _ in range(100):
        opt.zero_grad(set_to_none=True)
        loss = nn.functional.mse_loss(model(x), y)
        loss.backward()
        opt.step()
        p.apply_masks(model, masks)
        first = first if first is not None else loss.detach()
    assert loss.detach() < first and p.pruned_weights_regrown(model, masks) == []


def _net() -> nn.Module:
    torch.manual_seed(0)
    return nn.Sequential(nn.Conv2d(1, 8, 3), nn.ReLU(), nn.ConvTranspose2d(8, 4, 2), nn.Conv2d(4, 3, 1))


def test_l1_global_prunes_the_declared_fraction_of_all_weights_with_one_threshold() -> None:
    model = _net()
    masks = p.l1_global_masks(model, 0.3)
    total = sum(m.numel() for m in masks.values())
    assert abs(sum(int(m.sum()) for m in masks.values()) / total - 0.3) < 0.01
    kept = torch.cat([model.get_submodule(n).weight.abs()[~m] for n, m in masks.items()])
    gone = torch.cat([model.get_submodule(n).weight.abs()[m] for n, m in masks.items()])
    assert gone.max() <= kept.min()


def test_random_masks_are_seeded_and_unknown_methods_raise() -> None:
    a, b = p.random_masks(_net(), 0.4, 3), p.random_masks(_net(), 0.4, 3)
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert any(not torch.equal(a[k], p.random_masks(_net(), 0.4, 4)[k]) for k in a)
    with pytest.raises(ValueError, match="unknown pruning method"):
        p.prune_masks("structured", _net(), 0.3)
    with pytest.raises(ValueError, match="integer run seed"):
        p.prune_masks("random", _net(), 0.3)
