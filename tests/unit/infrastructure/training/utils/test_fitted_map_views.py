"""The scored pair of a fit; a susceptibility volume is one item without its regional mean."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from spectramr.infrastructure.training.utils.fitted_map_views import fitted_map_views
from spectramr.infrastructure.training.utils.support_metrics import FAILED_SHARE, REFERENCE_VOXELS

_NAN = float("nan")


def _computer() -> SimpleNamespace:
    def compute(p, t, *, only):
        assert bool(torch.isfinite(p).all() and torch.isfinite(t).all()), "a metric saw a NaN"
        return {"nmse": float((p - t).square().sum() / t.square().sum())}

    return SimpleNamespace(get_metric_names=lambda: ["nmse"], compute=compute)


def _maps() -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(1)
    target = torch.randn(3, 1, 4, 4, generator=gen)
    pred = target + 0.2 * torch.randn(3, 1, 4, 4, generator=gen)
    pred[0], target[0] = _NAN, _NAN  # A slice outside the region.
    return pred, target


@pytest.mark.parametrize(("a", "b"), [(4.0, 0.0), (0.0, -9.0)])
def test_a_constant_on_either_side_leaves_the_score_unchanged(a: float, b: float) -> None:
    pred, target = _maps()
    plain = fitted_map_views(pred, target, ["chi"]).compute(_computer())
    moved = fitted_map_views(pred + a, target + b, ["chi"]).compute(_computer())
    assert moved["nmse"] == pytest.approx(plain["nmse"], rel=1e-4)
    # Without the rule the same constant does count.
    raw = fitted_map_views(pred + a, target + b, ["t1"]).compute(_computer())
    assert abs(raw["nmse"] - plain["nmse"]) > 0.1


def test_a_volume_is_one_item_and_its_mean_is_not_taken_per_slice() -> None:
    pred, target = _maps()
    target[1] += 1.0
    pred[1] += 1.0
    [(_, ref)] = fitted_map_views(pred, target, ["chi"]).valid_pairs()
    inside = target[1:].double()
    assert torch.allclose(ref.flatten().double(), (inside - inside.mean()).flatten(), atol=1e-6)


def test_a_reference_voxel_without_output_counts_as_failed() -> None:
    pred, target = _maps()
    pred[1, 0, 0] = _NAN
    scores = fitted_map_views(pred, target, ["chi"]).compute(_computer())
    assert scores[REFERENCE_VOXELS] == 32 and scores[FAILED_SHARE] == pytest.approx(4 / 32)


def test_a_volume_where_every_voxel_failed_counts_all_of_them() -> None:
    pred, target = _maps()
    views = fitted_map_views(torch.full_like(pred, _NAN), target, ["chi"])
    assert bool(torch.isfinite(views.target).sum() == torch.isfinite(target).sum())
    scores = views.compute(_computer())
    assert scores[REFERENCE_VOXELS] == 32 and scores[FAILED_SHARE] == 1.0


def test_other_maps_keep_one_item_per_slice() -> None:
    pred, target = _maps()
    assert len(fitted_map_views(pred, target, ["t1"]).valid_pairs()) == 3


def test_a_batch_of_volumes_scores_as_its_slices_do() -> None:
    pred, target = _maps()
    whole = [x.transpose(0, 1).movedim(1, -1)[:, None] for x in (pred, target)]
    assert whole[0].shape == (1, 1, 4, 4, 3)
    got = fitted_map_views(*whole, ["chi"]).compute(_computer())
    want = fitted_map_views(pred, target, ["chi"]).compute(_computer())
    assert got == pytest.approx(want, rel=1e-6)
