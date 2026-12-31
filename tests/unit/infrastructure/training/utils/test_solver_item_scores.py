"""The scored pair: units aside, what a voxel, a component, a sign and a scale do to a score."""

from __future__ import annotations

import pytest
import torch

from spectramr.data.index.solver_items_record import Reference
from spectramr.infrastructure.training.utils.solver_item_scores import output_scores, scored_pair

A = Reference("a.u.", "map")


class _Computer:
    def __init__(self, *names: str) -> None:
        self.names, self.seen = names, []

    def get_metric_names(self) -> list[str]:
        return list(self.names)

    def compute(self, prediction, target, only=None, data_range=None):
        self.seen.append((prediction, target, only, data_range))
        return {name: float((prediction - target).abs().mean()) for name in only}  # ty: ignore[not-iterable]


def test_a_voxel_counts_where_the_item_and_the_method_hold_a_value() -> None:
    value, reference = torch.ones(2, 3), torch.full((2, 3), 2.0)
    outputs = {"map": value, "valid": torch.tensor([[1.0, 1, 1], [0, 1, 1]])}
    region = torch.tensor([[0.0, 1, 1], [1, 1, 1]])
    got, truth, factor = scored_pair(outputs, reference, A, region, None)
    assert got.isnan().tolist() == [[False] * 3, [True, False, False]]
    assert truth.isnan().tolist() == [[True, False, False], [False] * 3]
    assert factor is None


def test_a_component_is_picked_with_its_own_validity() -> None:
    value = torch.arange(12.0).reshape(2, 2, 3)
    valid = torch.ones(2, 3)
    valid[0, 0] = 0
    got, _, _ = scored_pair(
        {"map": value, "valid": valid}, value[1], Reference("", "map", (0, 1)), None, None
    )
    assert got[0, 0].isnan() and torch.equal(got[1], value[1, 1])


def test_the_validity_of_another_plane_masks_no_combined_image() -> None:
    outputs = {"combined_image": torch.ones(8, 8), "valid": torch.zeros(1, 4)}
    stated = Reference("a.u.", "combined_image")
    got, _, _ = scored_pair(outputs, torch.ones(8, 8), stated, None, None)
    assert not got.isnan().any()


def test_planted_a_validity_that_does_not_fit_the_methods_own_output_raises() -> None:
    outputs = {"map": torch.ones(8, 8), "valid": torch.zeros(1, 4)}
    with pytest.raises(ValueError, match="a region of"):
        scored_pair(outputs, torch.ones(8, 8), A, None, None)


def test_a_constant_and_a_scale_are_removed_only_when_declared() -> None:
    reference = torch.rand(4, 4)
    free, kept, _ = scored_pair({"map": reference + 3}, reference, A, None, "constant")
    assert torch.allclose(free, kept, atol=1e-6)
    fitted, kept, factor = scored_pair({"map": reference * 4}, reference, A, None, "scale")
    assert torch.allclose(fitted, kept) and float(factor) == pytest.approx(0.25)  # ty: ignore[invalid-argument-type]
    plain, kept, _ = scored_pair({"map": reference + 3}, reference, A, None, None)
    assert torch.allclose(plain - kept, torch.tensor(3.0))


def test_a_complex_reference_is_compared_with_its_phase_and_a_real_one_by_magnitude() -> None:
    value = torch.polar(torch.ones(3, 3), torch.full((3, 3), 1.0))
    got, truth, _ = scored_pair({"map": value}, torch.ones(3, 3), A, None, None)
    assert torch.allclose(got, truth)
    got, truth, _ = scored_pair({"map": value}, torch.ones(3, 3) + 0j, A, None, None)
    assert got.shape == (3, 3, 2) and not torch.allclose(got, truth)


def test_signed_data_keep_the_sign_of_a_complex_output_and_its_whole_error() -> None:
    value, reference = torch.full((3, 3), -2.0) + 0j, torch.full((3, 3), 2.0)
    got, truth, _ = scored_pair({"map": value}, reference, A, None, None, signed=True)
    assert got.shape == (3, 3) and torch.allclose((got - truth).abs(), torch.tensor(4.0))
    got, truth, _ = scored_pair({"map": value}, reference, A, None, None)
    assert torch.allclose(got, truth)


@pytest.mark.parametrize(
    ("value", "reference", "region", "up_to", "says"),
    [
        (torch.ones(2, 3), torch.ones(3, 2), None, None, "its reference"),
        (torch.ones(2, 3), torch.ones(2, 3) + 0j, None, None, "its reference complex"),
        (torch.ones(2, 3), torch.ones(2, 3), torch.ones(3, 3), None, "a region of"),
        (torch.ones(2, 3) + 0j, torch.ones(2, 3) + 0j, None, "constant", "for real maps"),
    ],
)
def test_planted_a_pair_that_does_not_match_raises(value, reference, region, up_to, says) -> None:
    with pytest.raises(ValueError, match=says):
        scored_pair({"map": value}, reference, A, region, up_to)


def test_planted_an_output_that_did_not_come_back_raises() -> None:
    with pytest.raises(ValueError, match="no output 'map'"):
        scored_pair({"other": torch.ones(2)}, torch.ones(2), A, None, None)


def test_the_range_is_the_reference_peak_and_spatial_metrics_see_planes() -> None:
    computer = _Computer("mae", "ssim")
    value, reference = torch.zeros(2, 4, 4), torch.full((2, 4, 4), -5.0)
    scores = output_scores(computer, value, reference)
    assert scores["mae"] == scores["ssim"] == 5.0
    assert {call[3] for call in computer.seen} == {5.0}
    assert computer.seen[-1][0].shape == (2, 1, 4, 4)


def test_planted_a_spatial_metric_on_voxels_left_out_raises() -> None:
    value, reference = torch.zeros(4, 4), torch.ones(4, 4)
    value[0, 0] = float("nan")
    with pytest.raises(ValueError, match="read neighbourhoods"):
        output_scores(_Computer("ssim"), value, reference)
