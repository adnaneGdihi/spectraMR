"""kspace_gpt's causal line path: row j of the output reads input rows 0..j only."""

from __future__ import annotations

import pytest
import torch

from spectramr.models.generators.kspace_gpt import KSpaceGPT

_TINY = {
    "in_channels": 2,
    "out_channels": 2,
    "d_model": 16,
    "nhead": 2,
    "num_layers": 2,
    "dim_feedforward": 32,
    "image_size": 8,
    "patch_size": 4,
}


def _build(**kwargs):
    from spectramr.models.construction.construct import construct_generator

    return construct_generator("kspace_gpt", **_TINY, **kwargs).eval()


def _rows_changed(model: torch.nn.Module, row: int) -> torch.Tensor:
    torch.manual_seed(0)
    x = torch.randn(1, 2, 8, 8)
    perturbed = x.clone()
    perturbed[:, :, row] += 1.0
    with torch.no_grad():
        delta = (model(perturbed) - model(x)).abs().amax(dim=(0, 1, 3))
    return delta > 0


def test_factory_builds_the_causal_path_and_no_row_sees_a_later_one() -> None:
    model = _build(causal_mask=True, max_seq_length=8)
    assert isinstance(model, KSpaceGPT) and model.causal_mask
    changed = _rows_changed(model, row=3)
    assert not changed[:3].any()
    assert changed[3:].all()


def test_planted_the_bidirectional_twin_leaks_later_rows_backwards() -> None:
    # Row 7 sits in the second patch row; rows 0-3 (the first) change only through attention.
    model = _build(causal_mask=False)
    assert _rows_changed(model, row=7)[:4].any()


def test_too_many_lines_raise() -> None:
    model = KSpaceGPT(**_TINY, causal_mask=True, max_seq_length=4).eval()
    with pytest.raises(ValueError, match="exceed max_seq_length"):
        model(torch.zeros(1, 2, 8, 8))


def test_a_line_length_other_than_img_size_raises() -> None:
    model = KSpaceGPT(**_TINY, causal_mask=True).eval()
    with pytest.raises(ValueError, match="img_size"):
        model(torch.zeros(1, 2, 8, 6))


def test_max_seq_length_without_the_causal_path_raises() -> None:
    with pytest.raises(ValueError, match="unread with causal_mask=False"):
        KSpaceGPT(**_TINY, max_seq_length=8)


def _rollout_model(**kwargs) -> KSpaceGPT:
    torch.manual_seed(0)
    return KSpaceGPT(
        d_model=32, nhead=4, num_layers=2, dim_feedforward=64, image_size=8, causal_mask=True, **kwargs
    ).eval()


def test_a_rollout_reads_each_row_it_filled_in() -> None:
    model = _rollout_model(rollout=True)
    x = torch.randn(2, 2, 8, 8)
    x[:, :, [2, 3, 6]] = 0.0
    out, filled = model(x), x.clone()
    for row in (2, 3, 6):
        # The one-pass output on what was filled so far, this row still empty.
        one_pass = model._forward_causal_lines(filled, 0.0)[:, :, row]
        torch.testing.assert_close(out[:, :, row], one_pass, atol=1e-5, rtol=1e-4)
        filled[:, :, row] = out[:, :, row]
    assert not torch.allclose(out[:, :, 3], model._forward_causal_lines(x, 0.0)[:, :, 3])


def test_a_measured_plane_rolls_out_as_one_pass() -> None:
    model, x = _rollout_model(), torch.randn(1, 2, 8, 8)
    torch.testing.assert_close(model.generate(x), model(x), atol=1e-5, rtol=1e-4)


def test_the_field_changes_the_prediction_and_is_required() -> None:
    model, x = _rollout_model(condition_on_field=True), torch.randn(2, 2, 8, 8)
    low, high = (model(x, field_strength=torch.tensor([f, f])) for f in (0.05, 3.0))
    assert not torch.allclose(low, high)
    with pytest.raises(ValueError, match="field_strength"):
        model(x)
    with pytest.raises(ValueError, match="rollout"):
        KSpaceGPT(rollout=True)
