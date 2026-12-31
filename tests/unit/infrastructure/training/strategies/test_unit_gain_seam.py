"""The seam is silent without the loss, stays on measured lines, and refuses an image model."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from spectramr.infrastructure.training.strategies.unit_gain_seam import change_forward_context

KSPACE = SimpleNamespace(input_type="kspace", output_type="kspace")


def test_no_loss_no_forward() -> None:
    assert change_forward_context({"l2": None}, KSPACE, torch.ones(1, 8, 4, 4), lambda x: x) == {}


def test_the_change_stays_on_the_measured_lines() -> None:
    x = torch.ones(1, 8, 4, 4)
    x[..., 1] = 0
    f = change_forward_context({"unit_gain": None}, KSPACE, x, lambda z: z)["change_forward"]
    moved = f(torch.ones(1, 4, 4, 4, dtype=torch.complex64)) - x
    assert moved[..., 1].abs().sum() == 0
    assert (moved[:, 0::2, :, 0] == 1).all() and moved[:, 1::2].abs().sum() == 0


def test_an_image_model_is_refused() -> None:
    image = SimpleNamespace(input_type="image", output_type="image")
    with pytest.raises(ValueError, match="unit_gain"):
        change_forward_context({"unit_gain": None}, image, torch.ones(1), lambda x: x)
