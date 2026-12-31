import pytest
import torch

from spectramr.core.segmentation import (
    labels_from_target,
    mean_foreground_dice,
    normalise_segmentation_input,
)


def test_zscore_is_per_sample():
    image = torch.stack([torch.arange(16.0), torch.arange(16.0) * 7 + 3]).reshape(2, 1, 4, 4)
    out = normalise_segmentation_input(image, "zscore")
    torch.testing.assert_close(out[0], out[1])
    assert normalise_segmentation_input(image, "none") is image
    with pytest.raises(ValueError, match="minmax"):
        normalise_segmentation_input(image, "minmax")


@pytest.mark.parametrize("value", [0.5, 3.0, -1.0])
def test_a_scaled_or_interpolated_label_map_raises(value):
    target = torch.zeros(1, 1, 4, 4)
    target[0, 0, 0, 0] = value
    with pytest.raises(ValueError, match="not a label map"):
        labels_from_target(target, 3)


def test_foreground_dice_ignores_background():
    target = torch.tensor([[1, 1, 0, 2]])
    pred = torch.tensor([[1, 0, 0, 2]])
    assert mean_foreground_dice(pred, target, 3).item() == pytest.approx((2 / 3 + 1) / 2)
    empty = torch.zeros(1, 4, dtype=torch.long)
    assert mean_foreground_dice(empty, empty, 3).item() == 1.0
