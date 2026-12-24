"""png_io: the grid pixels equal what ``save_image`` writes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from torchvision.utils import save_image

from spectramr.shared.utils.png_io import png_grid_pixels
from tests.utils.png_fixture import open_png


def _pixels(path: Path) -> tuple[str, np.ndarray]:
    with open_png(path) as img:
        return img.mode, np.asarray(img).copy()


@pytest.mark.parametrize(
    ("shape", "kwargs"),
    [((1, 1, 37, 23), {}), ((4, 1, 16, 16), {"nrow": 4}), ((3, 3, 9, 11), {"nrow": 2})],
)
def test_the_pixels_match_save_image(tmp_path: Path, shape, kwargs) -> None:
    x = torch.rand(*shape, generator=torch.Generator().manual_seed(0)) * 1.2 - 0.1
    save_image(x, str(tmp_path / "ref.png"), **kwargs)
    _, ref = _pixels(tmp_path / "ref.png")
    new = png_grid_pixels(x, **kwargs)
    assert new.dtype == np.uint8
    np.testing.assert_array_equal(new, ref)
