"""The BraTS mask loader on a planted mask: orientation, size in mm, codes."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

_PATH = Path(__file__).parents[3] / "scripts" / "data" / "scanner_twin" / "brats_lesion.py"
_spec = importlib.util.spec_from_file_location("brats_lesion", _PATH)
assert _spec is not None and _spec.loader is not None
brats = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(brats)

#: 1 mm cells, 80 mm field of view: the 40 pixel mask sits 20 cells in.
MAPS = SimpleNamespace(pd=torch.zeros(80, 80), fov_mm=(80.0, 80.0))


def planted(tmp_path: Path, *extra: int) -> Path:
    code = np.zeros((40, 40), dtype=np.uint8)
    code[5:9, 25:35] = 255  # near the top right: every flip and turn moves it
    code[20:24, 4:6] = 127
    code[30, 30] = 63
    for i, value in enumerate(extra):
        code[0, i] = value
    path = tmp_path / "mask.png"
    Image.fromarray(code).save(path)
    return path


def rows_cols(mask: torch.Tensor) -> tuple[int, int, int, int]:
    r, c = mask.nonzero().T
    return int(r.min()), int(r.max()), int(c.min()), int(c.max())


def test_each_code_lands_where_it_was_stored(tmp_path):
    masks = brats.load_masks(planted(tmp_path), MAPS, 1.0)
    assert rows_cols(masks["tumour_rim"]) == (25, 28, 45, 54)
    assert rows_cols(masks["oedema"]) == (40, 43, 24, 25)
    assert rows_cols(masks["tumour_core"]) == (50, 50, 50, 50)
    assert list(masks) == ["oedema", "tumour_rim", "tumour_core"]


def test_a_quarter_turn_is_anticlockwise(tmp_path):
    rim = brats.load_masks(planted(tmp_path), MAPS, 1.0, quarter_turns=1)["tumour_rim"]
    assert rows_cols(rim) == (25, 34, 25, 28)


@pytest.mark.parametrize("pixel_mm", [0.5, 1.0, 2.0])
def test_the_area_is_that_of_the_mask_in_mm(tmp_path, pixel_mm):
    rim = brats.load_masks(planted(tmp_path), MAPS, pixel_mm)["tumour_rim"]
    assert int(rim.sum()) == 40 * pixel_mm**2


def test_an_unknown_code_is_refused(tmp_path):
    with pytest.raises(ValueError, match="coded 0, 63, 127, 255"):
        brats.load_masks(planted(tmp_path, 200), MAPS, 1.0)
