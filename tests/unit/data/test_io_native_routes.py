"""The native PNG pixel routes equal the Pillow conversions they replaced."""

from __future__ import annotations

import numpy as np
import pytest

from spectramr.data.io_native_routes import load_rgb_native
from tests.utils.pil_oracle import Image


@pytest.mark.differential
@pytest.mark.parametrize("mode", ["L", "LA", "P", "RGB", "RGBA"])
def test_rgb_pixels_equal_pillow_convert(tmp_path, mode):
    rng = np.random.default_rng(0)
    base = Image.fromarray(rng.integers(0, 256, (6, 9, 4), dtype=np.uint8), "RGBA")
    base.convert(mode).save(tmp_path / "x.png")
    with Image.open(tmp_path / "x.png") as im:
        want = np.asarray(im.convert("RGBA" if "A" in im.getbands() else "RGB"))
    got = load_rgb_native(tmp_path / "x.png")
    if mode == "P":  # the declared drift: the palette's transparency is kept as alpha
        assert got.shape[2] == 4 and np.array_equal(got[..., :3], want)
    else:
        assert np.array_equal(got, want)


def test_a_sixteen_bit_png_is_refused(tmp_path):
    Image.fromarray(np.zeros((4, 4), np.uint16)).save(tmp_path / "w.png")
    with pytest.raises(ValueError, match="8-bit"):
        load_rgb_native(tmp_path / "w.png")
