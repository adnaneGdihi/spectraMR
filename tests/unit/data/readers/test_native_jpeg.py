"""The JPEG reader is within spectramr_io's pinned bound of Pillow, and the adapter routes through it."""

from __future__ import annotations

import io

import numpy as np
import pytest

from spectramr.data.io_native_routes import load_luma_native
from spectramr.data.readers import Selector, read
from tests.utils.pil_oracle import Image

pytestmark = pytest.mark.differential

#: The measured worst case of the decoder against libjpeg-turbo, plus one (core/jpeg_read.rs).
MAX_DIFF = {None: 6, "L": 3}


def _write(tmp_path, rgb: bool, quality: int, subsampling: int = 2):
    y, x = np.mgrid[0:61, 0:83]
    base = [127 + 100 * np.sin(x / (7 + 5 * c)) * np.cos(y / (11 + 3 * c)) for c in range(3)]
    a = np.clip(np.stack(base, -1) + np.random.default_rng(0).normal(0, 12, (61, 83, 3)), 0, 255)
    a = a.astype(np.uint8) if rgb else a[..., 0].astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, "JPEG", quality=quality, subsampling=subsampling)
    path = tmp_path / f"a{int(rgb)}{quality}{subsampling}.jpg"
    path.write_bytes(buf.getvalue())
    return path


@pytest.mark.parametrize("mode", [None, "L"])
@pytest.mark.parametrize(
    ("rgb", "quality", "subsampling"), [(True, 80, 2), (True, 95, 0), (False, 90, 0)]
)
def test_the_decode_is_within_the_bound_of_pillow(
    tmp_path, mode, rgb, quality, subsampling
) -> None:
    path = _write(tmp_path, rgb, quality, subsampling)
    want = np.asarray(Image.open(path).convert(mode) if mode else Image.open(path))
    got = read(path, Selector(mode=mode)).array.numpy()
    assert (
        got.shape == want.shape
        and np.abs(got.astype(int) - want.astype(int)).max() <= MAX_DIFF[mode]
    )


def test_a_decode_outside_the_bound_would_be_caught(tmp_path) -> None:
    path = _write(tmp_path, True, 80)
    want = np.asarray(Image.open(path).convert("L")).astype(int)
    got = read(path, Selector(mode="L")).array.numpy().astype(int)
    got.flat[0] = want.flat[0] + MAX_DIFF["L"] + 1
    assert np.abs(got - want).max() > MAX_DIFF["L"]


def test_the_luma_route_reads_a_jpeg_through_the_facade(tmp_path) -> None:
    path = _write(tmp_path, True, 85)
    want = np.asarray(Image.open(path).convert("L"))
    got = load_luma_native(path).numpy()
    assert got.dtype == np.uint8 and np.abs(got.astype(int) - want.astype(int)).max() <= MAX_DIFF["L"]
