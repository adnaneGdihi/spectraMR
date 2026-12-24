"""Payload builders split out of ``examples_payloads``."""

from __future__ import annotations

import numpy as np
import pytest

from spectramr.infrastructure.reporting.catalog.examples_payloads_runs import (
    make_paired_rows,
    make_png_run,
)


def test_png_run_writes_one_real_and_fake_pair_per_pass():
    run = make_png_run(n_passes=2, size=16)
    assert len(list((run / "logs" / "metrics" / "real_images").glob("*_real_000.png"))) == 2
    assert len(list((run / "logs" / "metrics" / "fake_images").glob("*_fake_000.png"))) == 2


def test_paired_rows_is_a_non_empty_frame():
    assert not make_paired_rows().empty


@pytest.mark.differential
def test_the_png_run_pixels_equal_matplotlib_imsave(tmp_path):
    import matplotlib.image as mpimg
    from PIL import Image

    from spectramr.infrastructure.reporting.catalog.examples_payloads import make_phantom

    run = make_png_run(n_passes=1, size=48)
    [png] = sorted((run / "logs" / "metrics" / "real_images").glob("*.png"))
    mpimg.imsave(str(tmp_path / "old.png"), make_phantom(48, seed=0), cmap="gray", vmin=0, vmax=1)
    with Image.open(png) as got, Image.open(tmp_path / "old.png") as want:
        assert got.mode == want.mode == "RGBA"
        assert np.array_equal(np.asarray(got), np.asarray(want))
