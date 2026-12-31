"""What the arm says about a raw scan, and the refusal when it and the setting disagree."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from spectramr.data.scan_import.settings import settled_oversampling, settled_readout_axis


def _arm(axis: int | None = None, crop: list[int] | None = None):
    acquisition = None if axis is None else SimpleNamespace(phase_encode_axis=axis)
    processing = SimpleNamespace(image_domain_crop_or_pad=crop)
    return SimpleNamespace(data=SimpleNamespace(acquisition=acquisition, processing=processing))


def test_the_readout_axis_is_the_one_the_lines_do_not_step_along():
    assert settled_readout_axis(_arm(-1), None, "k") == "first"
    assert settled_readout_axis(_arm(-2), "last", "k") == "last"
    assert settled_readout_axis(_arm(), "first", "k") == "first"
    with pytest.raises(ValueError, match="k last contradicts"):
        settled_readout_axis(_arm(-1), "last", "k")
    with pytest.raises(ValueError, match="give k"):
        settled_readout_axis(_arm(), None, "k")


def test_an_arm_that_crops_in_its_loader_gets_the_scan_as_acquired():
    assert settled_oversampling(_arm(crop=[8, 8]), None, "k") == "keep"
    assert settled_oversampling(_arm(), None, "k") is None
    with pytest.raises(ValueError, match="k remove contradicts"):
        settled_oversampling(_arm(crop=[8, 8]), "remove", "k")
