"""``data/normalization/kspace_knobs.py``: the declared knobs are read or the read raises."""

from __future__ import annotations

import pytest

from spectramr.data.normalization.kspace_knobs import spec_kwargs_from_data_config

PROCESSING = {
    "enable_kspace_normalization": True,
    "kspace_percentile": 0.95,
    "enable_log_scaling": True,
    "kspace_scale_domain": "image",
    "log_scaling_center_fraction": 0.25,
}


def test_the_nested_block_is_read_as_declared():
    kw = spec_kwargs_from_data_config({"processing": dict(PROCESSING)})
    assert kw["enabled"] and kw["log_scaling"] and kw["percentile"] == 0.95
    assert kw["scale_domain"] == "image" and kw["scale_reference"] == "target"


def test_a_block_that_omits_a_knob_raises():
    partial = {k: v for k, v in PROCESSING.items() if k != "kspace_percentile"}
    with pytest.raises(AttributeError, match="kspace_percentile"):
        spec_kwargs_from_data_config({"processing": partial})


def test_nothing_declared_resolves_to_no_overrides():
    assert spec_kwargs_from_data_config({}) == {}
