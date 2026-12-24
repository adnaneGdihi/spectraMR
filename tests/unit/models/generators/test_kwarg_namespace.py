"""The name-only key scans the refusal rules run over a kwargs mapping."""

from __future__ import annotations

from spectramr.models.generators.kwarg_namespace import (
    keys_inside,
    keys_named_in,
    keys_outside,
    keys_with_prefix,
)

_KW = {"line_axis": -1, "line_axes": 0, "radial_band_k": 0, "radial_band_x": None, "depth": 4}


def test_a_prefix_scan_is_sorted_and_skips_the_unset_values() -> None:
    assert keys_with_prefix(_KW, "line_ax") == ["line_axes", "line_axis"]
    assert keys_with_prefix(_KW, "radial_band") == ["radial_band_k", "radial_band_x"]
    assert keys_with_prefix(_KW, "radial_band", unset=(None, 0)) == []
    assert keys_with_prefix(_KW, "radial_band", unset=(None,)) == ["radial_band_k"]


def test_set_scans_are_sorted() -> None:
    assert keys_outside(_KW, {"depth", "line_axis"}) == [
        "line_axes",
        "radial_band_k",
        "radial_band_x",
    ]
    assert keys_inside(_KW, {"depth", "line_axis", "absent"}) == ["depth", "line_axis"]


def test_a_named_key_is_a_whole_word_in_mapping_order() -> None:
    text = "model_kwargs.line_axis and depth are wrong; radial_band_kx is not a key"
    assert keys_named_in(_KW, text) == ("line_axis", "depth")
