"""A record's scan values against the config, with planted disagreements."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from spectramr.data.index.scan_records import check_scan_values, record_images, record_series


def _check(record: dict, defaults: dict, *, enabled: bool = True) -> None:
    block = SimpleNamespace(enabled=enabled, source="yaml_inline", defaults=defaults, fields=[])
    check_scan_values(block, [{"subject_id": "s", **record}])


@pytest.mark.parametrize(
    ("record", "defaults"),
    [
        ({"flip_angle_deg": [3.0, 20.0]}, {"FA": [3.0, 20.0]}),
        ({"repetition_time_ms": 6.6}, {"TR": 6.6}),
        ({"repetition_time_ms": 6.6}, {"TR": [6.6, 6.6]}),
        ({"echo_time_ms": [10.0, 20.0]}, {"FA": 5.0}),  # not stated in the config
        ({"saturation_offset_ppm": [-3.5, 3.5]}, {"offset_ppm": [-3.5, 3.5]}),
        ({"asl_label": [1, -1]}, {"asl_label": [1, -1]}),
        ({"field_strength_t": 3.0}, {"B0": 3.0}),
        ({"label_duration_ms": 1800.0}, {"LD": 1800.0}),
        ({"input_paths": ["4d.nii.gz"], "b_values": [0, 800]}, {}),  # one file, not here
        ({}, {"TE": [10.0, 20.0]}),  # not stated in the record
    ],
)
def test_values_that_agree_or_are_stated_once_pass(record, defaults) -> None:
    _check(record, defaults)


@pytest.mark.parametrize(
    ("key", "field"),
    [
        ("flip_angle_deg", "FA"),
        ("repetition_time_ms", "TR"),
        ("echo_time_ms", "TE"),
        ("inversion_time_ms", "TI"),
        ("b_values", "b_value"),
        ("label_duration_ms", "LD"),
    ],
)
@pytest.mark.parametrize("planted", [[20.0, 3.0], [3.0, 21.0], [3.0], [3.0, 20.0, 30.0]])
def test_planted_another_order_value_or_count_raises(key, field, planted) -> None:
    with pytest.raises(ValueError, match=rf"{key}.*defaults\.{field}"):
        _check({key: [3.0, 20.0]}, {field: planted})


def test_a_record_s_own_values_go_to_their_batch_keys() -> None:
    record = {
        "subject_id": "s",
        "b_values": [0, 800],
        "post_label_delay_ms": [1500.0, 1800.0],
        "asl_label": [1, -1],
        "saturation_offset_ppm": [-3.5, 3.5],
        "flip_angle_deg": [5.0, 20.0],
    }
    assert record_series(record) == {
        "b_values": [0.0, 800.0],
        "post_label_delay_ms": [1500.0, 1800.0],
        "asl_label": [1.0, -1.0],
        "offsets_ppm": [-3.5, 3.5],
    }
    assert record_series({"input_paths": ["a"]}) == {}


@pytest.mark.parametrize(
    ("key", "planted", "says"),
    [
        ("b_values", [], "must be finite"),
        ("b_values", [0.0, -1.0], "must be >= 0"),
        ("b_values", [0.0, float("nan")], "must be finite"),
        ("post_label_delay_ms", [1.5, 1.8], "state it in ms"),
        ("post_label_delay_ms", [-100.0, 1800.0], "must be >= 0"),
        ("asl_label", [1.0, 0.0], "each value is one of"),
        ("saturation_offset_ppm", [float("inf"), 0.0], "must be finite"),
    ],
)
def test_planted_values_a_record_cannot_mean(key, planted, says) -> None:
    with pytest.raises(ValueError, match=f"{key}.*{says}"):
        record_series({"subject_id": "s", key: planted})


def test_planted_a_field_left_to_the_records_that_one_of_them_lacks() -> None:
    block = SimpleNamespace(enabled=True, source="yaml_inline", defaults={}, fields=["PLD"])
    records = [{"subject_id": "a", "post_label_delay_ms": [1800.0]}, {"subject_id": "b"}]
    check_scan_values(block, records[:1])
    with pytest.raises(ValueError, match=r"1 record.*no post_label_delay_ms.*'b'"):
        check_scan_values(block, records)


def test_the_volumes_of_one_file_are_its_images(tmp_path) -> None:
    nib = pytest.importorskip("nibabel", reason="4-D input NOT TESTED: nibabel is missing")
    path = str(tmp_path / "dwi.nii.gz")
    nib.save(nib.Nifti1Image(np.zeros((4, 4, 2, 3), np.float32), np.eye(4)), path)
    assert record_images({"input_paths": [path]}) == 3
    _check({"input_paths": [path], "b_values": [0, 400, 800]}, {})
    with pytest.raises(ValueError, match="lists 2 b_values for 3 images"):
        _check({"input_paths": [path], "b_values": [0, 400]}, {})
    with pytest.raises(ValueError, match="lists 1 asl_label for 2 images"):
        _check({"input_paths": ["a.nii", "b.nii"], "asl_label": [1]}, {})
