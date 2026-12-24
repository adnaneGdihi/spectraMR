"""A record's scan values against the config, with planted disagreements."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from spectramr.data.index.scan_records import check_scan_values


def _check(record: dict, defaults: dict, *, enabled: bool = True) -> None:
    block = SimpleNamespace(enabled=enabled, source="yaml_inline", defaults=defaults)
    check_scan_values(block, [{"subject_id": "s", **record}])


@pytest.mark.parametrize(
    ("record", "defaults"),
    [
        ({"flip_angle_deg": [3.0, 20.0]}, {"FA": [3.0, 20.0]}),
        ({"repetition_time_ms": 6.6}, {"TR": 6.6}),
        ({"repetition_time_ms": 6.6}, {"TR": [6.6, 6.6]}),
        ({"echo_time_ms": [10.0, 20.0]}, {"FA": 5.0}),  # not stated in the config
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
    ],
)
@pytest.mark.parametrize("planted", [[20.0, 3.0], [3.0, 21.0], [3.0], [3.0, 20.0, 30.0]])
def test_planted_another_order_value_or_count_raises(key, field, planted) -> None:
    with pytest.raises(ValueError, match=rf"{key}.*defaults\.{field}"):
        _check({key: [3.0, 20.0]}, {field: planted})
