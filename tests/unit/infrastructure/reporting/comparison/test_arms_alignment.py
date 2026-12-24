"""Cross-arm case alignment, split out of ``comparison.arms``."""

from __future__ import annotations

import numpy as np

from spectramr.infrastructure.reporting.comparison.arms_alignment import _target_key, align_cases


def _case(value: float, r: int) -> dict:
    return {"target": np.full((4, 4), value), "acceleration": r}


def test_target_key_ignores_scale_and_keeps_acceleration():
    assert _target_key(_case(1.0, 4)) == _target_key(_case(2.0, 4))
    assert _target_key(_case(1.0, 4)) != _target_key(_case(1.0, 8))


def test_align_keeps_only_cases_every_arm_has():
    arms = {"a": [_case(1.0, 4)], "b": [_case(1.0, 4), _case(3.0, 4)]}
    assert len(align_cases(arms, max_rows=5)) == 1


def test_an_arm_without_cases_aligns_to_nothing():
    assert align_cases({"a": [_case(1.0, 4)], "b": []}, max_rows=5) == []
