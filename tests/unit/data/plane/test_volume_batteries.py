"""The plane keeps torchio's argument validation and Transform helpers, case by case.

Each case id's expected outcome (a value, or the exception type and message) was recorded from
torchio 1.2.1; nothing here imports torchio or the retired ``spectramr.data.volumes``.
"""

import json
from pathlib import Path

import pytest

import spectramr.data.plane as plane
from tests.unit.data.plane import _volume_batteries as B

GOLDEN = json.loads(Path(__file__).with_name("volume_batteries.json").read_text())
VALIDATION_IDS = [f"validation[{i}]" for i in range(len(B.VALIDATION))]


@pytest.mark.parametrize(("case", "spec"), zip(VALIDATION_IDS, B.VALIDATION, strict=True))
def test_an_invalid_argument_raises_torchios_exception_and_message(case, spec):
    name, kwargs = spec
    want = GOLDEN[case]
    assert want[0] != "ok", f"{case} no longer raises in the recording"
    got = B.outcome(lambda: getattr(plane, name)(**kwargs) and None)
    assert got == want


_HELPERS = None


def _helpers():
    global _HELPERS
    if _HELPERS is None:
        _HELPERS = B.helper_cases(plane.Transform, plane.RandomTransform, plane)
    return _HELPERS


def test_the_helper_battery_is_the_recorded_one():
    assert set(_helpers()) | set(VALIDATION_IDS) == set(GOLDEN)


@pytest.mark.parametrize("case", sorted(k for k in GOLDEN if not k.startswith("validation[")))
def test_a_transform_helper_gives_torchios_value_or_error(case):
    with plane.draw_scope("b2", seed=3):
        assert B.outcome(_helpers()[case]) == GOLDEN[case]


def test_a_sextet_of_the_wrong_length_raises_value_error():
    with plane.draw_scope("b2", seed=3), pytest.raises(ValueError):
        plane.RandomTransform.sample_uniform_sextet((0.0, 1.0, 2.0, 3.0))
