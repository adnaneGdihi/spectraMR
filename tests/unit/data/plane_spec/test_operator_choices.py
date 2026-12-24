"""``data`` fields that choose a model or operator leave the plane digest alone; others move it."""

from __future__ import annotations

import pytest

from spectramr.data.plane_spec.canonical import OPERATOR_CHOICES
from spectramr.data.plane_spec.spec import build_plane_spec
from tests.unit.data.plane_spec._settings import make_settings

#: A non-default value for every excluded field.
_OTHER_VALUE = {"nufft_backend": "native"}


def test_every_excluded_field_has_a_planted_value_and_is_a_data_field() -> None:
    assert set(_OTHER_VALUE) == set(OPERATOR_CHOICES)
    assert set(type(make_settings().data).model_fields) >= OPERATOR_CHOICES


@pytest.mark.parametrize("field", sorted(OPERATOR_CHOICES))
def test_an_operator_choice_leaves_the_digest_unchanged(field: str) -> None:
    base = build_plane_spec(make_settings())
    changed = make_settings(**{f"data__{field}": _OTHER_VALUE[field]})
    assert getattr(changed.data, field) == _OTHER_VALUE[field]
    assert build_plane_spec(changed).digest() == base.digest()


def test_any_other_data_field_still_moves_it() -> None:
    base = build_plane_spec(make_settings())
    assert build_plane_spec(make_settings(data__slice_cache_size=7)).digest() != base.digest()
