"""The shells' one refusal text, kept in Python for the store misses only Python sees."""

from __future__ import annotations

import inspect

import pytest

from spectramr.data.plane.datasets._refusal import planned

pytest.importorskip("spectramr.data.plane.datasets.m4raw", exc_type=ImportError)
from spectramr.data.plane.datasets import m4raw_stores


def test_the_text_names_the_class_the_option_and_the_owner():
    e = planned("M4RawRepetitionDataset", "m4raw_dataset.py", "x")
    assert isinstance(e, NotImplementedError)
    assert str(e) == (
        "plane M4RawRepetitionDataset: x is not ported yet (data/datasets/m4raw_dataset.py "
        "serves it); see the port table in native/README.md."
    )


def test_the_template_is_owned_by_rust_alone():
    assert "is not ported yet" not in inspect.getsource(planned)


def test_the_m4raw_store_misses_raise_the_one_text():
    assert str(m4raw_stores._planned("y")) == str(
        planned("M4RawRepetitionDataset", "m4raw_dataset.py", "y")
    )
