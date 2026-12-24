"""The canonical value form: sorted, tuple-valued, strict about what has no form."""

import dataclasses
import enum
from pathlib import Path

import pytest
from pydantic import BaseModel

from spectramr.config.schemas.data import DataSourceConfigSchema
from spectramr.data.plane_spec.canonical import declared_data, dumps, loads, plain
from spectramr.data.plane_spec.errors import PlaneRefused


class Color(enum.StrEnum):
    RED = "red"


@dataclasses.dataclass(frozen=True)
class Box:
    shape: tuple
    tags: frozenset


def test_insertion_order_does_not_change_the_bytes():
    assert dumps(plain({"b": 1, "a": 2})) == dumps(plain({"a": 2, "b": 1}))


def test_sets_sort_so_the_bytes_do_not_depend_on_the_hash_seed():
    assert dumps(plain(frozenset({"z", "a", "m"}))) == b'["a","m","z"]'


def test_one_fixed_encoding_of_none_bool_float_int_enum_path_dataclass():
    value = {
        "n": None,
        "t": True,
        "f": 1.0,
        "i": 1,
        "c": Color.RED,
        "p": Path("a/b"),
        "d": Box((1, 2), frozenset({3})),
    }
    assert dumps(plain(value)) == (
        b'{"c":"red","d":{"shape":[1,2],"tags":[3]},"f":1.0,"i":1,"n":null,"p":"a/b","t":true}'
    )


def test_loads_returns_tuples_so_a_round_trip_is_equal():
    value = plain({"a": [1, [2, 3]], "b": {"c": (4,)}})
    assert loads(dumps(value)) == value


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), object(), {1: 2}, b"x", 1j])
def test_a_value_without_a_canonical_form_raises(bad):
    with pytest.raises(PlaneRefused):
        plain(bad)


def test_the_refusal_names_where_the_value_sits():
    with pytest.raises(PlaneRefused, match=r"\$\.a\[1\]"):
        plain({"a": (1, object())})


class _Data(BaseModel):
    source: DataSourceConfigSchema
    kept: int = 1
    dropped: int = 2


def test_declared_data_drops_the_excluded_fields_and_stamps_the_declared_root(
    monkeypatch, tmp_path
):
    monkeypatch.delenv("SPECTRAMR_ROOT", raising=False)
    monkeypatch.delenv("SPECTRAMR_LEGACY_CLUSTER_PREFIX", raising=False)
    monkeypatch.chdir(tmp_path)
    out = declared_data(_Data(source=DataSourceConfigSchema(root="rel")), frozenset({"dropped"}))
    assert "dropped" not in out and out["kept"] == 1
    assert (out["source"]["root"], out["source"]["root_base"]) == ("rel", "cwd")


def test_declared_data_without_a_source_block_is_the_plain_block():
    class NoSource(BaseModel):
        kept: int = 1

    assert declared_data(NoSource(), frozenset()) == {"kept": 1}
