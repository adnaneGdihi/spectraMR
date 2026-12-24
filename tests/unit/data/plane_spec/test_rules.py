"""The rules table: one row per owner choice; each listed reader takes its value from the table."""

import importlib
import inspect

import pytest

from spectramr.data.plane_spec.errors import PlaneRefused
from spectramr.data.plane_spec.rules import PLANE_RULES, rule, rule_values


def _reader(ref: str):
    module, _, qualname = ref.partition(":")
    obj = importlib.import_module(module)
    for part in filter(None, qualname.split(".")):
        obj = getattr(obj, part)
    return obj


READERS = [(row.id, ref) for row in PLANE_RULES.values() for ref in row.readers]


@pytest.mark.parametrize(("rule_id", "ref"), READERS)
def test_each_listed_reader_reads_its_rule_from_the_table(rule_id, ref):
    pytest.importorskip("spectramr_io")
    source = inspect.getsource(_reader(ref))
    assert f'rule("{rule_id}")' in source, ref


def test_a_rule_with_no_python_reader_is_only_the_rust_mask_seed():
    assert [row.id for row in PLANE_RULES.values() if not row.readers] == ["undersample.mask_seed"]


def test_the_mask_seed_is_42_and_not_the_line_mask_stream():
    assert rule("undersample.mask_seed").value == 42


def test_an_unknown_rule_id_raises_by_name():
    with pytest.raises(PlaneRefused, match=r"no\.such\.rule") as err:
        rule("no.such.rule")
    assert (err.value.area, err.value.kind) == ("rule", "no.such.rule")


def test_rule_values_are_sorted_and_complete():
    values = rule_values()
    assert list(values) == sorted(PLANE_RULES) and len(values) == 8


def test_every_rule_is_read_by_rust_and_its_owner_value_is_served():
    native = pytest.importorskip("spectramr_io")
    served = native.plane_table()["rule"]
    for rule_id, row in PLANE_RULES.items():
        assert rule_id in served, rule_id
        assert str(row.value) in served[rule_id]["options"], rule_id
