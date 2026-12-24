"""Planted violations: each shape the native-kernel gate claims to catch turns it red."""

from __future__ import annotations

import pytest

from tests.architecture._native_kernel_gate import violations

AXES = ("a", "b", "c")
CLEAN_TAGS = {"a": "a", "b": None, "c": None}
CLEAN_BASE = {"noise": {"b"}, "motion": {"c"}}


def _run(axes=AXES, tags=None, declared=frozenset({"a"}), base=None):
    return violations(axes, tags or CLEAN_TAGS, declared, base or CLEAN_BASE)


def test_a_clean_partition_is_green():
    assert _run() == []


@pytest.mark.parametrize(
    ("kwargs", "needle"),
    [
        ({"base": {"noise": {"b"}}}, "c: torch kernel, in no baseline"),
        ({"base": {"noise": {"a", "b"}, "motion": {"c"}}}, "a: tagged native but still listed"),
        ({"tags": {"a": "b", "b": None, "c": None}}, "a: its kernel is tagged for 'b'"),
        ({"base": {"noise": {"b", "c"}, "motion": {"c"}}}, "c: listed in more than one"),
        ({"base": {"noise": {"b", "zz"}, "motion": {"c"}}}, "'zz', which is not a slice axis"),
        ({"declared": frozenset({"a", "q"})}, "no tagged registry kernel: ['q']"),
    ],
    ids=[
        "untagged-unlisted",
        "listed-but-native",
        "wrong-tag",
        "two-baselines",
        "unknown",
        "stray",
    ],
)
def test_each_planted_shape_is_red(kwargs, needle):
    assert any(needle in v for v in _run(**kwargs)), _run(**kwargs)
