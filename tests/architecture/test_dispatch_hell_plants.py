"""Planted chains for the dispatch-hell detector: red per shape, green per non-dispatch.

A branch is a distinct string value compared against one target. Repeating one literal
(``split == "val"`` in three places) or two (``reduction`` in ``mean``/``sum``) selects
between fewer than three things, so it is not a chain.
"""

from __future__ import annotations

import ast
import textwrap
from pathlib import Path

import pytest

from ._fitness_lib import _is_dispatch_home, find_string_dispatch

pytestmark = pytest.mark.architecture


def _hits(source: str) -> dict[str, int]:
    return dict(find_string_dispatch(ast.parse(textwrap.dedent(source)), min_branches=3))


RED = {
    "elif_chain": """
        def f(kind):
            if kind == "a":
                return 1
            elif kind == "b":
                return 2
            elif kind == "c":
                return 3
        """,
    "sequential_ifs": """
        def f(kind):
            if kind == "a":
                return 1
            if kind == "b":
                return 2
            if kind == "c":
                return 3
        """,
    "reversed_operands": """
        def f(kind):
            if "a" == kind:
                return 1
            if "b" == kind:
                return 2
            return 3 if "c" == kind else 0
        """,
    "attribute_target": """
        def f(cfg):
            if cfg.mode == "a":
                return 1
            if cfg.mode == "b":
                return 2
            if cfg.mode == "c":
                return 3
        """,
    "comprehension_and_lambda": """
        def f(rows):
            pick = lambda r: 1 if r.kind == "a" else 2
            return [pick(r) for r in rows if r.kind == "b" or r.kind == "c"]
        """,
}


@pytest.mark.parametrize("name", sorted(RED))
def test_a_three_value_chain_is_flagged(name: str) -> None:
    assert _hits(RED[name]) == {"f": 3}, name


def test_a_method_and_its_nested_function_are_named_by_qualname() -> None:
    hits = _hits(
        """
        class C:
            def m(self, kind):
                def inner(k):
                    return {"a" == k, "b" == k, "c" == k}
                return inner(kind)
        """
    )
    assert hits == {"C.m": 3, "C.m.inner": 3}


GREEN = {
    "one_literal_three_times": """
        def f(split):
            if split == "val":
                a = 1
            b = 2 if split == "val" else 3
            return a if split == "val" else b
        """,
    "two_literals_many_times": """
        def f(reduction, x):
            if reduction == "mean":
                return x
            if reduction == "sum":
                return x
            return x if reduction == "mean" or reduction == "sum" else None
        """,
    "dict_table_lookup": """
        _TABLE = {"a": 1, "b": 2, "c": 3}

        def f(kind):
            return _TABLE[kind]
        """,
    "three_targets_one_literal_each": """
        def f(a, b, c):
            return a == "x" and b == "y" and c == "z"
        """,
}


@pytest.mark.parametrize("name", sorted(GREEN))
def test_fewer_than_three_values_per_target_is_not_flagged(name: str) -> None:
    assert _hits(GREEN[name]) == {}, name


def test_a_registry_home_is_exempt_and_an_ordinary_module_is_not() -> None:
    from ._fitness_lib import SRC_ROOT

    assert _is_dispatch_home(SRC_ROOT / "models" / "losses" / "registry.py")
    assert not _is_dispatch_home(SRC_ROOT / "models" / "losses" / "complex_losses.py")
    assert isinstance(SRC_ROOT, Path)
