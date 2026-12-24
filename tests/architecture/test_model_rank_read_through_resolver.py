"""Fitness function: every consumer reads a model's rank through the registry resolver.

The intent law of ``verification/bend/dispatch/spatial_rank``: the rank a run builds is
``resolve_model_spatial_dims``'s, never the raw ``model.spatial_dims`` (schema default 2).
The Bend proof covers the resolver; this scan covers who calls it. No baseline: src/
has no raw read today. Blind spot: a block bound to another name (``stage_cfg``).
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from ._fitness_lib import parse_file, src_files

pytestmark = pytest.mark.architecture

REPO = Path(__file__).resolve().parents[2]

_OWNER = "src/spectramr/models/registry.py"


def raw_rank_reads(tree: ast.AST) -> int:
    """``<x>.model.spatial_dims`` and ``getattr(<x>.model, "spatial_dims", ...)`` reads."""
    found = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "spatial_dims":
            found += isinstance(node.value, ast.Attribute) and node.value.attr == "model"
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in {"getattr", "hasattr"}
            and len(node.args) >= 2
            and isinstance(node.args[0], ast.Attribute)
            and node.args[0].attr == "model"
            and isinstance(node.args[1], ast.Constant)
            and node.args[1].value == "spatial_dims"
        ):
            found += 1
    return found


def test_no_consumer_reads_the_raw_rank() -> None:
    offenders = []
    for path in src_files(REPO / "src" / "spectramr"):
        name = str(path.relative_to(REPO))
        if name != _OWNER and raw_rank_reads(parse_file(path)):
            offenders.append(name)
    assert not offenders, f"read resolve_model_spatial_dims, not model.spatial_dims: {offenders}"


@pytest.mark.parametrize(
    "src",
    [
        "r = config.model.spatial_dims",
        "r = self.config.model.spatial_dims == 3",
        'r = getattr(config.model, "spatial_dims", None) == 1',
        "def f(cfg):\n    if True:\n        return [cfg.model.spatial_dims for _ in ()]",
    ],
)
def test_planted_raw_rank_read_is_found(src: str) -> None:
    assert raw_rank_reads(ast.parse(src)) == 1


def test_resolver_call_is_not_a_raw_read() -> None:
    assert raw_rank_reads(ast.parse("r = resolve_model_spatial_dims(config.model)")) == 0
