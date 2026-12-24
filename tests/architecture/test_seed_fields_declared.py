"""Fitness function: every config field that names a seed is bound to a stream or declared uncontrolled.

A field that holds a seed but is neither bound to a handler stream nor listed with the batch that
migrates it is a seed a user can set that the handler neither controls nor reports.
"""

from __future__ import annotations

import ast
import re

import pytest

from spectramr.core.seed_streams import SEED_FIELD_BINDINGS, STREAM_SPECS, UNCONTROLLED_SEED_FIELDS

from ._fitness_lib import REPO_ROOT, _parse

pytestmark = pytest.mark.architecture

CONFIG_ROOT = REPO_ROOT / "src" / "spectramr" / "config"
# A seed VALUE field; a count of seeds, a fraction named for seeding, or a plural list is not one.
_SEED_FIELD = re.compile(r"(^|_)seed$")
_NOT_SEEDS = frozenset({"n_seeds_per_setting", "seed_mask_lf_fraction", "fit_seeds"})


def seed_fields(tree: ast.Module) -> set[str]:
    """``Class.field`` for each annotated class attribute that holds a seed value."""
    found: set[str] = set()
    for cls in ast.walk(tree):
        if not isinstance(cls, ast.ClassDef):
            continue
        for stmt in cls.body:
            if (
                isinstance(stmt, ast.AnnAssign)
                and isinstance(stmt.target, ast.Name)
                and _SEED_FIELD.search(stmt.target.id)
                and stmt.target.id not in _NOT_SEEDS
            ):
                found.add(f"{cls.name}.{stmt.target.id}")
    return found


def unbound(fields: set[str]) -> set[str]:
    return fields - set(SEED_FIELD_BINDINGS) - set(UNCONTROLLED_SEED_FIELDS)


def _scan() -> set[str]:
    out: set[str] = set()
    for path in sorted(CONFIG_ROOT.rglob("*.py")):
        tree = _parse(path)
        if tree is None:
            raise AssertionError(f"{path} does not parse; the seed-field gate cannot read it")
        out |= seed_fields(tree)
    return out


def test_every_seed_field_is_bound_or_declared_uncontrolled() -> None:
    assert not unbound(_scan()), (
        "Bind the field in core.seed_streams.SEED_FIELD_BINDINGS or list it in "
        f"UNCONTROLLED_SEED_FIELDS with the batch that migrates it: {sorted(unbound(_scan()))}"
    )


def test_no_declaration_names_a_field_that_no_longer_exists() -> None:
    stale = (set(SEED_FIELD_BINDINGS) | set(UNCONTROLLED_SEED_FIELDS)) - _scan()
    assert not stale, f"declared seed fields absent from the config schemas: {sorted(stale)}"


def test_bound_streams_exist() -> None:
    known = {s.value for s in STREAM_SPECS} | {"master"}
    assert set(SEED_FIELD_BINDINGS.values()) <= known


def test_an_uncontrolled_entry_states_why_and_names_a_real_replacement_key() -> None:
    from spectramr.config.schemas.seeds import RunSeedsSchema

    assert all(f.reason for f in UNCONTROLLED_SEED_FIELDS.values())
    keys = {f.seeds_key for f in UNCONTROLLED_SEED_FIELDS.values()} - {None}
    assert keys <= set(RunSeedsSchema.model_fields)


_RED = {
    "plain": "class A:\n    foo_seed: int = 0",
    "bare_seed": "class A:\n    seed: int = 0",
    "optional": "class A:\n    bar_seed: int | None = None",
    "field_call": "class A:\n    split_seed: int = Field(default=1)",
}
_GREEN = {
    "count": "class A:\n    n_seeds_per_setting: int = 5",
    "fraction": "class A:\n    seed_mask_lf_fraction: float = 0.5",
    "plural": "class A:\n    fit_seeds: int = 3",
    "campaign_tag": "class A:\n    tags: dict = {}",
    "not_annotated": "class A:\n    foo_seed = 0",
}


@pytest.mark.parametrize("shape", sorted(_RED))
def test_planted_unbound_field_is_reported(shape: str) -> None:
    assert len(unbound(seed_fields(ast.parse(_RED[shape])))) == 1


@pytest.mark.parametrize("shape", sorted(_GREEN))
def test_non_seed_fields_are_not_reported(shape: str) -> None:
    assert not seed_fields(ast.parse(_GREEN[shape]))
