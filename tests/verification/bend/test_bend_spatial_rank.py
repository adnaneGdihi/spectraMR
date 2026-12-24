"""``resolve_model_spatial_dims`` matches the proven rank model on every combination.

The model registry entry is stubbed per case, so every pairing of YAML rank, explicit or
defaulted key (including the duck-typed probe block, which has no ``model_fields_set``)
and native rank declaration is enumerated without populating the model registry. The
real ``get_model_capabilities`` reads the stub, so each way an entry can be unannotated
(no entry, no capabilities, a non-``ModelCapabilities`` value, an all-default or a
rank-less one) is resolved by the code that runs.
"""

from __future__ import annotations

import dataclasses
import itertools
from types import SimpleNamespace

import pytest
from bend_toolchain import BEND_ROOT, assert_agrees, bend_bool, cases_program

from spectramr.models import registry
from spectramr.models.capabilities import ModelCapabilities
from spectramr.models.registry_capability_queries import resolve_model_spatial_dims

pytestmark = pytest.mark.formal

MODEL = BEND_ROOT / "dispatch" / "spatial_rank" / "model.bend"
STUB = "bend_spatial_rank_stub"
ABSENT = object()

# Every field annotated (the values are irrelevant to the rank), declaring rank 2.
_FULL = dataclasses.replace(
    ModelCapabilities(
        **dict.fromkeys((f.name for f in dataclasses.fields(ModelCapabilities)), True)
    ),
    spatial_dims=(2,),
)

#: label -> (the registry entry, or ABSENT; the native rank the entry declares).
SHAPES: dict[str, tuple[object, tuple[int, ...] | None]] = {
    "unregistered": (ABSENT, None),
    "no capabilities": ({}, None),
    "capabilities not a ModelCapabilities": ({"capabilities": None}, None),
    "all default": ({"capabilities": ModelCapabilities()}, None),
    "annotated without a rank": ({"capabilities": ModelCapabilities(accepts_complex=True)}, None),
    "every field annotated": ({"capabilities": _FULL}, (2,)),
    **{
        f"ranks {n}": ({"capabilities": ModelCapabilities(spatial_dims=n)}, n)
        for n in [(2,), (3,), (2, 3), (1, 2, 3), ()]
    },
}

RANKS = [1, 2, 3]
SET_BY = ["explicit", "default", "probe"]
CASES = list(itertools.product(RANKS, SET_BY, SHAPES))
REFUSED = 0


def _block(rank: int, set_by: str) -> SimpleNamespace:
    block = SimpleNamespace(model_type=STUB, spatial_dims=rank)
    if set_by != "probe":
        block.model_fields_set = {"spatial_dims"} if set_by == "explicit" else set()
    return block


def _python_side(case, monkeypatch, resolve=resolve_model_spatial_dims) -> int:
    rank, set_by, shape = case
    entry = SHAPES[shape][0]
    if entry is ABSENT:
        monkeypatch.delitem(registry.MODEL_REGISTRY, STUB, raising=False)
    else:
        monkeypatch.setitem(registry.MODEL_REGISTRY, STUB, entry)
    try:
        return resolve(_block(rank, set_by))
    except ValueError:
        return REFUSED


def _native(native: tuple[int, ...] | None) -> str:
    if native is None:
        return "M.Unannotated{}"
    if len(native) == 1:
        return f"M.One{{{native[0]}}}"
    return f"M.Many{{[{', '.join(map(str, native))}]}}"


_OUT = (
    "def out(r: M.Rank) -> U32:\n  match r:\n"
    f"    case M.Runs{{+n}}:\n      n\n    case M.Refused{{}}:\n      {REFUSED}\n"
)


@pytest.fixture(scope="module")
def bend_side(bend_cases) -> list[int]:
    calls = [
        f"out(M.rank({r}, {bend_bool(s != 'default')}, {_native(SHAPES[n][1])}))"
        for r, s, n in CASES
    ]
    return bend_cases("spatial_rank", cases_program(calls, defs=_OUT), model=MODEL)


def test_python_matches_the_proven_model(bend_side, monkeypatch) -> None:
    assert_agrees(CASES, lambda c: _python_side(c, monkeypatch), bend_side)


def test_cases_cover_every_route(bend_side) -> None:
    rows = dict(zip(CASES, bend_side, strict=True))
    one2 = "ranks (2,)"
    assert rows[(3, "explicit", one2)] == REFUSED and rows[(3, "default", one2)] == 2
    assert rows[(3, "probe", one2)] == REFUSED and rows[(1, "explicit", "unregistered")] == 1
    assert rows[(3, "default", "ranks (2, 3)")] == 3
    assert rows[(1, "default", "ranks (2, 3)")] == REFUSED
    assert rows[(3, "explicit", "every field annotated")] == REFUSED
    unannotated = [s for s, (_, n) in SHAPES.items() if n is None]
    assert all(rows[(3, "explicit", s)] == 3 for s in unannotated), "an unannotated model"


def _yaml_wins(block):
    return int(block.spatial_dims)


def _registry_always_wins(block):
    native = registry.get_model_capabilities(block.model_type)
    return (
        block.spatial_dims if native is None or not native.spatial_dims else native.spatial_dims[0]
    )


@pytest.mark.parametrize("mutant", [_yaml_wins, _registry_always_wins])
def test_planted_python_mutation_is_caught(mutant, bend_side, monkeypatch) -> None:
    assert [_python_side(c, monkeypatch, resolve=mutant) for c in CASES] != bend_side
