"""``line_axis_for`` matches the proven model on every classified input.

Every ``mask_direction`` x ``phase_encode_axis`` combination is enumerated, including
misspellings, a bool posing as an axis, and an integer that is not a plane dimension.
Each raw value is classified here from the documented contract.
"""

from __future__ import annotations

import inspect
import itertools
import logging

import pytest
from bend_toolchain import BEND_ROOT, assert_agrees, cases_program

from spectramr.infrastructure.physics import sampling
from spectramr.infrastructure.physics.line_axis import line_axis_for

pytestmark = pytest.mark.formal

MODEL = BEND_ROOT / "physics" / "line_axis" / "model.bend"

DIRECTIONS = [None, "phase", "readout", "y", "x", "Phase", "z", ""]
AXES = [None, -1, -2, 0, 1, True, -3]
CASES = list(itertools.product(DIRECTIONS, AXES))
NAMES = {"y": 0, "x": 1, "refused": 2}


def _dir_class(d: str | None) -> str:
    if d is None:
        return "M.Absent{}"
    return {"phase": "M.Phase{}", "readout": "M.Readout{}", "y": "M.RawY{}", "x": "M.RawX{}"}.get(
        d, "M.BadDir{}"
    )


def _pe_class(p: object) -> str:
    if p is None:
        return "M.Undeclared{}"
    if isinstance(p, bool) or p not in (-1, -2):
        return "M.BadPe{}"
    return "M.PeY{}" if p == -2 else "M.PeX{}"


def _python_side(case, resolve=line_axis_for) -> int:
    try:
        return NAMES[resolve(*case)]
    except ValueError:
        return NAMES["refused"]


_OUT = (
    "def out(a: M.Axis) -> U32:\n  match a:\n"
    "    case M.Y{}:\n      0\n    case M.X{}:\n      1\n    case M.Refused{}:\n      2\n"
)


@pytest.fixture(scope="module")
def bend_side(bend_cases) -> list[int]:
    calls = [f"out(M.line_axis({_dir_class(d)}, {_pe_class(p)}))" for d, p in CASES]
    return bend_cases("line_axis", cases_program(calls, defs=_OUT), model=MODEL)


def test_python_matches_the_proven_model(bend_side) -> None:
    assert_agrees(CASES, _python_side, bend_side)


def test_cases_cover_every_route(bend_side) -> None:
    rows = dict(zip(CASES, bend_side, strict=True))
    assert rows[("phase", -1)] == NAMES["x"] and rows[("phase", -2)] == NAMES["y"]
    assert rows[("readout", -1)] == NAMES["y"] and rows[("phase", None)] == NAMES["refused"]
    assert rows[("y", None)] == NAMES["y"] and rows[("z", -1)] == NAMES["refused"]
    assert rows[(None, -2)] == NAMES["refused"] and rows[(None, None)] == NAMES["refused"]


def _phase_defaults_to_y(direction, axis):
    """The pre-#2160 default: phase meant rows whatever the dataset declared."""
    return line_axis_for(direction, -2 if axis is None else axis)


def _readout_equals_phase(direction, axis):
    return line_axis_for("phase" if direction == "readout" else direction, axis)


def _absent_direction_is_y(direction, axis):
    """Counterexample (b) as a resolver: an unset direction means rows."""
    return line_axis_for("y" if direction is None else direction, axis)


@pytest.mark.parametrize(
    "mutant", [_phase_defaults_to_y, _readout_equals_phase, _absent_direction_is_y]
)
def test_planted_python_mutation_is_caught(mutant, bend_side) -> None:
    assert [_python_side(c, resolve=mutant) for c in CASES] != bend_side


def _fixed_line_families() -> list[str]:
    """Line families whose accelerator defaults ``line_axis`` to an axis (not None)."""
    out = []
    for name in sorted(sampling.registry._ACCELERATOR_REGISTRY):
        if not sampling.family_reads_line_axis(name):
            continue
        cls = sampling.registry._resolve_accelerator_cls(sampling.registry._ACCELERATOR_REGISTRY[name], name)
        if inspect.signature(cls).parameters["line_axis"].default is not None:
            out.append(name)
    return out


FAMILIES = _fixed_line_families()


def _factory_side(family: str, direction: str | None, axis: object) -> int:
    """The axis the cold-diffusion accelerator factory builds the family on."""
    kwargs: dict[str, object] = {}
    if direction is not None:
        kwargs["mask_direction"] = direction
    if axis is not None:
        kwargs["phase_encode_axis"] = axis
    logging.disable(logging.INFO)
    try:
        built = sampling.ColdDiffusionAccelerator(
            num_timesteps=4, acceleration_type=family, **kwargs
        )
    except ValueError:
        return NAMES["refused"]
    finally:
        logging.disable(logging.NOTSET)
    return NAMES[built.accelerator.line_axis]


def test_the_factory_covers_line_families() -> None:
    assert len(FAMILIES) >= 3 and "equispaced" in FAMILIES


def test_factory_matches_the_model_for_a_declared_direction(bend_side) -> None:
    rows = dict(zip(CASES, bend_side, strict=True))
    bad = [
        (f, d, p, _factory_side(f, d, p), rows[(d, p)])
        for f in FAMILIES
        for d, p in CASES
        if d is not None and _factory_side(f, d, p) != rows[(d, p)]
    ]
    assert not bad, bad[:5]


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Counterexample (b): kspace_process.py forwards no mask_direction when an arm "
        "declares none, and the family's line_axis='y' default applies. Refusing it "
        "breaks experiments/active/experiment_40_zero_shot_cold_diffusion.yaml "
        "(cartesian_vd, no mask_direction), whose direction the owner must declare."
    ),
)
def test_factory_refuses_an_absent_direction(bend_side) -> None:
    rows = dict(zip(CASES, bend_side, strict=True))
    got = {(f, p): _factory_side(f, None, p) for f in FAMILIES for d, p in CASES if d is None}
    assert all(v == rows[(None, p)] for (_, p), v in got.items()), got
