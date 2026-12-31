"""``docs/solver_seats_table.inc`` is generated, and its loader column is what the audit accepts."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

solvers = pytest.importorskip("spectramr_io.solvers", reason="NOT TESTED: no solvers")

from spectramr.infrastructure.physics.solver_positions import (  # noqa: E402
    positions_of,
    solver_facts,
)
from spectramr.infrastructure.solver_seats.facts import judge_seats  # noqa: E402
from tests.unit.infrastructure.solver_seats import _cases, _plane  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location(
    "generate_solver_seats_table", ROOT / "tools/docs/generate_solver_seats_table.py"
)
assert SPEC is not None and SPEC.loader is not None
table = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(table)

METAS = {n: solvers.solver_meta(n) for n in solvers.list_solvers()}
#: Masks a loader of slices can draw, one of which every solver's sampling accepts.
MASKS = (
    {"pattern": "equispaced", "center_fraction": 0.094},
    {"pattern": "equispaced", "center_fraction": 0.0},
    {"pattern": "cartesian_1d", "center_fraction": 0.094},
    {
        "pattern": {"name": "partial_fourier", "fraction": 0.75, "side": "positive"},
        "center_fraction": 0.094,
        "acceleration": 1.0,
    },
)


def test_the_table_lists_the_installed_rows() -> None:
    lines = table.OUT.read_text().splitlines()
    listed = {line.split("``")[1]: line for line in lines if line.startswith('   "``')}
    if set(METAS) < set(listed):  # an older library, whose rows are still those of the table
        listed = {name: listed[name] for name in METAS}
        rendered = table.render([table.row(METAS[n]) for n in sorted(METAS)]).splitlines()
        assert [x for x in rendered if x.startswith('   "``')] == [listed[n] for n in sorted(METAS)]
        return
    assert table.main(["--check"]) == 0


@pytest.mark.parametrize("name", [n for n in METAS if METAS[n]["input_domain"] == "kspace"])
def test_the_loader_column_is_what_the_audit_accepts_on_slices(tmp_path, name) -> None:
    position = positions_of(solver_facts(METAS[name]))[0]
    accepted, found = False, []
    for mask in MASKS:
        arm = _plane.raw("cg_sense_front", tmp_path)
        arm["workflow"] = None
        arm["data"]["processing"]["transforms"][0]["kwargs"] |= mask
        seed = {"seed": 0} if METAS[name]["draws"] else {}  # stated here, the run's on items
        given = _cases.parameters_of(name) | seed
        seats = {position.value: {"method": name, "params": given}}
        if position.value == "kspace_fill":
            seats["initial_recon"] = {"method": "zero_filled"}
        arm["physics"]["solvers"] = seats
        defects = judge_seats(_plane.settings(arm, tmp_path)).defects()  # ty: ignore[missing-union-attribute]
        accepted |= not defects
        found += defects
    assert accepted == ("slices" in table.loaders(METAS[name])), found
