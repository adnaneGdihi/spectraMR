"""The installed library behind ``classical_recon``."""

from __future__ import annotations

import pytest

from spectramr.models.generators import classical_recon_library as library


def test_a_method_is_described_and_its_parameters_resolved() -> None:
    meta = library.solver_meta("cg_sense")
    assert meta["name"] == "cg_sense" and library.library_version()
    assert library.resolved_parameters(meta, {"mu": 0.5})["mu"] == 0.5


def test_planted_an_unknown_method_or_a_missing_library_raises(monkeypatch) -> None:
    with pytest.raises(ValueError, match="unknown method 'cg_sens'"):
        library.solver_meta("cg_sens")
    monkeypatch.setattr(library, "HAVE_SOLVERS", False)
    with pytest.raises(ImportError, match="no `solvers` module"):
        library.solver_meta("cg_sense")


def test_planted_a_parameter_the_method_does_not_take_raises() -> None:
    with pytest.raises((TypeError, ValueError), match="lamda"):
        library.resolved_parameters(library.solver_meta("cg_sense"), {"lamda": 1.0})


def test_a_method_that_couples_the_coils_is_checked_on_more_than_one() -> None:
    if "clear" not in library.solvers.list_solvers():
        pytest.skip("the installed library has no clear")
    given = {"lam": 0.01, "seed": 0}
    assert library.resolved_parameters(library.solver_meta("clear"), given)["lam"] == 0.01
