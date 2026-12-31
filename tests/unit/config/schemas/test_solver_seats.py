"""``physics.solvers``: what the block accepts, and planted blocks it refuses by itself."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.physics import PhysicsConfigSchema
from spectramr.config.schemas.solver_seats import SolverSeatsConfig
from spectramr.infrastructure.physics.solver_positions import Position

pytest.importorskip("spectramr_io.solvers", reason="names NOT TESTED: no solvers")
CG = {"method": "cg_sense"}


def test_the_keys_are_the_positions_in_their_order() -> None:
    assert list(SolverSeatsConfig.model_fields) == [p.value for p in Position]


def test_declared_seats_come_in_the_order_they_run_and_are_frozen() -> None:
    block = SolverSeatsConfig(
        data_consistency={**CG, "mu": {"init": 0.05, "learnable": True}},
        kspace_fill={"method": "grappa"},
    )
    assert list(block.declared()) == ["kspace_fill", "data_consistency"]
    with pytest.raises(ValidationError):
        block.kspace_fill = None


@pytest.mark.parametrize(
    ("block", "said"),
    [
        ({}, "names no position"),
        ({"before_network": CG}, "unknown position"),
        ({"initial_recon": {"method": "cg_sens"}}, "unknown method 'cg_sens'"),
        ({"initial_recon": {**CG, "params": {"iterations": 3}}}, "no parameter"),
        ({"initial_recon": {**CG, "report_only": True}}, "Extra inputs"),
        ({"initial_recon": {**CG, "mu": {"init": 1.0}}}, "Extra inputs"),
        ({"data_consistency": {**CG, "params": {"mu": 1.0}, "mu": {"init": 1.0}}}, "stated twice"),
        ({"data_consistency": {**CG, "mu": {"init": 0.0}}}, "greater than 0"),
        ({"initial_recon": CG, "input_fit": {"method": "t2_loglin"}}, "both make the network"),
    ],
)
def test_planted_blocks_are_refused(block: dict, said: str) -> None:
    with pytest.raises(ValidationError, match=said):
        SolverSeatsConfig(**block)


def test_a_pinning_layer_and_a_solver_step_are_refused_together() -> None:
    seats = {"data_consistency": CG}
    with pytest.raises(ValidationError, match="declare one"):
        PhysicsConfigSchema(solvers=seats, data_consistency={"enabled": True, "method": "hard"})
    assert PhysicsConfigSchema(solvers=seats, data_consistency={"enabled": False}).solvers
    before = {"initial_recon": CG}
    assert PhysicsConfigSchema(solvers=before, data_consistency={"enabled": True, "method": "hard"})


def test_a_method_the_library_lacks_is_refused_at_load_with_the_installed_build(
    monkeypatch,
) -> None:
    from spectramr_io import solvers

    from spectramr.core.native_extension import installed_solvers

    fewer = [name for name in solvers.list_solvers() if name != "cg_sense"]
    monkeypatch.setattr(solvers, "list_solvers", lambda: fewer)
    with pytest.raises(ValidationError) as refused:
        SolverSeatsConfig(initial_recon=CG)
    assert "'cg_sense'" in str(refused.value) and installed_solvers() in str(refused.value)
