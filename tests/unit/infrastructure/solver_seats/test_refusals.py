"""Planted violations of ``physics.solvers``: each arm is right but for one thing, and the refusal
names the solver, the position and the condition, in the audit and in the builder alike."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("spectramr_io.solvers", reason="solves NOT TESTED: no solvers")

from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.physics.solver_positions import Position
from spectramr.infrastructure.solver_seats import facts
from spectramr.infrastructure.solver_seats.build import seat_solvers
from spectramr.infrastructure.validation.witness.checks.solver_seat_checks import (
    solver_seats_filled,
)
from spectramr.infrastructure.validation.witness.registry import Severity
from tests.unit.infrastructure.solver_seats import _arms, _plane

CG = {"method": "cg_sense", "params": {"mu": 0.03, "max_iter": 30}}


def _audit(given: Any) -> Any:
    return solver_seats_filled(SimpleNamespace(settings=given))  # ty: ignore[invalid-argument-type]


def _refused(given: Any, *says: str) -> None:
    """The audit is red and the builder raises, both with every one of ``says``."""
    verdict = _audit(given)
    assert not verdict.passed and verdict.severity is Severity.ERROR
    with pytest.raises(ConfigurationError) as raised:
        seat_solvers(SimpleNamespace(), given)  # ty: ignore[invalid-argument-type]
    for text in says:
        assert text in verdict.message and text in str(raised.value)


def _front(tmp_path) -> dict[str, Any]:
    return _plane.raw("cg_sense_front", tmp_path)


def _solvers(**seats: Any):
    def plant(arm: dict[str, Any]) -> None:
        arm["physics"]["solvers"] = seats

    return plant


def _no_maps(arm: dict[str, Any]) -> None:
    for key in ("coil_maps_root", "coil_maps_recipe", "coil_maps_acs_size", "coil_maps_missing"):
        del arm["data"][key]


def _no_slot(arm: dict[str, Any]) -> None:
    arm["model"] = {"model_type": "standard_unet", "in_channels": 2, "out_channels": 2}
    arm["physics"]["solvers"] = {
        "data_consistency": {"method": "cg_sense", "params": {}, "mu": {"init": 0.05}}
    }


PLANTS = {
    "wrong domain": (
        _solvers(initial_recon={"method": "t2_loglin"}),
        ("t2_loglin at initial_recon is refused (wrong_domain)", "input_fit"),
    ),
    "a solver with no reference in the network": (
        _solvers(data_consistency={"method": "grappa"}),
        ("grappa at data_consistency is refused", "kspace_fill"),
    ),
    "a model without the slot": (_no_slot, ("cg_sense at data_consistency", "no_slot")),
    "missing maps": (_no_maps, ("cg_sense at initial_recon", "missing_input", "coil maps")),
    "log-compressed k-space": (
        lambda arm: arm["data"]["processing"].update(enable_log_scaling=True),
        ("cg_sense", "linear k-space"),
    ),
    "a second owner of the model's domain": (
        lambda arm: arm["validation"]["scoring"].update(output_transform="ifft_magnitude"),
        ("the network returns an image",),
    ),
    "a k-space loss on the network's image": (
        lambda arm: arm["losses"].update(kspace_losses=[{"name": "l1", "weight": 1.0}]),
        ("not kspace_losses",),
    ),
    "the wrong width": (
        lambda arm: arm["model"].update(in_channels=8),
        ("the network takes one complex image",),
    ),
    "a strategy that combines the coils itself": (
        lambda arm: arm["training"].update(
            strategy_class="spectramr.infrastructure.training.strategies."
            "physics_driven_strategy.PhysicsDrivenTrainingStrategy"
        ),
        ("PhysicsDrivenTrainingStrategy", "Use ReconstructionTrainingStrategy"),
    ),
    "a parameter out of its range": (
        _solvers(initial_recon={"method": "cg_sense", "params": {"mu": -1.0}}),
        ("cg_sense at initial_recon", "mu"),
    ),
}


def test_the_arm_the_plants_start_from_is_accepted(tmp_path) -> None:
    verdict = _audit(_plane.settings(_front(tmp_path), tmp_path))
    assert verdict.passed and "initial_recon=cg_sense -> unrolled" in verdict.message


@pytest.mark.parametrize("plant", PLANTS)
def test_planted(tmp_path, plant) -> None:
    change, says = PLANTS[plant]
    arm = _front(tmp_path)
    change(arm)
    _refused(_plane.settings(arm, tmp_path), *says)


@pytest.mark.parametrize(
    ("seats", "says"),
    [
        ({"initial_recon": {"method": "cg_sens"}}, "cg_sens"),
        ({"initial_recon": {"method": "cg_sense", "params": {"lamda": 1.0}}}, "lamda"),
        ({"in_front": CG}, "in_front"),
        ({"initial_recon": CG | {"report_only": True}}, "report_only"),
        ({"initial_recon": CG | {"mu": {"init": 0.1}}}, "initial_recon.mu"),
    ],
    ids=["unknown solver", "unknown parameter", "unknown position", "report_only", "mu"],
)
def test_planted_a_block_the_schema_refuses(tmp_path, seats, says) -> None:
    arm = _front(tmp_path)
    arm["physics"]["solvers"] = seats
    with pytest.raises(ValueError, match=says):
        _plane.settings(arm, tmp_path)


def test_planted_two_owners_of_the_data_consistency(tmp_path) -> None:
    arm = _plane.raw("cg_sense_slot", tmp_path)
    arm["physics"]["data_consistency"] = {"enabled": True, "method": "hard"}
    with pytest.raises(ValueError, match="data_consistency"):
        _plane.settings(arm, tmp_path)


@pytest.mark.parametrize(
    ("seats", "says"),
    [
        ({"kspace_fill": {"method": "grappa"}}, "grappa at kspace_fill"),
        ({"initial_recon": {"method": "sense_unfold"}}, "sense_unfold at initial_recon"),
    ],
)
def test_planted_an_irregular_mask_for_a_lattice_solver(tmp_path, seats, says) -> None:
    arm = _front(tmp_path)
    arm["physics"]["solvers"] = seats
    arm["data"]["processing"]["transforms"][0]["kwargs"]["pattern"] = "cartesian_1d"
    _refused(_plane.settings(arm, tmp_path), f"{says} is refused (wrong_sampling)", "irregular")


# --- the slot's gradient -------------------------------------------------------------------


def _slot(tmp_path, max_iter: int, mu: float, **extra: Any) -> Any:
    arm = _plane.raw("cg_sense_slot", tmp_path)
    slot = arm["physics"]["solvers"]["data_consistency"]
    slot["params"]["max_iter"], slot["mu"]["init"] = max_iter, mu
    arm["training"] |= extra
    return _plane.settings(arm, tmp_path)


def test_the_audit_states_the_layers_limits_on_a_short_solve(tmp_path) -> None:
    assert _audit(_slot(tmp_path, 20, 0.05)).passed
    short = _audit(_slot(tmp_path, 5, 0.05))
    assert not short.passed and short.severity is Severity.WARNING
    assert "Raise max_iter or mu" in short.message and "limit is 10%" in short.message
    _refused(_slot(tmp_path, 3, 0.01), "Raise max_iter or mu", "limit is 50%")
    # No gradient passes a network that is only validated.
    assert _audit(_slot(tmp_path, 3, 0.01, validate_only=True)).passed


# --- on solver_items: the network's own item, with one thing taken away --------------------


def _item_arm(tmp_path, name: str, position: Position, change=None, seats=None, **blocks) -> Any:
    item, score, channels = _arms.referenced(name, position)
    if change is not None:
        change(item)
    seats = seats or _arms.seat_of(name, position)
    return _arms.arm(tmp_path, item, score, channels, seats, **blocks)


def test_planted_magnitudes_for_a_solver_that_reads_the_sign(tmp_path) -> None:
    given = _item_arm(
        tmp_path, "t1_ir", Position.INPUT_FIT, lambda item: item.update(holds="magnitude")
    )
    _refused(given, "t1_ir at input_fit is refused (wrong_phase)", "signed")


def test_planted_a_fit_behind_a_trained_network_that_a_loss_may_read(tmp_path) -> None:
    seats = _arms.seat_of("t2_loglin", Position.OUTPUT_FIT)
    assert _audit(_item_arm(tmp_path, "t2_loglin", Position.OUTPUT_FIT, seats=seats)).passed
    seats["output_fit"]["report_only"] = False
    given = _item_arm(tmp_path, "t2_loglin", Position.OUTPUT_FIT, seats=seats)
    _refused(given, "t2_loglin at output_fit is refused (no_gradient)", "report_only: true")


def test_planted_a_learnable_mu_needs_a_gradient_behind_a_frozen_network(tmp_path) -> None:
    """kt_blast has a reference and no exact gradient: a network that is only validated may hold it,
    and a ``mu`` that is trained may not."""
    frozen = {"training": {"validate_only": True}}
    seats = _arms.seat_of("kt_blast", Position.INITIAL_RECON)

    def given(learnable: bool, **blocks: Any) -> Any:
        slot = _arms.slot_of("kt_blast", learnable)
        return _item_arm(tmp_path, "kt_blast", Position.INITIAL_RECON, seats=seats | slot, **blocks)

    judged = facts.judge_seats(given(False, **frozen))
    assert not judged.defects()  # ty: ignore[missing-union-attribute]
    assert not judged.seat(Position.DATA_CONSISTENCY).facts.trainable_upstream  # ty: ignore[missing-union-attribute]
    trained = facts.judge_seats(given(True, **frozen)).seat(Position.DATA_CONSISTENCY)  # ty: ignore[missing-union-attribute]
    assert trained.facts.trainable_upstream  # ty: ignore[missing-union-attribute]
    _refused(given(True, **frozen), "kt_blast at data_consistency is refused (no_gradient)")
    _refused(given(False), "kt_blast at data_consistency is refused (no_gradient)")


# --- who decides ---------------------------------------------------------------------------


def test_the_audit_asks_the_plan_for_every_seat(tmp_path, monkeypatch) -> None:
    asked, plan = [], facts.seat_plan
    monkeypatch.setattr(facts, "seat_plan", lambda *a: asked.append(a) or plan(*a))
    assert _audit(_plane.settings(_plane.raw("cg_sense_slot", tmp_path), tmp_path)).passed
    flags = {position.value: vars(arm) for _, position, arm in asked}
    met = {"has_slot": True, "inputs_delivered": True, "phase_kept": True, "sampling_fits": True}
    assert flags == {
        "initial_recon": met | {"trainable_upstream": False, "report_only": False},
        "data_consistency": met | {"trainable_upstream": True, "report_only": False},
    }


def test_a_refused_plan_is_never_silent(tmp_path) -> None:
    """A flag without the condition that set it still refuses."""
    seat = facts.judge_seats(_plane.settings(_front(tmp_path), tmp_path)).seats[0]  # ty: ignore[missing-union-attribute]
    broken = facts.ArmFacts(**{**vars(seat.facts), "sampling_fits": False})
    plan = facts.seat_plan(facts.solver_facts(seat.meta), seat.position, broken)
    from dataclasses import replace

    refused = replace(seat, facts=broken, plan=plan)
    [(key, text)] = refused.defects()
    assert key == "physics.solvers.initial_recon" and "wrong_sampling" in text
    judged = facts.judge_seats(_plane.settings(_front(tmp_path), tmp_path))
    assert set(judged.record({})["plans"]) == {"initial_recon"}  # ty: ignore[missing-union-attribute]
    assert replace(judged, seats=(refused,)).record({})["plans"] == {}  # ty: ignore[invalid-argument-type]
