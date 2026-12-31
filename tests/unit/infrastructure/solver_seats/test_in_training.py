"""The seats fire in the step and the validation that ``spectramr train`` runs, on slices."""

from __future__ import annotations

import logging

import pytest
import torch

pytest.importorskip("spectramr_io.solvers", reason="solves NOT TESTED: no solvers")

from spectramr.core.module_utils import unwrap_model
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.physics.solver_layer import SolverLayer
from spectramr.infrastructure.physics.solver_positions import Position
from spectramr.infrastructure.solver_seats import facts
from spectramr.infrastructure.training.builders.model_builder import ModelBuilder
from tests.unit.infrastructure.solver_seats import _plane

ARMS = (
    "network",
    "cg_sense_front",
    "cg_sense_slot",
    "cg_sense_slot_learned",
    "grappa_fill",
    "nlinv_maps",
)


@pytest.mark.parametrize("name", ARMS)
def test_an_arm_trains_and_validates(tmp_path, monkeypatch, caplog, name) -> None:
    given = _plane.settings(_plane.raw(name, tmp_path), tmp_path)
    with caplog.at_level(logging.INFO):
        env, strategy = _plane.environment(given, monkeypatch)
    order = facts.judge_seats(given).order("UnrolledReconstructionGenerator")  # ty: ignore[missing-union-attribute]
    assert " -> ".join(order) in caplog.text
    loss = _plane.train(env, strategy, given)
    assert torch.isfinite(loss) and loss > 0
    assert strategy.get_last_metrics()["train_psnr"] > 10
    network = unwrap_model(env.generator).network
    grads = {n: p.grad for n, p in network.named_parameters() if p.requires_grad}
    assert all(g is None or torch.isfinite(g).all() for g in grads.values())
    assert any(g is not None and g.abs().max() > 0 for g in grads.values())
    metrics = _plane.validate(given, env, strategy)
    assert metrics["val_batches_failed"] == 0 < metrics["val_batches_attempted"]
    assert "Raise max_iter or mu" not in caplog.text


@pytest.mark.parametrize("name", ["cg_sense_slot", "cg_sense_slot_learned"])
def test_the_slot_gets_the_measurement_in_training_and_in_validation(
    tmp_path, monkeypatch, name
) -> None:
    given = _plane.settings(_plane.raw(name, tmp_path), tmp_path)
    env, strategy = _plane.environment(given, monkeypatch)
    calls, solve = [], SolverLayer.forward

    def spy(self, kspace, image=None, *, mask=None, maps=None, arrays=None):
        calls.append((torch.is_grad_enabled(), kspace, image, mask, maps))
        return solve(self, kspace, image, mask=mask, maps=maps, arrays=arrays)

    monkeypatch.setattr(SolverLayer, "forward", spy)
    _plane.train(env, strategy, given)
    _plane.validate(given, env, strategy)
    served = _plane.batch()
    trained = [c for c in calls if c[0]]
    assert len(trained) == 2 and len(calls) > len(trained)  # one per cascade, and validation's
    for _, kspace, image, mask, maps in calls:
        n = len(kspace)
        assert torch.equal(
            torch.view_as_real(kspace).flatten(),
            torch.view_as_real(
                served["input"][:n, 0::2] + 1j * served["input"][:n, 1::2]
            ).flatten(),
        )
        assert torch.equal(mask.expand_as(served["mask"][:n]), served["mask"][:n])
        assert torch.equal(maps, served["coil_sensitivities"][:n])
        assert image.shape == (n, *mask.shape[-2:])


def test_a_learned_mu_moves_and_no_decay_pulls_it(tmp_path, monkeypatch) -> None:
    arm = _plane.raw("cg_sense_slot_learned", tmp_path)
    arm["optimization"]["optimizer"]["weight_decay"] = 0.5
    given = _plane.settings(arm, tmp_path)
    env, strategy = _plane.environment(given, monkeypatch)
    (log_mu,) = [p for n, p in env.generator.named_parameters() if n.endswith("log_mu")]
    groups = {
        id(p): g["weight_decay"] for g in env.optimizers["opt_g"].param_groups for p in g["params"]
    }
    assert groups[id(log_mu)] == 0 and set(groups.values()) == {0, 0.5}
    assert sum(decay == 0 for decay in groups.values()) == 1
    _plane.train(env, strategy, given)
    assert log_mu.grad.abs() > 0


def test_the_builder_judges_every_seat_by_the_plan(tmp_path, monkeypatch) -> None:
    asked, plan = [], facts.seat_plan
    monkeypatch.setattr(facts, "seat_plan", lambda *a: asked.append(a) or plan(*a))
    given = _plane.settings(_plane.raw("cg_sense_slot", tmp_path), tmp_path)
    _plane.environment(given, monkeypatch)
    assert {position for _, position, _ in asked} == {
        Position.INITIAL_RECON,
        Position.DATA_CONSISTENCY,
    }


def test_planted_a_refusal_of_the_plan_stops_the_build(tmp_path, monkeypatch) -> None:
    given = _plane.settings(_plane.raw("cg_sense_front", tmp_path), tmp_path)
    plan = facts.seat_plan

    def refuse(solver, position, arm):
        return plan(solver, position, type(arm)(**{**vars(arm), "inputs_delivered": False}))

    monkeypatch.setattr(facts, "seat_plan", refuse)
    with pytest.raises(Exception, match="cg_sense at initial_recon is refused"):
        _plane.environment(given, monkeypatch)


def test_infer_refuses_the_arm_by_name(tmp_path) -> None:
    """``infer`` reads no mask and no maps, so a seated network would run without its solvers."""
    from spectramr.pipelines.infer import _refuse_unservable_strategy

    given = _plane.settings(_plane.raw("cg_sense_front", tmp_path), tmp_path)
    with pytest.raises(ConfigurationError, match=r"physics\.solvers"):
        _refuse_unservable_strategy(given)


def test_every_owner_of_a_generator_builds_the_seats(tmp_path) -> None:
    """``infer``, ``export``, ``make`` and the campaign evaluator call this chain."""
    given = _plane.settings(_plane.raw("grappa_fill", tmp_path), tmp_path)
    builder = ModelBuilder(given, torch.device("cpu"))
    model = unwrap_model(builder.build_generator().validate().build()["generator"])
    assert [*model.seats] == ["kspace_fill", "initial_recon"]  # ty: ignore[not-iterable]
