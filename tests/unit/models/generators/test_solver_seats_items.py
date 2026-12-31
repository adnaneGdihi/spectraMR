"""A training step and a refusal of the seats on one item of ``solver_items``."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("spectramr_io.solvers", reason="solves NOT TESTED: no solvers")

from spectramr.core.module_utils import unwrap_model
from spectramr.infrastructure.physics.solver_positions import Position
from tests.unit.data._solver_items import validation_pass
from tests.unit.infrastructure.solver_seats import _arms, _plane


@pytest.mark.parametrize(
    ("name", "position"),
    [
        ("cg_sense", Position.INITIAL_RECON),
        ("t2_loglin", Position.INPUT_FIT),
        ("t2_loglin", Position.OUTPUT_FIT),
        ("nlinv", Position.COIL_MAPS),
    ],
)
def test_a_step_on_an_item_reaches_the_network(tmp_path, name, position) -> None:
    item, score, channels = _arms.referenced(name, position)
    _step_reaches_the_network(tmp_path, item, score, channels, _arms.seat_of(name, position))


@pytest.mark.parametrize(
    ("name", "position"),
    [("linfit", Position.INPUT_FIT), ("t2_loglin", Position.OUTPUT_FIT)],
    ids=["one map of a fit", "one image of the series"],
)
def test_a_step_on_a_selected_component_reaches_the_network(tmp_path, name, position) -> None:
    item, score, channels = _arms.referenced(name, position)
    value, unit, output = item["references"][score[0]]
    item["references"] = {score[0]: (value[1], unit, output, [-3, 1])}
    seats = _arms.seat_of(name, position)
    _step_reaches_the_network(tmp_path, item, score[:1], channels, seats)


def _step_reaches_the_network(tmp_path, item, score, channels, seats) -> None:
    given = _arms.arm(tmp_path, item, score, channels, seats)
    from tests.unit.infrastructure.training.strategies import (
        test_phase_contrast_recon_strategy as pc,
    )

    env, strategy = pc._environment(given)
    env.data_loaders["train"] = [next(iter(env.data_loaders["train"]))]
    network = unwrap_model(env.generator).network
    with torch.no_grad():
        network.mix.weight.mul_(1.1)  # off the reference, where an l1 loss has a gradient
    assert _plane.train(env, strategy, given) > 0
    grad = network.mix.weight.grad
    assert torch.isfinite(grad).all() and grad.abs().max() > 0
    assert torch.isfinite(torch.as_tensor(_plane.validate(given, env, strategy)["val_loss"]))


def test_a_slot_solver_passes_the_gradient_of_a_coupled_solve(tmp_path) -> None:
    """Two slices excited together: one image pair, one solve, both planes of the network."""
    item, score, channels = _arms.referenced("sms_sense", Position.INITIAL_RECON)
    seats = _arms.seat_of("sms_sense", Position.INITIAL_RECON) | _arms.slot_of("sms_sense", True)
    given = _arms.arm(tmp_path, item, score, channels, seats)
    from tests.unit.infrastructure.training.strategies import (
        test_phase_contrast_recon_strategy as pc,
    )

    env, strategy = pc._environment(given)
    env.data_loaders["train"] = [next(iter(env.data_loaders["train"]))]
    network = unwrap_model(env.generator).network
    with torch.no_grad():
        network.mix.weight.mul_(1.1)
    _plane.train(env, strategy, given)
    grads = {n: p.grad for n, p in network.named_parameters()}
    assert all(
        torch.isfinite(g).all() and g.abs().max() > 0 for g in grads.values() if g is not None
    )
    assert any(n.endswith("log_mu") and g is not None for n, g in grads.items())


def test_planted_an_item_on_a_lattice_for_an_incoherent_solver(tmp_path) -> None:
    item, score, channels = _arms.referenced("l1_wavelet", Position.INITIAL_RECON)
    lattice = torch.zeros(item["arrays"]["mask"][0].shape[-1])
    lattice[::4] = 1
    mask = lattice.expand(item["arrays"]["mask"][0].shape).numpy().copy()
    item["arrays"]["mask"] = (mask, item["arrays"]["mask"][1])
    given = _arms.arm(
        tmp_path, item, score, channels, _arms.seat_of("l1_wavelet", Position.INITIAL_RECON)
    )
    with pytest.raises(RuntimeError, match="incoherent sampling"):
        validation_pass(given)
