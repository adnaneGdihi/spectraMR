"""An item reaches its solver and its score, from config to metric, whatever its axes are."""

from __future__ import annotations

import pytest
import torch
from spectramr_io import solvers

from spectramr.domain.exceptions import ConfigurationError
from tests.unit.data import _solver_items as items
from tests.unit.infrastructure.training.strategies._inline_step import inline_strategy
from tests.unit.infrastructure.training.strategies.test_phase_contrast_recon_strategy import (
    _environment,
)


@pytest.mark.parametrize("method", items.CASES)
def test_a_method_scores_every_item_from_config_to_metric(tmp_path, method) -> None:
    params, make, bound = items.CASES[method]
    item = make()
    metrics, generator = items.validation_pass(items.settings(tmp_path, method, item, params))
    primary = next(iter(item["references"]))
    assert metrics["val_batches_attempted"] == 2 and metrics["val_batches_failed"] == 0
    assert metrics["val_nmse"] < bound
    assert metrics["val_nmse"] == metrics[f"val_{primary}_nmse"]
    assert metrics["val_nmse"] == pytest.approx(metrics["val_loss"], rel=1e-3)
    record = generator.solver_record["solver_items"]
    assert (record["items"], record["simulated_items"]) == (2, 2)
    assert record["arrays_not_read"] == []


def test_the_score_is_that_of_the_library_called_directly(tmp_path) -> None:
    item = items.dti()
    metrics, _ = items.validation_pass(items.settings(tmp_path, "dti_wls", item))
    arrays = {k: torch.from_numpy(v[0]).float() for k, v in item["arrays"].items()}
    data = torch.from_numpy(item["data"]).to(torch.complex64)
    md = solvers.solve("dti_wls", data, arrays=arrays).outputs["md"].double().numpy()
    truth = item["references"]["md"][0]
    direct = ((md - truth) ** 2).sum() / (truth**2).sum()
    assert metrics["val_md_nmse"] == pytest.approx(direct, rel=1e-3, abs=1e-12)


def test_planted_gradients_in_another_order_show_in_the_score(tmp_path) -> None:
    item = items.dti()
    g, unit = item["arrays"]["directions"]
    item["arrays"]["directions"] = (g[[0, 4, 2, 3, 1, 5, 6]], unit)
    metrics, _ = items.validation_pass(items.settings(tmp_path, "dti_wls", item))
    assert metrics["val_batches_failed"] == 0 and metrics["val_failed_voxel_share"] == 1


def test_a_fitted_background_is_scored_outside_the_tissue_it_was_fitted_on(tmp_path) -> None:
    params, make, _ = items.CASES["pc_background"]
    item = make()
    background, unit = item["references"]["background"]
    vessel = item["arrays"]["mask"][0] == 0
    item["references"] = {"background": (background + 100 * vessel, unit)}
    metrics, _ = items.validation_pass(items.settings(tmp_path, "pc_background", item, params))
    assert metrics["val_nmse"] > 0.5


def test_a_slope_of_the_other_sign_shows_in_the_score(tmp_path) -> None:
    params, make, _ = items.CASES["linfit"]
    item = make()
    slope, *rest = item["references"]["b0"]
    item["references"] = {"b0": (-slope, *rest)}
    metrics, _ = items.validation_pass(items.settings(tmp_path, "linfit", item, params))
    assert metrics["val_nmse"] == pytest.approx(4, rel=1e-3)
    assert metrics["val_mae"] == pytest.approx(2 * abs(slope).mean(), rel=1e-3)


@pytest.mark.parametrize(
    ("method", "params"),
    [("l1_wavelet", {"shift": "random"}), ("os_l1_wavelet", {})],  # an optional and a required seed
)
def test_a_drawing_method_takes_the_seed_of_the_run(tmp_path, method, params) -> None:
    if method not in solvers.list_solvers():
        pytest.skip(f"the installed spectramr_io has no {method}")
    item = items.sense()
    item["arrays"]["mask"] = (torch.rand(item["arrays"]["mask"][0].shape).lt(0.5).numpy(), "")
    given = items.settings(tmp_path, method, item, {"lam": 1e-3, "max_iter": 20, **params})
    _, generator = items.validation_pass(given)
    assert generator.solver_record["parameters"]["seed"] == generator.params["seed"] is not None


def test_planted_a_record_that_does_not_fit_stops_the_run_before_a_solve(tmp_path) -> None:
    item = items.dti()
    item["arrays"]["b_values"] = (item["arrays"]["b_values"][0], "ms/um^2")
    with pytest.raises(Exception, match="reads 'b_values' in 's/mm\\^2'"):
        items.validation_pass(items.settings(tmp_path, "dti_wls", item))


def test_planted_two_items_in_a_batch_raise(tmp_path) -> None:
    given = items.settings(
        tmp_path, "dti_wls", items.dti(), validation={"loader": {"batch_size": 2}}
    )
    with pytest.raises(Exception, match="one by one"):
        items.validation_pass(given)


def test_the_strategy_trains_nothing() -> None:
    from spectramr.infrastructure.training.strategies.solver_items_strategy import (
        SolverItemsStrategy,
    )

    with pytest.raises(ConfigurationError, match="validate-only"):
        inline_strategy(SolverItemsStrategy, None)._compute_losses_impl()


def test_only_a_seated_network_has_its_input_built() -> None:
    from types import SimpleNamespace

    from spectramr.infrastructure.training.strategies.solver_items_strategy import (
        SolverItemsStrategy,
    )

    def of(solvers):
        return SimpleNamespace(physics=SimpleNamespace(solvers=solvers))

    assert SolverItemsStrategy.folds_image_losses is True
    assert SolverItemsStrategy.builds_own_model_input_for(of(object()))
    assert not SolverItemsStrategy.builds_own_model_input_for(of(None))


def test_planted_a_lattice_stops_an_incoherent_method_without_a_network(tmp_path) -> None:
    given = items.settings(
        tmp_path, "l1_wavelet", items.sense() | {"arrays": _on_a_lattice()}, {"lam": 1e-3}
    )
    with pytest.raises(RuntimeError, match="l1_wavelet needs incoherent sampling"):
        items.validation_pass(given)


def _on_a_lattice() -> dict:
    arrays = items.sense()["arrays"]
    mask = arrays["mask"][0] * 0
    mask[::4] = 1
    return arrays | {"mask": (mask, "")}


def test_the_sampling_is_read_once_per_item(tmp_path, monkeypatch) -> None:
    from spectramr.infrastructure.training.strategies import solver_items_strategy as module

    seen = []
    monkeypatch.setattr(module, "refuse_lattice", lambda metas, mask: seen.append(mask.shape))
    env, strategy = _environment(items.settings(tmp_path, "cg_sense", items.sense()))
    batch = next(iter(env.data_loaders["val"]))
    for _ in range(3):
        strategy.validation_step(batch["input"], batch["target"], batch_data=batch)
    assert len(seen) == 1


def test_planted_a_missing_array_is_named(tmp_path) -> None:
    env, strategy = _environment(items.settings(tmp_path, "cg_sense", items.sense()))
    batch = dict(next(iter(env.data_loaders["val"])))
    del batch["solver_array_mask"]
    with pytest.raises(KeyError, match="solver_array_mask"):
        strategy.validation_step(batch["input"], batch["target"], batch_data=batch)


def test_a_network_with_no_image_loss_is_refused() -> None:
    from types import SimpleNamespace

    from spectramr.infrastructure.training.strategies.engine import Prediction
    from spectramr.infrastructure.training.strategies.solver_items_strategy import (
        SolverItemsStrategy,
    )

    strategy = inline_strategy(SolverItemsStrategy, None)
    pair = Prediction(torch.zeros(1), intermediates=[torch.zeros(1)])
    with pytest.raises(ConfigurationError, match="none is set"):
        strategy._step_pair(SimpleNamespace(iteration=0), None, pair)
