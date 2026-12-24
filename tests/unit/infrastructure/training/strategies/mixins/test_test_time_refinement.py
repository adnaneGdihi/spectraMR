"""TestTimeRefinement through the validation estimator seam, on a synthetic 4-coil scene."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from spectramr.config.schemas.validation import ValidationConfigSchema
from spectramr.infrastructure.optimization.tto.objectives import BlochSignalObjective
from spectramr.infrastructure.training.strategies.mixins import test_time_refinement as ttr
from tests.unit.infrastructure.optimization.tto._tto_synthetic import H, W, scene

KNOB = {"objective": "bloch_signal", "weight": 1.0, "steps": 5, "learning_rate": 1e-2}


def _config(**knob):
    block = {**KNOB, **knob}
    return SimpleNamespace(
        validation=ValidationConfigSchema(scoring={"test_time_optimization": block}),
        data=SimpleNamespace(multi_contrast=SimpleNamespace(contrast_map={"T1": 0, "T2": 1})),
    )


def _refinement(generator, **knob) -> ttr.TestTimeRefinement:
    spec = ttr.resolve_test_time_optimization(_config(**knob))
    return ttr.TestTimeRefinement(spec, BlochSignalObjective(generator.bloch), generator)


def _x(rows: int = 2) -> torch.Tensor:
    return torch.zeros(rows, 1, H, W)


def test_off_resolves_to_none_and_on_carries_every_field() -> None:
    off = SimpleNamespace(validation=ValidationConfigSchema(), data=_config().data)
    assert ttr.resolve_test_time_optimization(off) is None
    spec = ttr.resolve_test_time_optimization(_config(steps=7, learning_rate=0.02))
    assert (spec.objective, spec.weight, spec.steps, spec.learning_rate) == (
        "bloch_signal",
        1.0,
        7,
        0.02,
    )
    assert spec.excluded_ids == (0,)  # T1


def test_the_refinement_fires_and_lowers_the_data_term() -> None:
    generator, batch, _, _ = scene()
    refinement = _refinement(generator, steps=10)
    out = refinement.predict(generator, _x(), batch)
    baseline = generator(_x())
    assert out.shape == baseline.shape and not torch.allclose(out, baseline)
    assert refinement.metrics()["val_tto_objective_ratio"] < 1.0
    assert refinement.metrics()["val_tto_nonfinite_steps"] == 0


def test_the_refined_image_is_closer_to_the_truth_than_the_network_output() -> None:
    generator, batch, truth, _ = scene(perturb=0.15)
    refinement = _refinement(generator, steps=20, learning_rate=0.05)
    out = refinement.predict(generator, _x(), batch)
    reference = generator.bloch(tissue_params=truth, metadata=generator.last_acquisition_params)
    assert (out - reference).norm() < (generator(_x()) - reference).norm()


def test_t1_slices_are_skipped_untouched_and_counted() -> None:
    generator, batch, _, _ = scene()
    batch["contrast_id"] = torch.tensor([0, 1])  # row 0 is T1
    refinement = _refinement(generator)
    out = refinement.predict(generator, _x(), batch)
    baseline = generator(_x())
    assert torch.equal(out[0], baseline[0])
    assert not torch.allclose(out[1], baseline[1])
    assert refinement.metrics()["val_tto_excluded_t1_map_hole"] == 1


def test_the_optimiser_is_plain_sgd_never_adam(monkeypatch) -> None:
    seen = {}

    class _Spy(torch.optim.SGD):
        def __init__(self, params, **kwargs):
            seen["kwargs"] = kwargs
            super().__init__(params, **kwargs)

    def _forbidden(*_a, **_k):
        raise AssertionError("an adaptive optimiser was constructed")

    monkeypatch.setattr(torch.optim, "SGD", _Spy)
    for name in ("Adam", "AdamW", "RMSprop", "Adagrad"):
        monkeypatch.setattr(torch.optim, name, _forbidden)
    generator, batch, _, _ = scene()
    _refinement(generator).predict(generator, _x(), batch)
    assert set(seen["kwargs"]) == {"lr"}  # no momentum, no nesterov


def test_the_descent_reads_no_value_to_the_host(monkeypatch) -> None:
    """The per-batch operand read is the loader seam's; the SGD loop itself must not sync."""
    generator, batch, _, _ = scene()
    refinement = _refinement(generator)
    descend = refinement._descend

    def _boom(*_a, **_k):
        raise AssertionError("host sync")

    def _guarded(*args, **kwargs):
        with monkeypatch.context() as m:
            for name in ("item", "__float__", "tolist", "__bool__"):
                m.setattr(torch.Tensor, name, _boom)
            return descend(*args, **kwargs)

    monkeypatch.setattr(refinement, "_descend", _guarded)
    refinement.predict(generator, _x(), batch)


def test_a_batch_without_its_measurement_raises_naming_the_knob() -> None:
    generator, batch, _, _ = scene()
    del batch["measurement_grid"]
    with pytest.raises(ValueError, match=r"data\.coils\.keep_measurement"):
        _refinement(generator).predict(generator, _x(), batch)


def test_a_batch_without_a_contrast_id_raises() -> None:
    generator, batch, _, _ = scene()
    del batch["contrast_id"]
    with pytest.raises(ValueError, match="contrast id"):
        _refinement(generator).predict(generator, _x(), batch)


def test_maps_for_fewer_rows_than_the_batch_raise() -> None:
    generator, batch, _, _ = scene()
    forward = generator.forward

    def _first_row_only(x):
        out = forward(x)
        generator.last_tissue_params = {k: v[:1] for k, v in generator.last_tissue_params.items()}
        return out

    refinement = _refinement(generator)
    with pytest.raises(ValueError, match="chunk_size"):
        refinement.predict(_first_row_only, _x(), batch)


def test_a_nonfinite_gradient_is_counted_and_does_not_poison_the_maps(monkeypatch) -> None:
    generator, batch, _, _ = scene()
    refinement = _refinement(generator)
    real = refinement._objective.data_term
    calls = {"n": 0}

    def _poisoned(fields):
        calls["n"] += 1
        data = real(fields)
        return data * torch.tensor(float("nan")) if calls["n"] == 2 else data

    monkeypatch.setattr(refinement._objective, "data_term", _poisoned)
    out = refinement.predict(generator, _x(), batch)
    assert torch.isfinite(out).all()
    assert refinement.metrics()["val_tto_nonfinite_steps"] >= 1


def test_planted_a_batch_with_no_active_slice_reports_nan_not_a_zero_ratio() -> None:
    generator, batch, _, _ = scene()
    batch["contrast_id"] = torch.tensor([0, 0])  # every slice is T1
    refinement = _refinement(generator)
    out = refinement.predict(generator, _x(), batch)
    assert torch.isnan(refinement.metrics()["val_tto_objective_ratio"])
    assert refinement.metrics()["val_tto_excluded_t1_map_hole"] == 2
    assert torch.equal(out, generator(_x()))


def test_planted_the_truth_barely_moves_at_4x_with_the_phase_from_the_acs_band() -> None:
    """4x, ACS 5 of 64 lines (the arm's 20 of 256), a 1.5 rad phase ramp, noise-free, truth start.

    The aliased zero-filled phase moved the truth by 3.0% in 20 steps; the fully acquired
    centre lines give 1.8%. The remainder is the ACS resolution, not a bias of the estimator.
    """
    generator, batch, truth, _ = scene(perturb=0.0, undersample=4, acs=5, phase_rate=1.5)
    generator._maps = {k: v.clone() for k, v in truth.items()}
    refinement = _refinement(generator, steps=20, learning_rate=0.05)
    out = refinement.predict(generator, _x(), batch)
    baseline = generator(_x())
    assert (out - baseline).norm() / baseline.norm() < 0.024
    assert refinement.metrics()["val_tto_objective_ratio"] <= 1.0


def test_a_slice_with_no_acquired_centre_line_raises() -> None:
    generator, batch, _, _ = scene(undersample=4, acs=2)
    batch["mask"] = batch["mask"].clone()
    batch["mask"][..., 31:33] = 0.0  # the centre lines
    with pytest.raises(ValueError, match="centre"):
        _refinement(generator).predict(generator, _x(), batch)
