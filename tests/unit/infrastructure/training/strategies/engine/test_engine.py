from __future__ import annotations

import importlib

import pytest
import torch

from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.infrastructure.training.strategies.engine import (
    LossInputs,
    Prediction,
    PreparedInputs,
)

from ._fakes import Adapter, Computer, Predictor, Preparer, Reporter, Term, engine, step, table

engine_module = importlib.import_module(
    "spectramr.infrastructure.training.strategies.engine.engine"
)


def test_parts_run_in_order_and_columns_keep_order():
    log: list[str] = []
    result = engine(
        log,
        predictor=Predictor(log, {"aux": torch.tensor(0.5)}),
        computer=Computer(log, table(tv=2.0)),
        terms=[Term(log, "loss_tv", "tv"), Term(log, "loss_pre", None, 0.25)],
        reporters=[Reporter(log)],
    ).run(step())

    assert log == ["prepare", "predict", "adapt", "declared", "report", "loss_tv", "loss_pre"]
    assert list(result.losses) == ["aux", "g_total_loss", "l1", "psnr", "loss_tv", "loss_pre"]
    # l1 = 2, aux = 0.5, tv = 2 * 1, pre = 0.25
    assert result.losses["g_total_loss"].item() == pytest.approx(4.75)
    assert result.losses["loss_tv"].item() == 1.0


def test_computer_gets_step_counters_losses_and_adapter_kwargs():
    log: list[str] = []
    computer = Computer(log)
    declared = {"hfen": object()}
    engine(log, computer=computer, declared_losses=declared).run(step(iteration=9))

    assert computer.seen == (3, 9, declared, {"mask": "m"})


def test_adapter_reads_batch_context_and_intermediates():
    log: list[str] = []

    class ContextPreparer(Preparer):
        def prepare(self, step):
            return PreparedInputs(model_input=step.input_batch, batch_context={"mask": "k"})

    class StagedPredictor(Predictor):
        def predict(self, prepared):
            stage = prepared.model_input * 2
            return Prediction(output=stage, intermediates=[stage])

    class ReadingAdapter(Adapter):
        def adapt(self, step, prepared, prediction):
            kwargs = {
                "mask": prepared.batch_context["mask"],
                "intermediate_outputs": prediction.intermediates,
            }
            return LossInputs(pred=prediction.output, target=step.target_batch, kwargs=kwargs)

    computer = Computer(log)
    engine(
        log,
        preparer=ContextPreparer(log),
        predictor=StagedPredictor(log),
        loss_inputs=ReadingAdapter(log),
        computer=computer,
    ).run(step())

    kwargs = computer.seen[3]
    assert kwargs["mask"] == "k"
    assert len(kwargs["intermediate_outputs"]) == 1


def test_total_carries_gradient_to_the_input():
    log: list[str] = []
    s = step()
    engine(log).run(s).losses["g_total_loss"].backward()

    assert s.input_batch.grad is not None


@pytest.mark.parametrize("with_computer", [True, False])
@pytest.mark.parametrize(
    ("scheduled", "iteration", "added"),
    [
        (None, 0, 0.0),  # warm-up holds the term
        (None, 10, 3.0),
        ({"tv": 0.5}, 0, 0.5),  # a schedule override beats warm-up
    ],
)
def test_weight_comes_from_the_one_source(with_computer, scheduled, iteration, added):
    log: list[str] = []
    weights = table(warmup=5, tv=3.0)
    terms = [Term(log, "loss_tv", "tv")]
    if with_computer:
        computer = Computer(log, weights)
        computer.scheduled_weights = scheduled or {}
        result = engine(log, computer=computer, terms=terms).run(step(iteration))
        base = 2.0
    else:
        built = engine(log, computer=None, weights=weights, terms=[*terms, Term(log, "a", None)])
        result = built.run(step(iteration), scheduled=scheduled)
        base = 1.0

    assert result.losses["g_total_loss"].item() == pytest.approx(base + added)
    assert ("loss_tv" in result.losses) == bool(added)


def test_a_second_weight_channel_is_refused():
    log: list[str] = []
    with pytest.raises(ValueError, match="one weight source"):
        engine(log, weights=table())
    with pytest.raises(ValueError, match="scheduled_weights"):
        engine(log).run(step(), scheduled={"tv": 1.0})


def test_undeclared_term_weight_raises():
    log: list[str] = []
    built = engine(log, terms=[Term(log, "loss_tv", "tv")])

    with pytest.raises(ValueError, match="'tv'"):
        built.run(step())


def test_refuses_collisions_and_unapplied_losses():
    log: list[str] = []
    with pytest.raises(ValueError, match="without a loss computer"):
        engine(log, computer=None, declared_losses={"l1": object()})
    with pytest.raises(ValueError, match="unique"):
        engine(log, terms=[Term(log, "a", None), Term(log, "a", None)])
    with pytest.raises(ValueError, match="overwrite"):
        engine(log, terms=[Term(log, "l1", None)]).run(step())


def test_reporter_overwriting_a_column_raises():
    log: list[str] = []
    with pytest.raises(ValueError, match="overwrite"):
        engine(log, reporters=[Reporter(log), Reporter(log)]).run(step())


def test_zero_seed_is_real_for_a_complex_prediction():
    log: list[str] = []
    s = TrainingStepInput(input_batch=torch.ones(1, 1, 2, 2, dtype=torch.complex64))
    total = engine(log, computer=None, terms=[Term(log, "a", None)]).run(s).losses["g_total_loss"]

    assert total.dtype == torch.float32


def test_without_computer_terms_alone_form_the_total_and_nothing_raises():
    log: list[str] = []
    only_terms = engine(log, computer=None, terms=[Term(log, "a", None, 0.5)])
    assert only_terms.run(step()).losses["g_total_loss"].item() == 0.5
    with pytest.raises(RuntimeError, match="bare zero"):
        engine(log, computer=None).run(step())


def test_engine_adds_no_host_sync(monkeypatch):
    log: list[str] = []
    built = engine(
        log,
        predictor=Predictor(log, {"aux": torch.tensor(0.5)}),
        computer=Computer(log, table(tv=2.0)),
        terms=[Term(log, "loss_tv", "tv")],
    )
    s = step()

    def refuse(*_args, **_kwargs):
        raise AssertionError("host sync")

    for name in ("item", "cpu", "tolist", "numpy", "__bool__", "__float__", "__int__"):
        monkeypatch.setattr(torch.Tensor, name, refuse)
    built.run(s)


def test_an_unreported_term_is_hidden_from_the_sinks_only(monkeypatch):
    seen: list[str] = []
    monkeypatch.setattr(engine_module, "report_weighted_terms", lambda terms: seen.extend(terms))
    log: list[str] = []
    terms = [Term(log, "a", None), Term(log, "off", None, 0.0, reported=False)]
    losses = engine(log, terms=terms).run(step()).losses

    assert seen == ["a"]
    assert list(losses) == ["g_total_loss", "l1", "a", "off"]
    assert losses["g_total_loss"].item() == pytest.approx(3.0)
