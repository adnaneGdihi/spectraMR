"""``validation_objective``: ``val_loss`` is the training objective, one owner."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from spectramr.infrastructure.training.strategies.mixins.validation_objective import (
    UNEVALUATED_AT_VALIDATION,
    declared_unevaluated_terms,
    validation_objective,
)

X = torch.zeros(1, 1, 2, 2)


class _Hooked:
    loop_state = SimpleNamespace(iteration=7, epoch=2)

    def _validation_loss(self, inp, tgt, pred, ctx, batch):
        self.seen = (pred, ctx, batch)
        return torch.tensor(1.5, requires_grad=True) * 2


class _Deferring(_Hooked):
    def _validation_loss(self, *args):
        return NotImplemented

    def _compute_losses(self, inp, tgt, epoch, **kwargs):
        self.called = (epoch, kwargs)
        return {"g_total_loss": torch.tensor(0.75, requires_grad=True) * 1}, {}


class _Bare:
    loop_state = SimpleNamespace(iteration=1, epoch=0)

    def _compute_losses(self, inp, tgt, epoch, **kwargs):
        return {"g_total_loss": torch.rand(())}, {}


def test_a_prediction_hook_answers_and_the_result_is_detached() -> None:
    s = _Hooked()
    out = validation_objective(s, X, X, X + 1, {"k": 1}, "batch")
    assert float(out) == 3.0 and not out.requires_grad
    assert s.seen[1] == {"k": 1} and s.seen[2] == "batch"


def test_a_prediction_hook_sees_the_pair_in_the_folded_layout() -> None:
    """The caller holds the prediction depth-folded; a 5-D pair is folded to match it."""
    seen = {}

    class _Shapes(_Hooked):
        def _validation_loss(self, inp, tgt, pred, ctx, batch):
            seen.update(inp=inp.shape, tgt=tgt.shape, pred=pred.shape)
            return torch.zeros(())

    volume = torch.zeros(2, 8, 4, 4, 3)
    validation_objective(_Shapes(), volume, volume, torch.zeros(6, 8, 4, 4), {}, None)
    assert seen["inp"] == seen["tgt"] == seen["pred"] == (6, 8, 4, 4)


def test_not_implemented_runs_the_strategys_own_training_step_at_the_live_iteration() -> None:
    s = _Deferring()
    out = validation_objective(s, X, X, None, {}, "batch")
    assert float(out) == 0.75
    epoch, kwargs = s.called
    assert epoch == 2 and kwargs["iteration"] == 7 and kwargs["batch"] == "batch"


def test_a_strategy_without_a_hook_runs_its_training_step_under_fixed_draws() -> None:
    first = validation_objective(_Bare(), X, X, None, {}, None, batch_idx=3)
    again = validation_objective(_Bare(), X, X, None, {}, None, batch_idx=3)
    other = validation_objective(_Bare(), X, X, None, {}, None, batch_idx=4)
    assert float(first) == float(again) != float(other)


def test_a_failure_raises() -> None:
    class _Broken(_Bare):
        def _compute_losses(self, *a, **k):
            raise RuntimeError("loss failed")

    with pytest.raises(RuntimeError, match="loss failed"):
        validation_objective(_Broken(), X, X, None, {}, None)


def test_a_strategy_with_no_loop_raises_rather_than_assuming_iteration_zero() -> None:
    class _NoLoop:
        def _compute_losses(self, *a, **k):
            return {"g_total_loss": torch.zeros(())}, {}

    with pytest.raises(AttributeError, match="loop_state"):
        validation_objective(_NoLoop(), X, X, None, {}, None)


def test_declared_unevaluated_terms_are_named_not_silent() -> None:
    gen = SimpleNamespace(auxiliary_losses=lambda: {})
    s = SimpleNamespace(
        env=SimpleNamespace(
            losses={"deep_supervision": object(), "unit_gain": object(), "l1": object()},
            generator=gen,
        ),
        config=SimpleNamespace(
            training=SimpleNamespace(tall_sr=SimpleNamespace(lambda_locality=0.1))
        ),
    )
    assert set(declared_unevaluated_terms(s)) == set(UNEVALUATED_AT_VALIDATION)
    s.env = SimpleNamespace(losses={"l1": object()}, generator=SimpleNamespace())
    s.config = SimpleNamespace(training=SimpleNamespace(tall_sr=None))
    assert declared_unevaluated_terms(s) == ()


class _Mutating:
    """A planted strategy whose training step advances a counter, a seam and a queue."""

    loop_state = SimpleNamespace(iteration=1, epoch=0)
    checkpointed_counters = ("_steps",)
    validation_restored_state = ("_seam", "_queue")

    def __init__(self) -> None:
        self._steps = 4
        self._seam = torch.zeros(2)
        self._queue = [torch.ones(1)]

    def _compute_losses(self, inp, tgt, epoch, **kwargs):
        self._steps += 1
        self._seam.add_(1.0)
        self._queue.append(torch.ones(1))
        return {"g_total_loss": torch.tensor(0.5)}, {}


def test_a_mutating_training_step_leaves_declared_state_unchanged_by_validation() -> None:
    s = _Mutating()
    out = validation_objective(s, X, X, None, {}, None)
    assert float(out) == 0.5
    assert s._steps == 4 and float(s._seam.sum()) == 0.0 and len(s._queue) == 1


def test_undeclared_state_is_not_restored() -> None:
    class _Undeclared(_Mutating):
        validation_restored_state = ()
        checkpointed_counters = ()

    s = _Undeclared()
    validation_objective(s, X, X, None, {}, None)
    assert s._steps == 5


@pytest.mark.parametrize(
    ("path", "names"),
    [
        ("reconstruction.ReconstructionStepMixin", {"_last_prediction", "_last_target"}),
        (
            "bald_acquisition_strategy.BALDAcquisitionStrategy",
            {"_acquired_mask", "_n_acquired", "_step_count"},
        ),
        ("hypernetwork_strategy.AcquisitionHypernetworkStrategy", {"_lcah_train_phi"}),
        ("bloch_synth_strategy.BlochSynthesisStrategy", {"last_dispersion_beta"}),
        ("loupe_strategy.LOUPEStrategy", {"_steps_seen"}),
        ("scas_strategy.SCASStrategy", {"_steps_seen", "_last_prediction"}),
    ],
)
def test_strategies_that_advance_state_in_the_training_step_declare_it(path, names) -> None:
    import importlib

    from spectramr.infrastructure.training.strategies.mixins.validation_objective import (
        _restored_names,
    )

    mod, cls = path.rsplit(".", 1)
    klass = getattr(
        importlib.import_module(f"spectramr.infrastructure.training.strategies.{mod}"), cls
    )
    probe = object.__new__(klass)
    assert names <= set(_restored_names(probe))


def test_quality_matching_answers_validation_without_running_the_fit() -> None:
    from spectramr.infrastructure.training.strategies.quality_matching_strategy import (
        QualityMatchingStrategy,
    )

    s = object.__new__(QualityMatchingStrategy)
    s.loop_state = SimpleNamespace(iteration=0, epoch=0)
    out = validation_objective(s, X, X, X, {}, None)
    assert float(out) == 0.0


class _InputGrad:
    """A planted objective that differentiates w.r.t. an input, as PGD and PINN terms do."""

    loop_state = SimpleNamespace(iteration=1, epoch=0)
    objective_needs_input_grad = True

    def __init__(self) -> None:
        self.weight = torch.nn.Parameter(torch.tensor(2.0))

    def _compute_losses(self, inp, tgt, epoch, **kwargs):
        delta = torch.zeros_like(inp, requires_grad=True)
        loss = (self.weight * (inp + delta)).pow(2).sum()
        (grad,) = torch.autograd.grad(loss, delta)
        return {"g_total_loss": grad.abs().sum() + loss}, {}


def test_an_input_gradient_objective_runs_and_leaves_parameter_grads_untouched() -> None:
    s = _InputGrad()
    out = validation_objective(s, X + 1, X, None, {}, None)
    assert torch.isfinite(out) and not out.requires_grad
    assert s.weight.grad is None


def test_planted_an_undeclared_input_gradient_objective_raises_under_no_grad() -> None:
    class _Undeclared(_InputGrad):
        objective_needs_input_grad = False

    with pytest.raises(RuntimeError, match="does not require grad"):
        validation_objective(_Undeclared(), X + 1, X, None, {}, None)


@pytest.mark.parametrize(
    "path",
    [
        "spectramr.infrastructure.training.strategies.adversarial_robustness_strategy.AdversarialRobustnessStrategy",
        "spectramr.infrastructure.training.strategies.certified_robustness_strategy.CertifiedRobustnessStrategy",
        "spectramr.infrastructure.training.strategies.diff_siren.DIFFSirenStrategy",
    ],
)
def test_strategies_whose_objective_takes_input_gradients_declare_it(path) -> None:
    import importlib

    module, _, name = path.rpartition(".")
    assert getattr(importlib.import_module(module), name).objective_needs_input_grad is True


def test_a_fit_s_mean_over_its_known_items_passes_through() -> None:
    from spectramr.core.metrics.sample_scores import KnownSampleMean

    mean = KnownSampleMean.of(torch.tensor([2.0, float("nan")]), mean=2.0, known=1.0)

    class _Fit(_Hooked):
        def _validation_loss(self, *args):
            return mean

    assert validation_objective(_Fit(), X, X, X, {}, None) is mean
