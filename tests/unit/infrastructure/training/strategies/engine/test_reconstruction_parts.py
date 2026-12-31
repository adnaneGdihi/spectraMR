"""The reconstruction step's parts, and the seams training and validation share."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from spectramr.data.batch_types import BatchAdapter
from spectramr.infrastructure.training.strategies.engine import PreparedInputs, StepContext
from spectramr.infrastructure.training.strategies.engine.reconstruction_parts import (
    EpistemicVarianceReporter,
    LocalityForward,
)

from .._diffusion_golden import batch_for
from .._strategy_recordings import RECORD_DIR, STEP, built, load_manifest


def test_locality_leads_the_auxiliary_terms():
    class Generator(nn.Module):
        def auxiliary_losses(self):
            return {"loss_aux": torch.tensor(1.0)}

        def last_locality_loss(self):
            return torch.tensor(2.0)

    generator = Generator()
    generator.track_locality = False
    forward = LocalityForward(lambda x, kw, ctx: (x, None), lambda: generator, 0.5)

    prediction = forward.predict(PreparedInputs(model_input=torch.ones(1)))

    assert generator.track_locality is True
    assert list(prediction.auxiliary) == ["loss_locality", "loss_aux"]
    assert prediction.auxiliary["loss_locality"].item() == 1.0


def test_epistemic_variance_only_for_an_evidential_head():
    reporter = EpistemicVarianceReporter()
    params = torch.tensor([0.0, 2.0, 3.0, 4.0]).reshape(1, 4, 1, 1)

    def context(kwargs):
        graded = SimpleNamespace(kwargs=kwargs)
        return StepContext(step=None, prepared=None, prediction=None, graded=graded)

    assert reporter.report(context({})) == {}
    columns = reporter.report(context({"nig_params": params}))
    assert columns["nig_epistemic_var"].item() == pytest.approx(4.0 / (2.0 * 2.0))


def test_validation_scores_through_the_training_steps_loss_path(tmp_path):
    record = load_manifest()["recorded"]["ReconstructionTrainingStrategy"]
    arm = RECORD_DIR / "arms" / "ReconstructionTrainingStrategy.yaml"
    assert record["batch"] == "plain"
    with built(arm, tmp_path) as (strategy, _):
        batch = batch_for(strategy.config)
        batch.update({k: (batch[k] * 0.2).clamp(-1.0, 1.0) for k in ("input", "target")})
        batch = BatchAdapter.from_dict(batch)
        split, calls = strategy._loss_inputs, []

        def spy(*args):
            calls.append(args)
            return split(*args)

        strategy._loss_inputs = spy
        strategy.loop_state.iteration = STEP
        inputs, target = batch["input"], batch["target"]
        losses = strategy._compute_losses_impl(inputs, target, 0, iteration=STEP, batch=batch)
        total = losses["g_total_loss"].detach()
        context = strategy._prepare_batch_context(inputs, target, batch=batch)
        validation = strategy._validation_loss(
            inputs, target, strategy._last_prediction.detach(), context, batch
        )

        assert len(calls) == 2
        torch.testing.assert_close(validation.detach(), total)


def test_an_in_place_edit_of_env_losses_reaches_the_next_step(tmp_path):
    arm = RECORD_DIR / "arms" / "ReconstructionTrainingStrategy.yaml"
    with built(arm, tmp_path) as (strategy, _):
        batch = batch_for(strategy.config)
        batch = BatchAdapter.from_dict(batch)
        inputs, target = batch["input"], batch["target"]

        def l1_column():
            losses = strategy._compute_losses_impl(inputs, target, 0, iteration=STEP, batch=batch)
            return losses["l1"].item()

        assert l1_column() != 7.0
        strategy.env.losses["l1"] = lambda pred, target: pred.sum() * 0 + 7.0
        assert l1_column() == 7.0
