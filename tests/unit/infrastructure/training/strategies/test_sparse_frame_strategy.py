"""Tests for SparseFrameStrategy (A-6.5 SCO-Frame, component C)."""

from __future__ import annotations

import math
import types

import pytest
import torch

from spectramr.config.schemas.training.sparse_frame import SparseFrameConfig
from spectramr.infrastructure.training.strategies.sparse_frame_strategy import SparseFrameStrategy
from spectramr.models.generators.tight_frame_learner import TightFrameLearner
from tests.unit.infrastructure.training.strategies._shared_step_stub import shared_step_stub


def _strategy(lam_c: float, lam_p: float = 0.01) -> SparseFrameStrategy:
    strat = object.__new__(SparseFrameStrategy)
    strat.env = types.SimpleNamespace(generator=TightFrameLearner(num_atoms=8, kernel_size=3))
    strat._lambda_coherence = lam_c
    strat._lambda_parseval = lam_p
    from spectramr.models.losses.registry import create_loss

    strat._coherence_loss = create_loss("frame_coherence")
    return strat


def test_adds_coherence_and_parseval_to_g_total_loss(monkeypatch) -> None:
    import spectramr.infrastructure.training.strategies.sparse_frame_strategy as mod

    base = torch.tensor(1.0, requires_grad=True)
    monkeypatch.setattr(
        mod.ReconstructionTrainingStrategy,
        "_compute_losses_impl",
        shared_step_stub(lambda self, **k: {"g_total_loss": base}),
    )
    strat = _strategy(lam_c=0.1, lam_p=0.01)
    out = strat._compute_losses_impl(input_batch=None, target_batch=None, epoch=0)
    assert "frame_coherence" in out and "frame_parseval" in out
    assert out["g_total_loss"].requires_grad
    assert float(out["g_total_loss"].detach()) > 1.0  # penalties added on top of base recon loss


def test_a_step_without_gradient_plans_no_penalty() -> None:
    with torch.no_grad():
        assert _strategy(lam_c=0.1)._plan_step(None)[1] == ()


def test_no_coherence_term_when_lambda_zero(monkeypatch) -> None:
    import spectramr.infrastructure.training.strategies.sparse_frame_strategy as mod

    base = torch.tensor(1.0, requires_grad=True)
    monkeypatch.setattr(
        mod.ReconstructionTrainingStrategy,
        "_compute_losses_impl",
        shared_step_stub(lambda self, **k: {"g_total_loss": base}),
    )
    strat = _strategy(lam_c=0.0, lam_p=0.0)  # both off -> control
    out = strat._compute_losses_impl(input_batch=None, target_batch=None, epoch=0)
    assert "frame_coherence" not in out
    assert float(out["g_total_loss"].detach()) == pytest.approx(1.0)


def test_validation_emits_mutual_coherence_witness(monkeypatch) -> None:
    from spectramr.infrastructure.training.strategies.mixins.model_validation import (
        ModelValidationMixin,
    )

    # The base validation_step runs (the proven DC gate); only the scoring below it is stubbed.
    monkeypatch.setattr(
        ModelValidationMixin, "validation_step", lambda self, *a, **k: {"val_psnr": 30.0}
    )
    assert "validation_step" not in SparseFrameStrategy.__dict__
    strat = _strategy(lam_c=0.1)
    out = strat.validation_step(torch.zeros(1, 1, 4, 4), torch.zeros(1, 1, 4, 4))
    assert out["val_psnr"] == 30.0
    assert 0.0 <= out["val_mutual_coherence"] <= 1.0 + 1e-6


def _config(cfg: SparseFrameConfig, *entries: dict) -> types.SimpleNamespace:
    from spectramr.config.schemas.loss import LossConfigSchema

    losses = LossConfigSchema(image_losses=list(entries), policy={"output_domain": "image"})
    return types.SimpleNamespace(training=types.SimpleNamespace(sparse_frame=cfg), losses=losses)


def test_setup_reads_config_block(monkeypatch) -> None:
    import spectramr.infrastructure.training.strategies.sparse_frame_strategy as mod

    monkeypatch.setattr(
        mod.ReconstructionTrainingStrategy, "_setup_strategy_specific_components", lambda self: None
    )
    cfg = SparseFrameConfig(lambda_coherence=0.25, lambda_parseval=0.02)
    strat = object.__new__(SparseFrameStrategy)
    strat.config = _config(cfg)
    strat.env = types.SimpleNamespace(generator=TightFrameLearner(num_atoms=8, kernel_size=3))
    strat.logging_service = None
    strat._setup_strategy_specific_components()
    assert strat._lambda_coherence == 0.25
    assert strat._lambda_parseval == 0.02
    assert strat.sparse_frame_provenance == {
        "lambda_coherence": 0.25,
        "lambda_parseval": 0.02,
        "coherence_penalty": "smooth_max",
        "coherence_beta": 1000.0,
        "coherence_offset": pytest.approx(math.log(28) / 1000.0),
    }


def _setup_from_config(monkeypatch, cfg: SparseFrameConfig) -> SparseFrameStrategy:
    import spectramr.infrastructure.training.strategies.sparse_frame_strategy as mod

    monkeypatch.setattr(
        mod.ReconstructionTrainingStrategy, "_setup_strategy_specific_components", lambda self: None
    )
    base = torch.tensor(1.0, requires_grad=True)
    monkeypatch.setattr(
        mod.ReconstructionTrainingStrategy,
        "_compute_losses_impl",
        shared_step_stub(lambda self, **k: {"g_total_loss": base}),
    )
    strat = object.__new__(SparseFrameStrategy)
    strat.config = _config(cfg)
    torch.manual_seed(0)
    strat.env = types.SimpleNamespace(generator=TightFrameLearner(num_atoms=8, kernel_size=3))
    strat.logging_service = None
    strat._setup_strategy_specific_components()
    return strat


@pytest.mark.parametrize("penalty", ["smooth_max", "frobenius"])
def test_config_selected_penalty_reaches_g_total_loss(monkeypatch, penalty: str) -> None:
    # Production path: schema -> setup -> registry-built loss -> g_total_loss.
    from spectramr.models.losses.frame_coherence_loss import (
        gram_offdiagonal_penalty,
        smooth_max_coherence_penalty,
    )

    cfg = SparseFrameConfig(
        lambda_coherence=0.05, lambda_parseval=0.0, coherence_penalty=penalty, coherence_beta=40.0
    )
    strat = _setup_from_config(monkeypatch, cfg)
    out = strat._compute_losses_impl(input_batch=None, target_batch=None, epoch=0)
    w = strat.env.generator.atoms().detach()
    smooth = float(smooth_max_coherence_penalty(w, 40.0))
    frob = float(gram_offdiagonal_penalty(w))
    expected = smooth if penalty == "smooth_max" else frob
    other = frob if penalty == "smooth_max" else smooth
    added = float(out["g_total_loss"].detach()) - 1.0
    assert added == pytest.approx(0.05 * expected, rel=1e-5)
    assert added != pytest.approx(0.05 * other, rel=1e-3)
    out["g_total_loss"].backward()
    assert strat.env.generator.analysis.weight.grad is not None


def test_positive_lambda_without_atoms_raises(monkeypatch) -> None:
    strat = _setup_from_config(monkeypatch, SparseFrameConfig(lambda_coherence=0.05))
    strat.env = types.SimpleNamespace(generator=torch.nn.Linear(2, 2))
    with pytest.raises(ValueError, match="atoms"):
        strat._compute_losses_impl(input_batch=None, target_batch=None, epoch=0)


def test_schema_rejects_unknown_penalty_and_bad_beta() -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        SparseFrameConfig(coherence_penalty="max")
    with pytest.raises(ValidationError):
        SparseFrameConfig(coherence_beta=0.0)
    with pytest.raises(ValidationError):
        SparseFrameConfig(coherence_beta=1.0e6)


def test_schema_rejects_out_of_bounds_lambda() -> None:
    # A pathological weight must be rejected at config-load, not discovered at divergence.
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        SparseFrameConfig(lambda_coherence=1e6)
    with pytest.raises(ValidationError):
        SparseFrameConfig(lambda_parseval=-1.0)


def test_strategy_registered_and_config_mounted() -> None:
    from spectramr.config.schemas.training.base import TrainingStrategyConfigSchema
    from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory

    assert "sparse_frame" in TrainingStrategyFactory.STRATEGY_CLASS_PATHS
    assert "sparse_frame" in TrainingStrategyConfigSchema.model_fields


def test_positive_parseval_weight_without_a_penalty_raises(monkeypatch) -> None:
    import spectramr.infrastructure.training.strategies.sparse_frame_strategy as mod

    monkeypatch.setattr(
        mod.ReconstructionTrainingStrategy,
        "_compute_losses_impl",
        shared_step_stub(lambda self, **k: {"g_total_loss": torch.tensor(1.0, requires_grad=True)}),
    )
    strat = _strategy(lam_c=0.0, lam_p=0.01)
    strat.env = types.SimpleNamespace(generator=torch.nn.Linear(2, 2))
    with pytest.raises(ValueError, match="parseval_penalty"):
        strat._compute_losses_impl(input_batch=None, target_batch=None, epoch=0)


def _built(monkeypatch, *entries: dict) -> SparseFrameStrategy:
    import spectramr.infrastructure.training.strategies.sparse_frame_strategy as mod

    monkeypatch.setattr(
        mod.ReconstructionTrainingStrategy, "_setup_strategy_specific_components", lambda self: None
    )
    strat = object.__new__(SparseFrameStrategy)
    strat.config = _config(SparseFrameConfig(coherence_beta=500.0), *entries)
    strat.env = types.SimpleNamespace(generator=TightFrameLearner(num_atoms=8, kernel_size=3))
    strat.logging_service = None
    strat._setup_strategy_specific_components()
    return strat


def test_a_listed_frame_coherence_entry_without_kwargs_builds_what_the_block_declares(
    monkeypatch,
) -> None:
    entry = {"name": "frame_coherence", "weight": 0.1}
    alone, listed = _built(monkeypatch), _built(monkeypatch, entry)
    assert (alone._coherence_loss.penalty, alone._coherence_loss.beta) == ("smooth_max", 500.0)
    assert (listed._coherence_loss.penalty, listed._coherence_loss.beta) == ("smooth_max", 500.0)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"beta": 1.0}, r"frame_coherence.*\['beta'\].*fixed"),
        ({"penalty": "frobenius"}, r"frame_coherence.*\['penalty'\].*fixed"),
        ({"bogus": 1}, r"frame_coherence.*\['bogus'\].*\['beta', 'penalty'\]"),
    ],
)
def test_a_listed_kwarg_is_refused_not_dropped(monkeypatch, kwargs: dict, match: str) -> None:
    from spectramr.domain.exceptions import ConfigurationError

    with pytest.raises(ConfigurationError, match=match):
        _built(monkeypatch, {"name": "frame_coherence", "weight": 0.1, "kwargs": kwargs})


def test_the_fixed_kwargs_are_declared_for_the_provenance_stamp() -> None:
    assert set(SparseFrameStrategy.fixed_loss_kwargs["frame_coherence"]) == {"penalty", "beta"}


def test_the_run_record_stamps_the_fixed_kwargs() -> None:
    from spectramr.config.settings import TrainingSettings
    from spectramr.infrastructure.logging.provenance import collect_run_provenance

    cfg = TrainingSettings.from_yaml("experiments/inprogress/sparse_frame/exp_sco_frame.yaml")
    rec = collect_run_provenance(config=cfg, seed=42, device="cpu", run_name="t")
    assert set(rec["losses"]["strategy_fixed_kwargs"]["frame_coherence"]) == {"penalty", "beta"}
