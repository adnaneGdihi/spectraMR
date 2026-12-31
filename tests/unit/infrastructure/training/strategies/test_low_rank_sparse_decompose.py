"""Regression: the low-rank + sparse (RPCA) decomposition must actually run.

2026-05-31 audit — :class:`LowRankSparseStrategy` keyed
the entire RPCA splitting on ``batch.get("prediction")``, a key the parent
:class:`ReconstructionTrainingStrategy` never writes. The lookup therefore
always returned ``None`` and the strategy silently degraded to a plain
reconstruction loss — the L+S decomposition (the whole paradigm) never ran.

The strategy decomposes the prediction the reconstruction step just graded
as ``X = L + S``: it declares the nuclear / sparse / consistency terms for the
step engine.

These tests construct the strategy via ``object.__new__`` (bypassing the heavy
``ReconstructionTrainingStrategy.__init__``) and set only the attributes the
terms touch, and compute the terms on a prediction as the engine does.
"""

from __future__ import annotations

import types
from unittest.mock import patch

import pytest
import torch

from spectramr.infrastructure.training.strategies.low_rank_sparse_strategy import (
    LowRankSparseStrategy,
)
from spectramr.infrastructure.training.strategies.reconstruction import (
    ReconstructionTrainingStrategy,
)


class _StubGenerator(torch.nn.Module):
    """Maps a (B, T, H, W) input to a (B, T, H, W) temporal stack via one
    learnable scale, so we can assert gradient flow from the L+S terms."""

    def __init__(self) -> None:
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Non-trivial, full-rank-ish transform keeps the SVT/soft-threshold
        # paths exercised rather than collapsing to zero.
        return self.scale * x + 0.01


def _make_strategy(generator):
    """A strategy with only the attrs the terms touch."""
    s = object.__new__(LowRankSparseStrategy)
    s.env = types.SimpleNamespace(generator=generator)
    s.device = torch.device("cpu")
    # Class-level loss weights are inherited; make them visibly non-zero.
    s.tau_low_rank = 0.05
    s.tau_sparse = 0.05
    s.lambda_nuclear = 1e-3
    s.lambda_sparse = 1e-2
    s.lambda_consistency = 1e-3
    return s


def _terms(strategy, prediction):
    """The declared terms, computed on ``prediction`` as the step engine does."""
    ctx = types.SimpleNamespace(graded=types.SimpleNamespace(pred=prediction))
    return {term.name: term.compute(ctx) for term in strategy._plan_step(None)[1]}


class TestLowRankSparseDecompose:
    def test_declares_the_three_terms(self):
        s = _make_strategy(_StubGenerator())
        out = _terms(s, s.env.generator(torch.randn(2, 4, 8, 8)))

        assert list(out) == ["loss_nuclear", "loss_sparse", "loss_ls_consistency"]
        # Nuclear term is the reliable witness that the decomposition ran (the
        # sparse term can legitimately be 0 when the residual is fully below the
        # soft-threshold tau).
        assert out["loss_nuclear"].item() > 0.0

    def test_nuclear_sparse_terms_flow_gradient_to_generator(self):
        gen = _StubGenerator()
        s = _make_strategy(gen)
        sum(_terms(s, gen(torch.randn(2, 4, 8, 8))).values()).backward()
        assert gen.scale.grad is not None
        assert torch.any(gen.scale.grad != 0)


def test_one_svd_serves_the_three_terms_and_no_forward_is_run():
    gen = _StubGenerator()
    s = _make_strategy(gen)
    frames = torch.randn(2, 4, 8, 8)
    calls = []
    gen.register_forward_hook(lambda *a: calls.append("forward"))
    with patch.object(s, "_svt", wraps=s._svt) as svt:
        _terms(s, frames)
    assert svt.call_count == 1
    assert calls == []


def test_a_failed_svd_is_raised():
    s = _make_strategy(_StubGenerator())
    with pytest.raises(RuntimeError):
        s._svt(torch.full((1, 4, 16), float("nan")), 0.05)


def test_a_prediction_without_a_frame_axis_is_refused():
    s = _make_strategy(_StubGenerator())
    with pytest.raises(ValueError, match="prediction stack"):
        _terms(s, torch.randn(2, 8, 8))


def _config_with_block(block):
    """A frozen-ish config stub exposing ``config.training.low_rank_sparse``."""
    return types.SimpleNamespace(training=types.SimpleNamespace(low_rank_sparse=block))


def _init_strategy_with_config(config):
    """Run ``LowRankSparseStrategy.__init__`` with the heavy parent ``__init__``
    stubbed to a no-op that only sets ``self.config``.

    This isolates the knob read/validate/stamp logic added to the strategy's
    ``__init__`` without constructing a full TrainingEnvironment.
    """

    def fake_parent_init(self, env=None, device=None, **kwargs):
        self.config = config
        self.logging_service = None

    s = object.__new__(LowRankSparseStrategy)
    with patch.object(
        ReconstructionTrainingStrategy, "__init__", fake_parent_init
    ):
        LowRankSparseStrategy.__init__(s, env=None, device=None)
    return s


class TestLowRankSparseKnobWiring:
    """Regression: the RPCA knobs must be read from the frozen config, not
    silently fall back to the hard-coded class-attribute defaults.

    Pre-fix the strategy had no ``__init__`` reading config, so
    ``strategy.lambda_nuclear`` was always the class literal ``1e-3``
    regardless of YAML — these tests fail on that code and pass now.
    """

    def test_yaml_value_flows_through_to_instance(self):
        block = types.SimpleNamespace(
            tau_low_rank=0.05,
            tau_sparse=0.05,
            lambda_nuclear=0.4242,  # distinctive, != default 1e-3
            lambda_sparse=1e-2,
            lambda_consistency=1e-3,
        )
        s = _init_strategy_with_config(_config_with_block(block))
        assert s.lambda_nuclear == 0.4242
        # Distinct from the class-attribute default — proves the YAML value
        # flowed through rather than the literal being used.
        assert s.lambda_nuclear != LowRankSparseStrategy.lambda_nuclear
        # Stamped into provenance for audit.
        assert s._resolved_rpca_knobs["lambda_nuclear"] == 0.4242

    def test_missing_block_uses_documented_defaults(self):
        s = _init_strategy_with_config(_config_with_block(None))
        assert s.tau_low_rank == 0.05
        assert s.lambda_nuclear == 1e-3
        assert s._resolved_rpca_knobs["lambda_sparse"] == 1e-2

    def test_negative_weight_raises(self):
        block = types.SimpleNamespace(
            tau_low_rank=0.05,
            tau_sparse=0.05,
            lambda_nuclear=-1.0,  # illegal
            lambda_sparse=1e-2,
            lambda_consistency=1e-3,
        )
        with pytest.raises(ValueError):
            _init_strategy_with_config(_config_with_block(block))

    def test_all_knobs_resolved_and_stamped(self):
        block = types.SimpleNamespace(
            tau_low_rank=0.11,
            tau_sparse=0.22,
            lambda_nuclear=0.33,
            lambda_sparse=0.44,
            lambda_consistency=0.55,
        )
        s = _init_strategy_with_config(_config_with_block(block))
        assert s._resolved_rpca_knobs == {
            "tau_low_rank": 0.11,
            "tau_sparse": 0.22,
            "lambda_nuclear": 0.33,
            "lambda_sparse": 0.44,
            "lambda_consistency": 0.55,
        }
        # The decomposition path reads these instance attrs, so they must match.
        assert s.tau_low_rank == 0.11
        assert s.lambda_consistency == 0.55


def test_a_single_frame_prediction_is_refused() -> None:
    """[B, 1, H, W] has no second frame to share a low-rank part with."""
    with pytest.raises(ValueError, match="T >= 2"):
        _terms(_make_strategy(_StubGenerator()), torch.rand(2, 1, 16, 16))
