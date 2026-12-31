"""Unit + regression tests for TeichmullerColdDiffusionStrategy.

Regression coverage for the four §6 findings:

* F1/F2: the strategy now applies a μ_t-parameterised SFC degrade→restore
  objective, so the schedule head receives a NON-ZERO, BATCH-DEPENDENT
  gradient (the old ``0.0 * μ`` no-op gave it none).
* F3: a missing ``training.teichmuller`` block RAISES at construction
  (no silent getattr-default fallback).
* F4: μ_T is a spatially-VARYING Beltrami field with ``|μ_T| < 1``
  everywhere (the old uniform-real ``0.5`` endpoint was degenerate).
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
import torch

from spectramr.config.schemas.training.teichmuller import (
    TeichmullerTrainingConfigSchema,
)
from spectramr.infrastructure.training.strategies.teichmuller_cold_diffusion_strategy import (
    TeichmullerColdDiffusionStrategy,
)
from tests.utils.mock_environment import create_mock_training_env
from tests.utils.weight_table_stub import weight_table


def _simple_model() -> torch.nn.Module:
    """Shape-preserving 1->1 channel conv generator."""
    return torch.nn.Sequential(
        torch.nn.Conv2d(1, 8, kernel_size=3, padding=1),
        torch.nn.ReLU(),
        torch.nn.Conv2d(8, 1, kernel_size=3, padding=1),
    )


def _mock_config(teichmuller: TeichmullerTrainingConfigSchema | None) -> MagicMock:
    config = MagicMock()
    config.device = "cpu"
    # No parallel block: a bare MagicMock would read as an unknown parallel.strategy.
    config.parallel = None
    config.optimization = MagicMock()
    config.optimization.optimizer.learning_rate = 1e-3
    # schema defaults; bare MagicMock fails StandardOptimizerStepper's raise-on-unknown
    config.optimization.gradient.clip.enabled = False
    config.optimization.gradient.activation_offload = "none"
    # mixed_precision.py validates amp_dtype; a bare MagicMock fails it
    config.optimization.precision.dtype = "float32"
    config.optimization.gradient.clip.method = "norm"
    config.optimization.gradient.clip.value = 1.0
    config.physics = None
    config.training = MagicMock()
    config.training.strategy_class = (
        "spectramr.infrastructure.training.strategies."
        "teichmuller_cold_diffusion_strategy.TeichmullerColdDiffusionStrategy"
    )
    # Explicit: a MagicMock would auto-create a child attr (never None).
    config.training.teichmuller = teichmuller
    return config


def _build_strategy(
    model: torch.nn.Module,
    teichmuller: TeichmullerTrainingConfigSchema | None,
) -> TeichmullerColdDiffusionStrategy:
    config = _mock_config(teichmuller)
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
    env = create_mock_training_env(
        config=config, device="cpu", generator=model, opt_g=optimizer
    )
    return TeichmullerColdDiffusionStrategy(env)


def _schedule_grad_vector(strategy: TeichmullerColdDiffusionStrategy) -> torch.Tensor:
    grads = [
        p.grad.detach().flatten()
        for p in strategy.schedule_head.parameters()
        if p.grad is not None
    ]
    assert grads, "schedule_head received no gradient at all"
    return torch.cat(grads)


# ---------------------------------------------------------------------------
# F3 — missing typed sub-block must RAISE (no silent fallback).
# ---------------------------------------------------------------------------
def test_missing_teichmuller_block_raises() -> None:
    """Pre-fix: getattr defaults silently to 0.95/16/8. Post-fix: raises."""
    with pytest.raises(ValueError, match="training.teichmuller"):
        _build_strategy(_simple_model(), teichmuller=None)


# ---------------------------------------------------------------------------
# F4 — μ_T is spatially varying with |μ_T| < 1.
# ---------------------------------------------------------------------------
def test_mu_T_is_spatially_varying_inside_unit_ball() -> None:
    cfg = TeichmullerTrainingConfigSchema(spatial_size=16, mu_t_max=0.7)
    strategy = _build_strategy(_simple_model(), teichmuller=cfg)

    mu_T = strategy.muT
    assert mu_T.is_complex()
    mag = mu_T.abs()
    # |μ_T| strictly inside the unit ball (homeomorphism constraint).
    assert torch.all(mag < 1.0)
    assert float(mag.max()) <= 0.7 + 1e-5
    # NON-uniform: the degenerate old endpoint was a constant 0.5 map.
    assert float(mag.std()) > 1e-3, "μ_T endpoint is spatially uniform (degenerate)"


# ---------------------------------------------------------------------------
# F1/F2 — schedule head gets a non-zero, batch-dependent gradient.
# ---------------------------------------------------------------------------
def test_schedule_head_receives_nonzero_gradient() -> None:
    torch.manual_seed(0)
    cfg = TeichmullerTrainingConfigSchema(spatial_size=8, n_steps=6)
    strategy = _build_strategy(_simple_model(), teichmuller=cfg)

    strategy.schedule_head.zero_grad(set_to_none=True)
    target = torch.randn(2, 1, 16, 16)
    # Fix the random step so the result is deterministic for the assertion.
    torch.manual_seed(123)
    losses = strategy._compute_losses_impl(input_batch=None, target_batch=target)
    losses["g_total_loss"].backward()

    grad = _schedule_grad_vector(strategy)
    # Pre-fix the only schedule-coupled term was ``0.0 * μ`` (zero gradient)
    # plus the batch-independent ``teich_smooth``; the degrade→restore loss
    # now drives a genuine non-zero gradient.
    assert float(grad.abs().sum()) > 0.0


def test_schedule_head_gradient_is_batch_dependent() -> None:
    cfg = TeichmullerTrainingConfigSchema(spatial_size=8, n_steps=6)
    strategy = _build_strategy(_simple_model(), teichmuller=cfg)

    torch.manual_seed(7)
    batch_a = torch.randn(2, 1, 16, 16)
    torch.manual_seed(11)
    batch_b = torch.randn(2, 1, 16, 16) * 3.0 + 1.0

    # Seed identically before each loss so the SAME schedule step is sampled;
    # any difference in the gradient then comes purely from the data.
    strategy.schedule_head.zero_grad(set_to_none=True)
    torch.manual_seed(42)
    strategy._compute_losses_impl(
        input_batch=None, target_batch=batch_a
    )["g_total_loss"].backward()
    grad_a = _schedule_grad_vector(strategy)

    strategy.schedule_head.zero_grad(set_to_none=True)
    torch.manual_seed(42)
    strategy._compute_losses_impl(
        input_batch=None, target_batch=batch_b
    )["g_total_loss"].backward()
    grad_b = _schedule_grad_vector(strategy)

    # Pre-fix: the schedule-coupled term was data-independent (``teich_smooth``
    # depends only on r), so grad_a == grad_b. Post-fix the degrade→restore
    # loss makes the gradient depend on the batch.
    assert not torch.allclose(grad_a, grad_b, atol=1e-7)


# ---------------------------------------------------------------------------
# F3 (cont.) — resolved knobs stamped into provenance.
# ---------------------------------------------------------------------------
def test_resolved_config_is_stamped() -> None:
    cfg = TeichmullerTrainingConfigSchema(
        r_max=0.9, spatial_size=8, n_steps=4, lambda_teichmuller=0.02
    )
    strategy = _build_strategy(_simple_model(), teichmuller=cfg)
    stamped = strategy.resolved_teichmuller_config
    assert stamped["r_max"] == 0.9
    assert stamped["spatial_size"] == 8
    assert stamped["n_steps"] == 4
    assert stamped["lambda_teichmuller"] == 0.02


# ---------------------------------------------------------------------------
# Schema — unknown knob rejected (extra="forbid").
# ---------------------------------------------------------------------------
def test_schema_rejects_unknown_knob() -> None:
    with pytest.raises(Exception):
        TeichmullerTrainingConfigSchema(not_a_real_knob=1.0)


def test_schema_rejects_out_of_ball_r_max() -> None:
    with pytest.raises(Exception):
        TeichmullerTrainingConfigSchema(r_max=1.5)


# ---------------------------------------------------------------------------
# Owned state checkpoint round trip (#2629): the schedule head keeps its key.
# ---------------------------------------------------------------------------
def test_schedule_head_checkpoint_keys_and_round_trip() -> None:
    torch.manual_seed(0)
    cfg = TeichmullerTrainingConfigSchema(spatial_size=8, n_steps=6)
    saved = _build_strategy(_simple_model(), teichmuller=cfg)
    state = saved.strategy_state_dict()
    # Registration must not move the head out of the checkpoint's "modules" entry.
    assert set(state["modules"]) == {"schedule_head"}
    assert set(state["modules"]["schedule_head"]) == set(saved.schedule_head.state_dict())
    assert not any(k.startswith("module.") for k in state["modules"]["schedule_head"])

    torch.manual_seed(1)
    fresh = _build_strategy(_simple_model(), teichmuller=cfg)
    fresh.load_strategy_state_dict(state)
    for key, value in saved.schedule_head.state_dict().items():
        assert torch.equal(fresh.schedule_head.state_dict()[key], value), key


def test_infer_refusal_names_the_missing_sampler() -> None:
    from spectramr.infrastructure.training.strategies.teichmuller_cold_diffusion_strategy import (
        TeichmullerColdDiffusionStrategy,
    )

    assert TeichmullerColdDiffusionStrategy.inference_family is None
    assert "no sampler" in TeichmullerColdDiffusionStrategy.inference_requires


# ---------------------------------------------------------------------------
# Loss ownership: both inline terms are weighted by training.teichmuller, every
# declared image loss folds onto (restored, target), and a duplicate list entry for
# the geodesic regulariser is refused instead of being silently re-weighted.
# ---------------------------------------------------------------------------
def test_a_declared_image_loss_folds_at_its_weight() -> None:
    from types import SimpleNamespace

    cfg = TeichmullerTrainingConfigSchema(spatial_size=8, n_steps=6)
    strategy = _build_strategy(_simple_model(), teichmuller=cfg)
    generator = strategy.generator_model
    torch.manual_seed(11)  # an unseeded target made the float32 delta depend on test order
    target = torch.randn(2, 1, 16, 16)
    totals = []
    for losses in ({}, {"hfen": lambda p, t: (p - t).pow(2).mean() + 0.25}):
        strategy.env = SimpleNamespace(generator=generator, losses=losses)
        strategy._declared_weights = {"hfen": 0.3}
        strategy._loss_weight_table = weight_table(strategy._declared_weights)
        torch.manual_seed(5)
        totals.append(strategy._compute_losses_impl(input_batch=None, target_batch=target))
    delta = float(totals[1]["g_total_loss"].detach()) - float(totals[0]["g_total_loss"].detach())
    assert delta == pytest.approx(0.3 * float(totals[1]["loss_hfen"]), rel=1e-4)
    # With nothing declared, the objective is exactly the two training-block terms.
    expected = cfg.lambda_degrade * totals[0]["teich_cold_recon"] + (
        cfg.lambda_teichmuller * totals[0]["teich_cold_geodesic_smoothness"]
    )
    assert float(totals[0]["g_total_loss"].detach()) == pytest.approx(float(expected.detach()))


def test_a_listed_teichmuller_geodesic_is_refused() -> None:
    from spectramr.config.schemas.loss import LossConfigSchema

    cfg = TeichmullerTrainingConfigSchema(spatial_size=8, n_steps=6)
    model = _simple_model()
    config = _mock_config(cfg)
    config.losses = LossConfigSchema(
        policy={"output_domain": "image"},
        image_losses=[{"name": "teichmuller_geodesic", "weight": 1.0}],
    )
    env = create_mock_training_env(
        config=config,
        device="cpu",
        generator=model,
        opt_g=torch.optim.SGD(model.parameters(), lr=1e-3),
    )
    with pytest.raises(ValueError, match="lambda_teichmuller"):
        TeichmullerColdDiffusionStrategy(env)


def test_a_listed_l1_is_refused() -> None:
    """A listed l1 would fold onto the pair the inline restoration term already scores."""
    from spectramr.config.schemas.loss import LossConfigSchema

    cfg = TeichmullerTrainingConfigSchema(spatial_size=8, n_steps=6)
    model = _simple_model()
    config = _mock_config(cfg)
    config.losses = LossConfigSchema(
        policy={"output_domain": "image"}, image_losses=[{"name": "l1", "weight": 1.0}]
    )
    env = create_mock_training_env(
        config=config,
        device="cpu",
        generator=model,
        opt_g=torch.optim.SGD(model.parameters(), lr=1e-3),
    )
    with pytest.raises(ValueError, match="lambda_degrade"):
        TeichmullerColdDiffusionStrategy(env)


def test_validation_scores_the_degraded_target_not_the_loader_input() -> None:
    cfg = TeichmullerTrainingConfigSchema(spatial_size=8, n_steps=6)
    strategy = _build_strategy(_simple_model(), teichmuller=cfg)

    class _Computer:
        def compute(self, pred, target):
            return {"mse": torch.mean((pred - target) ** 2)}

    strategy._validation_computer = _Computer()
    target = torch.randn(2, 1, 16, 16)
    out = strategy.validation_step(torch.full_like(target, 1e6), target)
    assert torch.isfinite(out["val_mse"]) and out["val_mse"] < 1e3  # input ignored
    assert "val_teich_cold_recon" in out


def test_a_step_forms_mu_for_the_drawn_step_only(monkeypatch) -> None:
    from spectramr.infrastructure.training.strategies import (
        teichmuller_cold_diffusion_strategy as mod,
    )

    cfg = TeichmullerTrainingConfigSchema(spatial_size=16, mu_t_max=0.7)
    strategy = _build_strategy(_simple_model(), teichmuller=cfg)
    strategy._loss_weight_table = weight_table({})
    real, used = mod.teichmuller_mu_schedule, []

    def spy(mu0, mu_t_end, r):
        used.append(r.detach())
        return real(mu0, mu_t_end, r)

    monkeypatch.setattr(mod, "teichmuller_mu_schedule", spy)
    x = torch.rand(2, 1, 16, 16)
    torch.manual_seed(3)
    strategy._compute_losses_impl(x, x, 0)
    torch.manual_seed(3)
    step = torch.randint(1, strategy.n_steps, (1,))
    assert torch.equal(used[0], strategy._sample_schedule(x.device).detach()[step])


def test_the_learned_schedule_cannot_collapse() -> None:
    """The restoration loss is lowest at no degradation, so the endpoints are not learnable."""
    torch.manual_seed(0)
    cfg = TeichmullerTrainingConfigSchema(spatial_size=8, n_steps=6, r_max=0.9)
    strategy = _build_strategy(_simple_model(), teichmuller=cfg)
    opt = torch.optim.SGD(strategy.schedule_head.parameters(), lr=10.0)
    for _ in range(50):  # an objective that only wants r -> 0
        opt.zero_grad()
        strategy._sample_schedule(torch.device("cpu")).sum().backward()
        opt.step()
    r = strategy._sample_schedule(torch.device("cpu")).detach()
    assert float(r[0]) == 0.0
    assert float(r[-1]) == pytest.approx(0.9, abs=1e-5)
    assert float(r[-2]) > 0.5
