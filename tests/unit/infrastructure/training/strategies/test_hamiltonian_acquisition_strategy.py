"""Unit tests for HamiltonianAcquisitionStrategy (B-4 / Bundle P7).

The base ``BaseTrainingStrategy.__init__`` builds heavy infra (AMP, optimizer
stepper, DI services), so we exercise the strategy's *own* logic by constructing
it via ``object.__new__`` and attaching the minimal attributes the methods read.
This isolates the component under test (config coercion, coverage rasterisation,
magnitude reduction, loss assembly + gradient flow) without standing up the
whole training environment.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from spectramr.infrastructure.training.loop_state import LoopState
from spectramr.config.schemas.training.hamiltonian_acquisition import (
    HamiltonianAcquisitionConfig,
)
from spectramr.infrastructure.training.strategies.hamiltonian_acquisition_strategy import (
    HamiltonianAcquisitionStrategy,
)
from spectramr.models.acquisition.hamiltonian_trajectory_generator import (
    HamiltonianTrajectoryGenerator,
)
from spectramr.models.registry import MODEL_REGISTRY  # noqa: F401  (import side effects)


def _loss_comp(name, weight=1.0, enabled=True):
    return SimpleNamespace(name=name, weight=weight, enabled=enabled, role="target")


def _make_config(ham_block=None, image_losses=None, kspace_losses=()):
    """Minimal duck-typed config the strategy reads via attribute access."""
    if image_losses is None:
        image_losses = [_loss_comp("l1", 1.0, True)]
    losses = SimpleNamespace(
        image_losses=image_losses,
        complex_losses=[],
        kspace_losses=list(kspace_losses),
        policy=SimpleNamespace(output_domain="image"),
    )
    training = SimpleNamespace(
        hamiltonian_acquisition=ham_block
        if ham_block is not None
        else HamiltonianAcquisitionConfig(num_shots=2, samples_per_shot=16),
    )
    # _assert_model_kwargs_consistent reads config.model.model_kwargs and only
    # flags fields PRESENT in it; an empty dict is vacuously consistent with the
    # hamiltonian block (a real config carries the matching arch fields here).
    model = SimpleNamespace(model_kwargs={})
    data = SimpleNamespace(sampling=SimpleNamespace(patch_size=(16, 16, 1)))
    return SimpleNamespace(training=training, losses=losses, model=model, data=data)


def _build_strategy(config, generator):
    """Construct the strategy without the heavy base __init__."""
    strat = object.__new__(HamiltonianAcquisitionStrategy)
    strat.loop_state = LoopState()
    strat.config = config
    strat.device = torch.device("cpu")
    # What LossBuilder hands over as env.losses for the declared entries.
    strat.env = SimpleNamespace(
        generator=generator, config=config, losses={"l1": torch.nn.L1Loss()}
    )
    strat._setup_strategy_specific_components()
    return strat


@pytest.fixture
def generator():
    torch.manual_seed(0)
    return HamiltonianTrajectoryGenerator(
        spatial_dims=2, potential_arch="mlp", potential_hidden_dim=16,
        potential_num_layers=2, num_shots=4, samples_per_shot=16,
    )


def test_config_coercion_from_dict(generator):
    """A raw dict block is coerced to the typed HamiltonianAcquisitionConfig."""
    cfg = _make_config(
        ham_block={
            "potential_arch": "siren",
            "integrator": "leapfrog",
            "num_shots": 2,
            "samples_per_shot": 8,
        }
    )
    strat = _build_strategy(cfg, generator)
    assert isinstance(strat.ham_cfg, HamiltonianAcquisitionConfig)
    assert strat.ham_cfg.potential_arch == "siren"


def test_missing_block_raises(generator):
    cfg = _make_config()
    cfg.training.hamiltonian_acquisition = None
    with pytest.raises(ValueError, match="Missing"):
        _build_strategy(cfg, generator)


def test_no_recon_losses_raises(generator):
    cfg = _make_config(image_losses=[])
    with pytest.raises(ValueError, match="No enabled reconstruction losses"):
        _build_strategy(cfg, generator)


def test_image_magnitude_reduction():
    """5D / complex / multi-channel inputs reduce to [B,1,H,W] real."""
    # complex 4D
    x = torch.randn(2, 1, 8, 8, dtype=torch.complex64)
    mag = HamiltonianAcquisitionStrategy._to_image_magnitude(x)
    assert mag.shape == (2, 1, 8, 8) and not torch.is_complex(mag)
    # real-stacked 2-channel
    x2 = torch.randn(2, 2, 8, 8)
    assert HamiltonianAcquisitionStrategy._to_image_magnitude(x2).shape == (2, 1, 8, 8)
    # 5D volume
    x3 = torch.randn(2, 1, 8, 8, 3)
    assert HamiltonianAcquisitionStrategy._to_image_magnitude(x3).shape == (2, 1, 8, 8)


def test_coverage_weight_bounds_and_shape(generator):
    cfg = _make_config()
    strat = _build_strategy(cfg, generator)
    k_traj = torch.rand(4, 16, 2) - 0.5  # in [-0.5, 0.5]
    w = strat._coverage_weight(k_traj, 16, 16)
    assert w.shape == (1, 1, 16, 16)
    assert (w >= 0).all() and (w <= 1.0 + 1e-6).all()


def test_compute_losses_runs_and_backprops(generator):
    """Full loss path produces a finite g_total_loss that backprops to V_theta."""
    cfg = _make_config(image_losses=[_loss_comp("l1", 1.0, True)])
    strat = _build_strategy(cfg, generator)
    target = torch.rand(2, 1, 16, 16)
    losses = strat._compute_losses_impl(target, target, epoch=0)
    assert "g_total_loss" in losses
    assert "loss_hamiltonian_energy_conservation" in losses
    assert "loss_gradient_hardware_compliance" in losses
    total = losses["g_total_loss"]
    assert torch.isfinite(total).all()
    total.backward()
    grads = [p.grad for p in generator.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_compute_losses_no_nan(generator):
    cfg = _make_config()
    strat = _build_strategy(cfg, generator)
    target = torch.rand(1, 1, 16, 16)
    losses = strat._compute_losses_impl(target, target, epoch=0)
    for k, v in losses.items():
        if torch.is_tensor(v):
            assert torch.isfinite(v).all(), f"{k} is not finite"


def test_validation_step_reports_psnr_and_coverage(generator):
    cfg = _make_config()
    strat = _build_strategy(cfg, generator)
    target = torch.rand(1, 1, 16, 16)
    result = strat.validation_step(target, target)
    assert "val_psnr" in result and "val_kspace_coverage" in result
    assert all(isinstance(v, float) for v in result.values())


def test_deterministic_losses(generator):
    """Same generator state + target => identical total loss."""
    cfg = _make_config()
    strat = _build_strategy(cfg, generator)
    torch.manual_seed(7)
    target = torch.rand(1, 1, 16, 16)
    a = strat._compute_losses_impl(target, target, epoch=0)["g_total_loss"]
    b = strat._compute_losses_impl(target, target, epoch=0)["g_total_loss"]
    assert torch.allclose(a, b)


def test_hardware_loss_takes_matrix_size_from_the_patch_grid(generator):
    """#2276: the loss converts cycles/pixel with N read from data.sampling.patch_size."""
    cfg = _make_config()
    cfg.data.sampling.patch_size = (256, 256, 1)
    strat = _build_strategy(cfg, generator)
    assert strat.loss_hardware.matrix_size == 256


@pytest.mark.parametrize("patch", [None, (256, 192, 1), (0, 0, 1)])
def test_non_square_or_missing_grid_raises(generator, patch):
    cfg = _make_config()
    cfg.data.sampling.patch_size = patch
    with pytest.raises(ValueError, match="matrix size N"):
        _build_strategy(cfg, generator)


def test_validation_scores_the_chained_target(generator):
    """base.train_step fits the ``pre_loss_target`` output; validation used the raw target."""
    strat = _build_strategy(_make_config(), generator)
    seen = []
    strat._to_image_magnitude = lambda t: seen.append(t.clone()) or t
    strat.adapter_chains = {"pre_loss_target": [lambda t: t + 1.0]}
    target = torch.rand(1, 1, 16, 16)
    strat.validation_step(target, target)
    assert all(torch.equal(t, target + 1.0) for t in seen)


class _Spy(torch.nn.Module):
    """A builder instance standing in for env.losses['l1']; records that it was called."""

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        return (pred - target).abs().mean()


def test_recon_term_uses_the_builder_instance_and_the_shared_weight(generator):
    """The weight comes from the shared resolver: warm-up gated for l1, then declared."""
    strat = _build_strategy(_make_config(image_losses=[_loss_comp("l1", 10.0, True)]), generator)
    spy = _Spy()
    strat.env.losses = {"l1": spy}
    target = torch.rand(1, 1, 16, 16)
    totals = {}
    for it in (0, 2000):
        strat.loop_state = SimpleNamespace(iteration=it, loss_weight_overrides={})
        out = strat._compute_losses_impl(target, target, epoch=0)
        totals[it] = (out["g_total_loss"].detach(), out["loss_l1"])
    assert spy.calls == 2
    gated, live = totals[0], totals[2000]
    torch.testing.assert_close(live[0] - gated[0], 10.0 * live[1])
    assert "loss" not in out  # g_total_loss is the one total key


def test_a_loss_schedule_override_reaches_the_recon_term(generator):
    strat = _build_strategy(_make_config(image_losses=[_loss_comp("l1", 10.0, True)]), generator)
    target = torch.rand(1, 1, 16, 16)
    strat.loop_state = SimpleNamespace(iteration=2000, loss_weight_overrides={"l1": 0.0})
    off = strat._compute_losses_impl(target, target, epoch=0)
    strat.loop_state = SimpleNamespace(iteration=2000, loss_weight_overrides={"l1": 3.0})
    on = strat._compute_losses_impl(target, target, epoch=0)
    torch.testing.assert_close(
        on["g_total_loss"].detach() - off["g_total_loss"].detach(), 3.0 * on["loss_l1"]
    )


def test_a_kspace_loss_is_refused_not_dropped(generator):
    from spectramr.domain.exceptions import ConfigurationError

    cfg = _make_config(kspace_losses=[_loss_comp("weighted_kspace_l1", 0.5)])
    with pytest.raises(ConfigurationError, match="no k-space prediction"):
        _build_strategy(cfg, generator)


def test_a_declared_loss_the_builder_did_not_build_raises(generator):
    from spectramr.domain.exceptions import ConfigurationError

    strat = _build_strategy(_make_config(), generator)
    strat.env.losses = {}
    with pytest.raises(ConfigurationError, match=r"not in env\.losses"):
        strat._compute_losses_impl(torch.rand(1, 1, 16, 16), torch.rand(1, 1, 16, 16), epoch=0)


def test_a_loader_undersampling_declaration_is_refused(generator):
    cfg = _make_config()
    cfg.undersampling = SimpleNamespace(declares_no_acceleration=False)
    with pytest.raises(ValueError, match="base_acceleration"):
        _build_strategy(cfg, generator)


def test_energy_epsilon_reaches_the_loss_and_changes_the_term(generator):
    default = _build_strategy(_make_config(), generator)
    assert default.loss_energy.epsilon == 1e-6
    big = _build_strategy(
        _make_config(
            ham_block=HamiltonianAcquisitionConfig(
                num_shots=2, samples_per_shot=16, energy_epsilon=1.0
            )
        ),
        generator,
    )
    assert big.loss_energy.epsilon == 1.0
    energy = torch.tensor([[1e-3, 2e-3, 3e-3]])
    assert default.loss_energy(energy) > big.loss_energy(energy)


@pytest.mark.parametrize("bad", [0.0, -1e-6])
def test_energy_epsilon_must_be_positive(bad):
    with pytest.raises(ValueError, match="energy_epsilon"):
        HamiltonianAcquisitionConfig(energy_epsilon=bad)


def test_unknown_hamiltonian_field_fails_at_load():
    with pytest.raises(ValueError, match="energy_eps"):
        HamiltonianAcquisitionConfig(energy_eps=1.0)


@pytest.mark.parametrize("n", [16, 17])
def test_a_sample_at_k_zero_fully_covers_the_dc_bin(generator, n):
    """fft2c keeps DC at N // 2, so that is the bin a k = 0 sample must weight 1."""
    strat = _build_strategy(_make_config(), generator)
    w = strat._coverage_weight(torch.zeros(1, 1, 2), n, n)[0, 0]
    assert w[n // 2, n // 2] == pytest.approx(1.0)
    assert int(w.argmax()) == (n // 2) * n + n // 2
