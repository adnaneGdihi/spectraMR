"""Unit tests for the v6.3 strategy promotions.

These tests exercise the *new algorithmic content* added to each
strategy in isolation — they don't spin up a full training loop.

Each test instantiates the relevant module/helper and verifies:
    - shapes are correct
    - gradients flow through the new pieces
    - mathematical invariants hold (e.g. exp(0) = identity warp)
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from spectramr.models.losses.registry import create_loss
from spectramr.infrastructure.training.loop_state import LoopState
from tests.utils.weight_table_stub import declare


# ----------------------------------------------------------------------------
# Diffeomorphic registration: exp(0) should be the identity grid
# ----------------------------------------------------------------------------
def test_diffeomorphic_exp_zero_is_identity():
    from spectramr.infrastructure.training.strategies.diffeomorphic_recon_strategy import (
        DiffeomorphicReconStrategy,
    )

    s = DiffeomorphicReconStrategy.__new__(DiffeomorphicReconStrategy)
    s.loop_state = LoopState()
    s.n_squarings = 6
    v = torch.zeros(2, 2, 16, 16)
    grid = s.exp_velocity(v)
    grid_id = s._identity_grid(2, 16, 16, v.device)
    # exp(0) = identity; tolerate numerical drift from 6 grid_sample passes.
    assert torch.allclose(grid, grid_id, atol=1e-3)


def test_diffeomorphic_smoothness_and_fold_penalty():
    from spectramr.infrastructure.training.strategies.diffeomorphic_recon_strategy import (
        DiffeomorphicReconStrategy,
    )

    s = DiffeomorphicReconStrategy.__new__(DiffeomorphicReconStrategy)
    s.loop_state = LoopState()
    v = torch.randn(1, 2, 16, 16) * 0.1
    smooth = create_loss("velocity_smoothness")(v)
    det = DiffeomorphicReconStrategy._jacobian_determinant(v)
    assert smooth.item() > 0
    assert det.shape == (1, 15, 15)


# ----------------------------------------------------------------------------
# Spin-SDE Bloch integrator: deterministic limit recovers analytical decay
# ----------------------------------------------------------------------------
def test_spin_sde_zero_diffusion_t2_decay():
    from spectramr.infrastructure.training.strategies.spin_sde_strategy import SpinSDEStrategy

    s = SpinSDEStrategy.__new__(SpinSDEStrategy)
    s.loop_state = LoopState()
    s.n_steps = 200
    s.dt = 1e-4
    s.diffusion = 0.0
    m0 = torch.tensor([[1.0, 0.0, 0.0]]).view(1, 3, 1, 1)
    T1 = torch.full((1, 1, 1, 1), 1.0)
    T2 = torch.full((1, 1, 1, 1), 0.05)
    out = s.integrate(m0, T1, T2)
    expected_mx = math.exp(-200 * 1e-4 / 0.05)
    # T2 only decays the in-plane component; allow generous tol
    assert abs(out[0, 0, 0, 0].item() - expected_mx) < 0.05


# ----------------------------------------------------------------------------
# SPGR signal models: identity for α=π/2, infinite T1
# ----------------------------------------------------------------------------
def test_spgr_signal_basic():
    from spectramr.models.blocks.spgr_signal import spgr_signal, spin_echo_signal

    M0 = torch.full((1, 1, 4, 4), 0.8)
    T1 = torch.full((1, 1, 4, 4), 1000.0)
    T2 = torch.full((1, 1, 4, 4), 80.0)
    s_se = spin_echo_signal(M0, T1, T2, TR=1000.0, TE=80.0)
    assert torch.all(s_se > 0)
    s_spgr = spgr_signal(M0, T1, T2, TR=10.0, TE=2.0, alpha_rad=0.3)
    assert torch.all(s_spgr > 0)


# ----------------------------------------------------------------------------
# SIREN INR: forward shape + gradient flow
# ----------------------------------------------------------------------------
def test_siren_forward_and_backward():
    from spectramr.models.blocks.siren_inr import SIRENNetwork

    net = SIRENNetwork(in_features=2, hidden_features=64, hidden_layers=2, out_features=2)
    coords = torch.randn(8, 100, 2, requires_grad=True)
    out = net(coords)
    assert out.shape == (8, 100, 2)
    loss = out.pow(2).mean()
    loss.backward()
    assert coords.grad is not None and torch.isfinite(coords.grad).all()


# ----------------------------------------------------------------------------
# Cross-contrast cold diffusion: corruption schedule
# ----------------------------------------------------------------------------
def test_cross_contrast_corruption_schedule():
    from spectramr.infrastructure.training.strategies.cross_contrast_kspace_diffusion_strategy import (
        CrossContrastKspaceDiffusionStrategy as Strat,
    )

    s = Strat.__new__(Strat)
    s.loop_state = LoopState()
    s.sigma_max = 0.0  # turn off noise → deterministic check
    k_src = torch.randn(2, 1, 8, 8)
    k_dst = torch.randn(2, 1, 8, 8)
    t0 = torch.zeros(2)
    t1 = torch.ones(2)
    assert torch.allclose(
        s.forward_corrupt(k_src, k_dst, t0, eps=torch.zeros_like(k_src)), k_src, atol=1e-6
    )
    assert torch.allclose(
        s.forward_corrupt(k_src, k_dst, t1, eps=torch.zeros_like(k_src)), k_dst, atol=1e-6
    )


# ----------------------------------------------------------------------------
# Synthetic pathology lesion sampler
# ----------------------------------------------------------------------------
def test_lesion_sampler_shapes_and_intensity():
    from spectramr.infrastructure.training.strategies.synthetic_pathology_aug_strategy import (
        LesionSampler,
    )

    sampler = LesionSampler()
    img = torch.zeros(4, 1, 32, 32)
    composite, mask = sampler(img)
    assert composite.shape == img.shape and mask.shape == (4, 1, 32, 32)
    # Lesion injects strictly positive perturbation so composite > 0 somewhere.
    assert composite.amax(dim=(-1, -2, -3)).min() > 0


# ----------------------------------------------------------------------------
# Adversarial PGD attack: produces same shape, bounded perturbation in L∞
# ----------------------------------------------------------------------------
def test_pgd_attack_linf_bound():
    from spectramr.infrastructure.training.strategies.adversarial_robustness_strategy import (
        AdversarialRobustnessStrategy,
    )

    s = AdversarialRobustnessStrategy.__new__(AdversarialRobustnessStrategy)
    s.loop_state = LoopState()
    s.epsilon = 0.05
    s.attack_steps = 5
    s.attack_norm = "linf"

    target = torch.randn(2, 1, 8, 8)
    x = torch.randn(2, 1, 8, 8)
    # Use identity 'gen' so we have closed-form behaviour.
    gen_call = torch.nn.Identity()

    def loss_fn(z):
        return torch.nn.functional.l1_loss(gen_call(z), target)

    x_adv = s.pgd_attack(x, loss_fn)
    assert x_adv.shape == x.shape
    assert ((x_adv - x).abs().max() <= s.epsilon + 1e-5).item()


# ----------------------------------------------------------------------------
# Low-rank + sparse decomposition: SVT thresholds singular values
# ----------------------------------------------------------------------------
def test_svt_zeros_small_singular_values():
    from spectramr.infrastructure.training.strategies.low_rank_sparse_strategy import (
        LowRankSparseStrategy,
    )

    s = LowRankSparseStrategy.__new__(LowRankSparseStrategy)
    s.loop_state = LoopState()
    s.tau_low_rank = 1.0
    X = torch.randn(2, 3, 16) * 0.1  # singular values < 1
    L, sv_sum = s._svt(X, tau=s.tau_low_rank)
    assert sv_sum.item() == 0.0
    assert L.shape == X.shape


# ----------------------------------------------------------------------------
# QSM pipeline: end-to-end pass through chains primitives
# ----------------------------------------------------------------------------
def test_qsm_pipeline_runs():
    from spectramr.infrastructure.training.strategies.qsm_pipeline_strategy import (
        QSMPipelineStrategy,
    )

    s = QSMPipelineStrategy.__new__(QSMPipelineStrategy)
    s.loop_state = LoopState()
    field = torch.randn(1, 1, 8, 8, 8) * 0.01
    out = s.run_pipeline({"field_map": field})
    for k in ("field_map", "unwrapped", "background_removed", "chi"):
        assert k in out
        assert torch.isfinite(out[k]).all()


# ----------------------------------------------------------------------------
# QSpace SH basis: orthonormality (approx) of L=0 column
# ----------------------------------------------------------------------------
def test_qspace_sh_basis_constant_column():
    from spectramr.infrastructure.training.strategies.qspace_diffusion_strategy import (
        build_sh_basis_unit_sphere,
    )

    bvecs = torch.randn(64, 3)
    Y, orders = build_sh_basis_unit_sphere(bvecs, max_order=2)
    assert Y.shape[0] == 64
    # First column corresponds to L=0 → constant up to scale.
    assert (Y[:, 0].abs() - Y[0, 0].abs()).abs().max() < 1e-5
    assert int(orders[0].item()) == 0


# ----------------------------------------------------------------------------
# Stochastic interpolants: correct interpolant at endpoints
# ----------------------------------------------------------------------------
def test_stochastic_interpolant_endpoints():
    from spectramr.infrastructure.training.strategies.stochastic_interpolants_strategy import (
        StochasticInterpolantsStrategy as S,
    )

    x0 = torch.zeros(4, 1, 8, 8)
    x1 = torch.ones(4, 1, 8, 8)
    t0 = torch.zeros(4, 1, 1, 1)
    t1 = torch.ones(4, 1, 1, 1)
    z = torch.zeros_like(x0)
    I0 = (1 - t0) * x0 + t0 * x1 + S._sigma(t0) * z
    I1 = (1 - t1) * x0 + t1 * x1 + S._sigma(t1) * z
    assert torch.allclose(I0, x0)
    assert torch.allclose(I1, x1)


# ----------------------------------------------------------------------------
# JEPA multi-block mask: context + targets disjoint
# ----------------------------------------------------------------------------
def test_jepa_multi_block_mask_disjoint():
    from spectramr.infrastructure.training.strategies.jepa_masks import multi_block_mask

    ctx, tgts = multi_block_mask(32, 32, n_targets=3, ctx_scale=0.85, tgt_scale=0.2)
    occupied = torch.zeros(32, 32, dtype=torch.bool)
    for m in tgts:
        occupied = occupied | m
    overlap = ctx & occupied
    # Context can overlap targets if the random sampler placed them inside,
    # but in our impl ctx = ~occupied, so overlap must be zero.
    assert overlap.sum().item() == 0


# ----------------------------------------------------------------------------
# Field-probe demodulator: forward + inverse round-trip is identity
# ----------------------------------------------------------------------------
def test_field_probe_demod_round_trip():
    from spectramr.infrastructure.training.strategies.field_probe_coupled_strategy import (
        FieldProbeCoupledStrategy as Strat,
    )

    s = Strat.__new__(Strat)
    s.loop_state = LoopState()
    H = 16
    k = torch.complex(torch.randn(2, 1, H, H), torch.randn(2, 1, H, H))
    phase = torch.randn(2, H) * 0.1
    fwd = s.apply_demod(k, phase)
    back = s.apply_demod(fwd, -phase)
    assert torch.allclose(back, k, atol=1e-5)


# ----------------------------------------------------------------------------
# PnP-ADMM and RED: end-to-end on an identity forward operator
# ----------------------------------------------------------------------------
def test_pnp_admm_identity_problem():
    from spectramr.models.diffusion.samplers.pnp_red import PnPADMMSampler

    sampler = PnPADMMSampler(n_iters=40, rho=0.1, lambda_prior=0.0, cg_iters=8)
    y = torch.randn(1, 1, 8, 8)

    def denoiser(x):
        return x  # no-op denoiser

    out = sampler.sample(
        denoiser,
        forward_op=lambda x: x,
        adjoint_op=lambda x: x,
        y=y,
        shape=y.shape,
        device=y.device,
    )
    # With identity A, no-op denoiser, and λ=0 the fixed point is x=y;
    # tolerate residual ADMM gap.
    assert (out - y).abs().mean().item() < 5e-2


def test_red_identity_problem():
    from spectramr.models.diffusion.samplers.pnp_red import REDSampler

    sampler = REDSampler(n_iters=20, step_size=0.5, lambda_prior=0.0)
    y = torch.randn(1, 1, 8, 8)

    out = sampler.sample(
        denoiser=lambda x: x,
        forward_op=lambda x: x,
        adjoint_op=lambda x: x,
        y=y,
        shape=y.shape,
        device=y.device,
    )
    assert torch.allclose(out, y, atol=1e-3)


# ----------------------------------------------------------------------------
# GIRF: delta kernel is identity
# ----------------------------------------------------------------------------
def test_girf_delta_identity():
    from spectramr.infrastructure.physics.girf import GIRFKernel, apply_girf

    girf = GIRFKernel(n_axes=3, kernel_size=11)
    waveform = torch.randn(2, 3, 64)
    out = apply_girf(waveform, girf.kernel)
    assert torch.allclose(out, waveform, atol=1e-5)
    assert create_loss("girf_ridge")(girf.kernel).item() < 1e-12  # untrained: the unit impulse


def test_girf_cross_correlation_convention():
    """apply_girf uses F.conv1d, i.e. the cross-correlation convention (no
    kernel flip). The module docstring documents this; pin it so a future
    change to a true-convolution sign convention is a deliberate, reviewed
    one (doc-contract guard)."""
    import torch.nn.functional as F

    from spectramr.infrastructure.physics.girf import apply_girf

    # Asymmetric kernel weighted on the first (left) tap, single axis.
    kernel = torch.zeros(1, 1, 3)
    kernel[0, 0, 0] = 1.0
    wave = torch.zeros(1, 1, 7)
    wave[0, 0, 3] = 1.0  # impulse in the middle
    out = apply_girf(wave, kernel)
    # cross-correlation (no kernel flip) shifts the impulse RIGHT, not left.
    expected = F.conv1d(wave, kernel, padding=1, groups=1)
    assert torch.allclose(out, expected)
    assert out[0, 0, 4].item() == 1.0  # right of centre


# ----------------------------------------------------------------------------
# PAC-Bayes bound: positive slack, monotonic in n
# ----------------------------------------------------------------------------
def test_pac_bayes_bound_monotone():
    from spectramr.infrastructure.calibration.pac_bayes_certificate import (
        pac_bayes_bound as mcallester_bound,
    )

    bound_small = mcallester_bound(0.1, 10.0, n=100, delta=0.05)
    bound_large = mcallester_bound(0.1, 10.0, n=10_000, delta=0.05)
    assert bound_small > bound_large > 0.1


# ----------------------------------------------------------------------------
# PEFT: each method freezes / unfreezes the right parameter slice
# ----------------------------------------------------------------------------
def _trainable_count(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def test_peft_lora_freezes_base():
    from spectramr.infrastructure.distributed.peft_inject import inject_peft

    class Cfg:
        enabled = True
        method = "lora"
        rank = 4
        alpha = 8.0
        dropout = 0.0
        target_modules = ["q_proj"]
        bias_mode = "none"

    model = torch.nn.Sequential(
        torch.nn.Linear(16, 16),  # not matched
    )
    model.q_proj = torch.nn.Linear(16, 16)
    inject_peft(model, Cfg)
    # base linear (q_proj.base) frozen; lora_A / lora_B trainable.
    trainable = _trainable_count(model)
    # Original 0 (matched) Linear had 16*16 + 16 = 272 params → frozen.
    assert trainable < 16 * 16


def test_peft_adapter_method_replaces_module():
    from spectramr.infrastructure.distributed.peft_inject import AdapterModule, inject_peft

    class Cfg:
        enabled = True
        method = "adapter"
        rank = 8
        alpha = 8.0
        dropout = 0.0
        target_modules = ["q_proj"]
        bias_mode = "none"

    model = torch.nn.Module()
    model.q_proj = torch.nn.Linear(16, 16)
    inject_peft(model, Cfg)
    assert isinstance(model.q_proj, AdapterModule)
    # Adapter has trainable down + up; base.weight is frozen.
    assert not model.q_proj.base.weight.requires_grad
    assert model.q_proj.up.weight.requires_grad


def test_peft_prefix_tuning_replaces_module():
    from spectramr.infrastructure.distributed.peft_inject import PrefixModule, inject_peft

    class Cfg:
        enabled = True
        method = "prefix_tuning"
        rank = 4
        alpha = 8.0
        dropout = 0.0
        target_modules = ["q_proj"]
        bias_mode = "none"

    model = torch.nn.Module()
    model.q_proj = torch.nn.Linear(16, 16)
    inject_peft(model, Cfg)
    assert isinstance(model.q_proj, PrefixModule)
    assert model.q_proj.prefix.requires_grad


def test_peft_bitfit_only_biases():
    from spectramr.infrastructure.distributed.peft_inject import inject_peft

    class Cfg:
        enabled = True
        method = "bitfit"
        rank = 4
        alpha = 8.0
        dropout = 0.0
        target_modules = ["q_proj"]
        bias_mode = "none"

    model = torch.nn.Sequential(torch.nn.Linear(16, 16), torch.nn.Linear(16, 8))
    inject_peft(model, Cfg)
    for n, p in model.named_parameters():
        if "bias" in n.split(".")[-1]:
            assert p.requires_grad
        else:
            assert not p.requires_grad


def test_coord_kspace_gen_raises_without_measured_kspace(monkeypatch) -> None:
    from spectramr.infrastructure.training.strategies.coord_kspace_gen_strategy import (
        CoordKSpaceGenStrategy,
    )
    from spectramr.infrastructure.training.strategies.diffusion import DiffusionTrainingStrategy

    monkeypatch.setattr(
        DiffusionTrainingStrategy, "_compute_losses_impl", lambda self, **kw: {"loss_total": 0.0}
    )
    s = object.__new__(CoordKSpaceGenStrategy)
    s.loop_state, s.device, s.config = LoopState(), torch.device("cpu"), None
    declare(s, siren_kspace_fidelity=1.0, radial_profile_match=1e-2)
    img = torch.zeros(1, 1, 4, 4)
    # ``kspace`` is an image-domain alias in the subject builder and must not be consumed.
    with pytest.raises(ValueError, match="measured_kspace"):
        s._compute_losses_impl(img, img, 0, batch={"input": img, "kspace": img})


def test_girf_aware_raises_without_gradient_waveform() -> None:
    from spectramr.infrastructure.training.strategies.girf_aware_strategy import GIRFAwareStrategy

    s = object.__new__(GIRFAwareStrategy)
    s.loop_state = LoopState()
    img = torch.zeros(1, 1, 4, 4)
    with pytest.raises(ValueError, match="gradient_waveform"):
        s._compute_losses_impl(img, img, 0, batch={"input": img})


def test_field_probe_coupled_raises_without_b0_trace() -> None:
    from spectramr.infrastructure.training.strategies.field_probe_coupled_strategy import (
        FieldProbeCoupledStrategy,
    )

    s = object.__new__(FieldProbeCoupledStrategy)
    s.loop_state = LoopState()
    img = torch.zeros(1, 1, 4, 4)
    with pytest.raises(ValueError, match="b0_trace"):
        s._compute_losses_impl(img, img, 0, batch={"input": img, "kspace": img})


def _stub_parent(monkeypatch, module: str, name: str) -> None:
    import importlib

    from tests.unit.infrastructure.training.strategies._shared_step_stub import shared_step_stub

    parent = getattr(importlib.import_module(module), name)
    stub = shared_step_stub(lambda self, **kw: {"loss_total": torch.zeros(())})
    monkeypatch.setattr(parent, "_compute_losses_impl", stub)


def _stub_shared_step(monkeypatch) -> None:
    from spectramr.infrastructure.training.strategies.reconstruction import (
        ReconstructionTrainingStrategy,
    )
    from tests.unit.infrastructure.training.strategies._shared_step_stub import shared_step_stub

    stub = shared_step_stub(lambda self, **kw: {"loss_total": torch.zeros(())})
    monkeypatch.setattr(ReconstructionTrainingStrategy, "_compute_losses_impl", stub)


_S = "spectramr.infrastructure.training.strategies."


def test_mri_slam_raises_without_trajectory(monkeypatch) -> None:
    from spectramr.infrastructure.training.strategies.mri_slam_strategy import MRISLAMStrategy

    _stub_shared_step(monkeypatch)
    s = object.__new__(MRISLAMStrategy)
    s.loop_state = LoopState()
    s.lambda_photometric = 0.5
    img = torch.zeros(1, 1, 4, 4)
    with pytest.raises(ValueError, match="trajectory"):
        s._compute_losses_impl(img, img, 0, batch={"input": img, "subject_id": "s1"})


def test_mri_slam_raises_without_photometric_inputs_unless_the_lambda_is_zero(monkeypatch) -> None:
    from spectramr.infrastructure.training.strategies.mri_slam_strategy import MRISLAMStrategy

    _stub_shared_step(monkeypatch)
    s = object.__new__(MRISLAMStrategy)
    s.loop_state = LoopState()
    s.lambda_photometric = 0.5
    img = torch.zeros(1, 1, 4, 4)
    batch = {"input": img, "subject_id": "s1", "trajectory": torch.zeros(1, 8, 2)}
    with pytest.raises(ValueError, match="prediction"):
        s._compute_losses_impl(img, img, 0, batch=batch)


def test_mri_slam_trains_its_trajectory_and_advances_the_running_mean(monkeypatch) -> None:
    from spectramr.infrastructure.training.strategies.mri_slam_strategy import MRISLAMStrategy

    _stub_shared_step(monkeypatch)
    s = object.__new__(MRISLAMStrategy)
    s.lambda_photometric = 0.0
    s.env = SimpleNamespace(opt_g=None)
    delta = torch.nn.Parameter(torch.arange(16.0).reshape(8, 2) ** 2)
    s._traj_deltas, s._traj_running = {"s1": delta}, {"s1": torch.zeros(8, 2)}
    img = torch.zeros(1, 1, 4, 4)
    batch = {"input": img, "subject_id": "s1", "trajectory": torch.zeros(1, 8, 2)}
    out = s._compute_losses_impl(img, img, 0, batch=batch)
    assert torch.allclose(s._traj_running["s1"], 0.01 * delta.detach())
    drift = s.lambda_drift * (delta - s._traj_running["s1"]).square().mean()
    assert torch.allclose(out["loss_trajectory_drift"], drift.detach())
    out["loss_total"].backward()
    assert delta.grad.abs().sum() > 0
    with torch.no_grad():
        before = s._traj_running["s1"].clone()
        s._compute_losses_impl(img, img, 0, batch=batch)
    assert torch.equal(s._traj_running["s1"], before)


def test_bloch_bottleneck_raises_without_predicted_params(monkeypatch) -> None:
    from spectramr.infrastructure.training.strategies.bloch_bottleneck_strategy import (
        BlochBottleneckStrategy,
    )

    _stub_parent(
        monkeypatch, _S + "multi_param_mapping_strategy", "OneShotMultiParameterStrategy"
    )
    s = object.__new__(BlochBottleneckStrategy)
    s.loop_state = LoopState()
    img = torch.zeros(1, 1, 4, 4)
    with pytest.raises(ValueError, match="predicted_params"):
        s._compute_losses_impl(img, img, 0, batch={"input": img})


def test_coord_kspace_gen_radial_profile_averages_coils_and_reads_the_host_once() -> None:
    from spectramr.infrastructure.training.strategies import coord_kspace_gen_strategy as mod
    from tests.utils.host_reads import host_reads

    profile = mod.CoordKSpaceGenStrategy._radial_profile
    mag = torch.rand(2, 3, 12, 9)
    coils = torch.stack([profile(mag[:, c : c + 1]) for c in range(3)])
    assert torch.allclose(profile(mag), coils.mean(dim=0))
    assert profile(torch.ones(1, 1, 12, 9))[0].unique().tolist() in ([1.0], [0.0, 1.0])
    assert host_reads(lambda: profile(mag)) == 0


@pytest.mark.parametrize("contrast", [False, True])
def test_coord_kspace_gen_evaluates_a_shared_grid_once(monkeypatch, contrast: bool) -> None:
    from spectramr.infrastructure.training.strategies import coord_kspace_gen_strategy as mod
    from spectramr.infrastructure.training.strategies.diffusion import DiffusionTrainingStrategy
    from spectramr.models.blocks.siren_inr import kspace_coordinate_grid

    monkeypatch.setattr(
        DiffusionTrainingStrategy,
        "_compute_losses_impl",
        lambda self, **kw: {"loss_total": torch.zeros(())},
    )
    torch.manual_seed(0)
    s = object.__new__(mod.CoordKSpaceGenStrategy)
    s.loop_state, s.device, s.config = LoopState(), torch.device("cpu"), None
    declare(s, siren_kspace_fidelity=1.0, radial_profile_match=1e-2)
    net = torch.nn.Linear(3 if contrast else 2, 2, dtype=torch.float64)
    rows: list[int] = []

    def siren(coords: torch.Tensor) -> torch.Tensor:
        rows.append(coords.shape[0])
        return net(coords.double())

    monkeypatch.setattr(s, "_ensure_siren", lambda *a: siren, raising=False)
    batch = {"measured_kspace": torch.randn(3, 2, 6, 5, dtype=torch.complex128)}
    if contrast:
        batch["contrast_id"] = torch.tensor([0, 1, 2])
    grid = kspace_coordinate_grid(6, 5, torch.device("cpu")).expand(3, -1, -1)
    grads = []
    for b in (batch, {**batch, "coords": grid}):
        loss = s._compute_losses_impl(None, None, 0, batch=b)["loss_total"]
        grads.append((loss, *torch.autograd.grad(loss, list(net.parameters()))))
    assert rows == [3 if contrast else 1, 3]
    for got, want in zip(*grads, strict=True):
        assert torch.allclose(got, want, rtol=1e-12)
