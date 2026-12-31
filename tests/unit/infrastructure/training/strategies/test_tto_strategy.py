"""Regression tests for ConcreteTTOStrategy's data-consistency loss.

VF-smoke-2026-05-25: ``experiment_vf_tto_v2`` diverged with
``loss_dc=7673`` and rising (``gradient_explosion`` health flag) because
the DC residual was computed in un-normalized raw-k-space units. The fix
normalises by the measurement energy so the loss is O(1) and
scale-invariant. These tests pin that contract on the extracted
``_normalized_dc_loss`` helper.
"""

from __future__ import annotations

import math
import types

import pytest

torch = pytest.importorskip("torch")

from spectramr.core.metrics.registry import shared_metric  # noqa: E402
from spectramr.infrastructure.physics.fft_ops import ifft2c  # noqa: E402
from spectramr.infrastructure.training.loop_state import LoopState  # noqa: E402
from spectramr.infrastructure.training.strategies.tto_strategy import (  # noqa: E402
    ConcreteTTOStrategy,
)


def test_normalized_dc_loss_is_scale_invariant() -> None:
    """Scaling both measurement and prediction leaves the loss unchanged."""
    torch.manual_seed(0)
    y = torch.randn(2, 1, 8, 8, dtype=torch.complex64)
    pred = y + 0.1 * torch.randn(2, 1, 8, 8, dtype=torch.complex64)

    loss_unit = ConcreteTTOStrategy._normalized_dc_loss(pred, y)
    # Raw M4Raw-like scale: multiply by 1000.
    loss_scaled = ConcreteTTOStrategy._normalized_dc_loss(pred * 1000.0, y * 1000.0)

    assert torch.allclose(loss_unit, loss_scaled, atol=1e-5), (
        f"DC loss must be scale-invariant; got {loss_unit.item()} vs "
        f"{loss_scaled.item()}"
    )


def test_normalized_dc_loss_stays_order_one_at_large_scale() -> None:
    """The headline bug: raw-scale k-space must NOT yield an O(1e3) loss."""
    torch.manual_seed(1)
    y = 2000.0 * torch.randn(2, 1, 16, 16, dtype=torch.complex64)
    pred = y + 100.0 * torch.randn(2, 1, 16, 16, dtype=torch.complex64)

    loss = ConcreteTTOStrategy._normalized_dc_loss(pred, y)
    assert loss.item() < 1.0, (
        f"normalized DC loss should be O(1) even at raw k-space scale; "
        f"got {loss.item()} (the pre-fix unnormalized loss was ~7673)"
    )


def test_normalized_dc_loss_zero_on_perfect_match() -> None:
    y = torch.randn(1, 1, 8, 8, dtype=torch.complex64)
    loss = ConcreteTTOStrategy._normalized_dc_loss(y.clone(), y)
    assert loss.item() == pytest.approx(0.0, abs=1e-7)


def test_normalized_dc_loss_handles_zero_measurement() -> None:
    """The 1e-8 clamp prevents a divide-by-zero on an all-zero measurement."""
    y = torch.zeros(1, 1, 4, 4, dtype=torch.complex64)
    pred = torch.ones(1, 1, 4, 4, dtype=torch.complex64)
    loss = ConcreteTTOStrategy._normalized_dc_loss(pred, y)
    assert torch.isfinite(loss).all()


# ---------------------------------------------------------------------------
# _compute_losses_impl regression coverage
#
# Two fixes pinned here:
#   * Perf: the per-step train loss dict must NOT carry ``max_translation`` /
#     ``max_rotation_deg`` — those read ``MotionTrajectory`` properties that are
#     ``.item()``-backed (D2H GPU host-syncs) and must not run in the hot loop.
#     They are reported once per epoch in ``validation_step`` instead.
#   * Grad path: the bridge forward must NOT be wrapped in ``torch.no_grad()``,
#     so ``g_total_loss`` stays grad-connected to the trajectory θ̂ and the
#     trajectory actually trains.
# ---------------------------------------------------------------------------


class _IdentityBridgeGenerator(torch.nn.Module):
    """Tiny stand-in for the frozen HyperMambaUNet bridge.

    The prediction depends on BOTH the input k-space and the motion-corrupted
    fiducial, so gradients can flow back to θ̂ through the ``corrupted_fiducial``
    argument. Backbone weights are frozen (requires_grad=False) exactly as the
    real strategy freezes them.
    """

    def __init__(self) -> None:
        super().__init__()
        self.proj = torch.nn.Conv2d(2, 2, kernel_size=1, bias=False)
        for p in self.parameters():
            p.requires_grad = False

    def forward(
        self, input_batch: torch.Tensor, corrupted_fiducial: torch.Tensor
    ) -> torch.Tensor:
        return self.proj(input_batch) + corrupted_fiducial


def _make_tto_strategy(img_size: tuple[int, int] = (16, 16)) -> ConcreteTTOStrategy:
    """Build a TTO strategy with only the attrs ``_compute_losses_impl`` reads.

    Bypasses the DI training environment via ``__new__`` and installs the
    minimal attributes the method touches. ``generator_model`` is a base
    property returning ``self.env.generator`` (base.py:154/167), so a fake
    ``env`` exposing ``.generator`` and ``.device`` is installed.
    """
    from spectramr.infrastructure.physics.kinematic_forward import (
        KinematicForwardOperator,
    )
    from spectramr.infrastructure.physics.virtual_fiducial import (
        MotionTrajectory,
        VirtualFiducial,
    )

    strat = ConcreteTTOStrategy.__new__(ConcreteTTOStrategy)
    device = torch.device("cpu")
    # Plain device attribute (strategy is NOT an nn.Module).
    strat.device = device
    strat.config = types.SimpleNamespace(
        model=types.SimpleNamespace(model_domain="image", input_type="image"), adapters=None
    )
    strat.kinematic_op = KinematicForwardOperator(im_size=img_size).to(device)
    strat.fiducial = VirtualFiducial(
        im_size=img_size, grid_spacing=4, sigma=2.0, learnable=False
    ).to(device)
    strat.motion_traj = MotionTrajectory(
        num_readout_lines=img_size[0], init_mode="zero"
    ).to(device)
    # Make θ̂ non-zero so the corrupted fiducial differs from the clean one and
    # gradients are non-degenerate.
    with torch.no_grad():
        strat.motion_traj.theta.add_(0.05)
    gen = _IdentityBridgeGenerator().to(device)
    # generator_model is a read-only base property reading env.generator.
    strat.env = type("_Env", (), {"generator": gen, "device": device})()
    strat._lambda_dc = 1.0
    strat._lambda_tv = 0.1
    strat._tto_lr, strat._tto_steps = 1e-2, 3
    strat._max_translation, strat._max_rotation = 5.0, 0.05
    strat._scan_key_now = None
    strat.loop_state = LoopState()
    return strat


def _scan(subject: str, slice_index: int, n: int = 1):
    """The production TrainingBatch a loader that exposes subject_id / slice_index delivers."""
    from spectramr.data.batch_types import BatchAdapter

    x = torch.zeros(n, 2, 16, 16)
    return BatchAdapter.from_dict(
        {"input": x, "target": x, "subject_id": [subject] * n, "slice_index": torch.full((n,), slice_index)}
    )


def _make_kspace_input(img_size: tuple[int, int] = (16, 16)) -> torch.Tensor:
    """Real-valued [B, 2, H, W] interleaved real/imag k-space-shaped input."""
    torch.manual_seed(0)
    return torch.randn(1, 2, img_size[0], img_size[1])


def test_train_loss_dict_excludes_item_backed_motion_diagnostics() -> None:
    """Regression (perf): hot-path dict must drop ``.item()``-backed keys.

    Pre-fix code returned ``max_translation`` and ``max_rotation_deg`` (each
    built from a ``.item()`` property → D2H GPU host-sync) every gen step. This
    test FAILS on the pre-fix code and PASSES after their removal.
    """
    strat = _make_tto_strategy()
    inp = _make_kspace_input()

    losses = strat._compute_losses_impl(inp, inp, epoch=0, batch=_scan('a', 0))

    assert "max_translation" not in losses, (
        "max_translation must not be emitted from the per-step train loss dict "
        "(it is .item()-backed → GPU host-sync in the hot loop)."
    )
    assert "max_rotation_deg" not in losses, (
        "max_rotation_deg must not be emitted from the per-step train loss dict "
        "(it is .item()-backed → GPU host-sync in the hot loop)."
    )
    # The hot-path-safe keys remain.
    assert set(losses) == {"g_total_loss", "loss_dc", "loss_tv"}
    # Detached diagnostics must not carry grad.
    assert not losses["loss_dc"].requires_grad
    assert not losses["loss_tv"].requires_grad


def test_g_total_loss_is_grad_connected_to_motion_trajectory() -> None:
    """Regression (grad path): θ̂ must receive gradient from the total loss.

    Verifies the bridge forward is NOT wrapped in ``torch.no_grad()`` (the dead
    block that was removed) — grads flow θ̂ → fiducial → bridge, keeping
    ``g_total_loss`` grad-connected to ``motion_traj.theta``. FAILS on a
    ``no_grad``-wrapped forward (gradient would be ``None`` / zero).
    """
    strat = _make_tto_strategy()
    inp = _make_kspace_input()

    losses = strat._compute_losses_impl(inp, inp, epoch=0, batch=_scan('a', 0))
    g_total = losses["g_total_loss"]
    assert g_total.requires_grad, "g_total_loss must be grad-connected (trainable)."

    theta = strat.motion_traj.theta
    assert theta.requires_grad
    g_total.backward()
    assert theta.grad is not None, "motion_traj.theta received no gradient."
    assert torch.isfinite(theta.grad).all()
    assert theta.grad.abs().sum().item() > 0.0, (
        "θ̂ gradient is exactly zero — the forward path is detached from the "
        "trajectory (regression: torch.no_grad() around the bridge forward)."
    )


def test_validation_step_still_reports_motion_diagnostics() -> None:
    """The motion diagnostics moved entirely to ``validation_step``.

    Ensures the diagnostics were not lost — they are still reported outside the
    hot loop, keyed ``max_translation_px`` / ``max_rotation_deg``.
    """
    strat = _make_tto_strategy()
    # validation_step uses self._to_device; provide a passthrough.
    inp = _make_kspace_input()

    metrics = strat.validation_step(inp, inp)

    assert "max_translation_px" in metrics
    assert "max_rotation_deg" in metrics
    assert "val_psnr" in metrics
    assert metrics["max_translation_px"] >= 0.0
    assert metrics["max_rotation_deg"] == pytest.approx(
        strat.motion_traj.max_rotation * 180 / math.pi, rel=1e-5
    )


def test_val_psnr_is_scored_in_image_space(monkeypatch) -> None:
    """Per-sample image PSNR at the measured peak; the k-space score of the same pair differs."""
    strat = _make_tto_strategy()
    torch.manual_seed(3)
    measured = torch.randn(1, 1, 16, 16, dtype=torch.complex64) * 40.0
    predicted = measured + 5.0 * torch.randn(1, 1, 16, 16, dtype=torch.complex64)
    monkeypatch.setattr(strat, "_fit_scan_trajectory", lambda x: None)
    monkeypatch.setattr(strat, "_forward_kspace", lambda x: (x, predicted, measured))

    value = strat.validation_step(_make_kspace_input(), _make_kspace_input())["val_psnr"]

    image, reference = ifft2c(predicted).abs(), ifft2c(measured).abs()
    mse = (image - reference).pow(2).mean()
    expected = 10.0 * torch.log10(reference.max() ** 2 / mse)
    k_space = shared_metric("psnr", "cpu")(predicted, measured, domain="kspace")
    assert value == pytest.approx(float(expected), abs=1e-4)
    assert abs(value - float(k_space)) > 0.5


def test_trajectory_resets_when_the_scan_changes_and_survives_within_a_scan() -> None:
    strat = _make_tto_strategy()
    inp = _make_kspace_input()
    strat._compute_losses_impl(inp, inp, epoch=0, batch=_scan("a", 0))
    assert strat.motion_traj.theta.abs().sum() == 0  # the 0.05 offset is another scan's motion
    with torch.no_grad():
        strat.motion_traj.theta.add_(0.02)
    strat._compute_losses_impl(inp, inp, epoch=1, batch=_scan("a", 0))
    assert strat.motion_traj.theta.abs().sum() > 0  # same scan: kept
    strat._compute_losses_impl(inp, inp, epoch=2, batch=_scan("a", 1))
    assert strat.motion_traj.theta.abs().sum() == 0  # next slice: fresh


def test_batch_without_scan_identity_or_with_several_scans_raises() -> None:
    from spectramr.data.batch_types import BatchAdapter

    strat = _make_tto_strategy()
    inp = _make_kspace_input()
    anonymous = BatchAdapter.from_dict({"input": inp, "target": inp})
    with pytest.raises(ValueError, match="subject_id"):
        strat._compute_losses_impl(inp, inp, epoch=0, batch=anonymous)
    two = BatchAdapter.from_dict(
        {"input": inp.repeat(2, 1, 1, 1), "target": inp.repeat(2, 1, 1, 1), "subject_id": ["a", "b"]}
    )
    with pytest.raises(ValueError, match="one scan per batch"):
        strat._compute_losses_impl(inp.repeat(2, 1, 1, 1), inp, epoch=0, batch=two)


def test_declared_bounds_clamp_the_trajectory() -> None:
    strat = _make_tto_strategy()
    strat._max_translation, strat._max_rotation = 0.01, 0.02
    theta = strat._bounded_theta(1)
    assert theta[:, :2].abs().max() <= 0.01 + 1e-7
    assert theta[:, 2].abs().max() <= 0.02 + 1e-7


def test_validation_fits_a_fresh_trajectory_and_leaves_the_trained_one_alone() -> None:
    strat = _make_tto_strategy()
    before = strat.motion_traj.theta.detach().clone()
    strat.validation_step(_make_kspace_input(), _make_kspace_input())
    assert torch.equal(strat.motion_traj.theta, before)


def test_setup_refuses_a_missing_tto_block_and_the_arm_declares_the_schema_defaults() -> None:
    from pathlib import Path

    from spectramr.config.schemas.training.tto import TTOConfig
    from spectramr.config.settings import TrainingSettings

    strat = ConcreteTTOStrategy.__new__(ConcreteTTOStrategy)
    strat.config = types.SimpleNamespace(training=types.SimpleNamespace(tto=None))
    with pytest.raises(ValueError, match=r"training\.tto"):
        strat._setup_strategy_specific_components()
    arm = Path(__file__).resolve().parents[5] / "experiments/inprogress/vf/experiment_vf_tto_v2.yaml"
    assert TrainingSettings.from_yaml(str(arm)).training.tto == TTOConfig()


def test_dc_loss_vanishes_for_the_true_image_and_the_true_motion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The measurement is ortho k-space, so H_theta(x) must be upright and at that scale."""
    from spectramr.infrastructure.physics.fft_ops import fft2c

    strat = _make_tto_strategy()
    image = torch.randn(1, 1, 16, 16, dtype=torch.complex64)
    pred = torch.cat([image.real, image.imag], dim=1)
    monkeypatch.setattr(strat.env, "generator", lambda x, corrupted_fiducial: pred)
    with torch.no_grad():
        strat.motion_traj.theta.zero_()
        strat.motion_traj.theta[:, 0] = 2.0  # two columns to the right on every line
    y = fft2c(torch.roll(image, 2, dims=-1))
    losses = strat._tto_losses(torch.cat([y.real, y.imag], dim=1))
    assert float(losses["loss_dc"]) < 1e-2
    with torch.no_grad():
        strat.motion_traj.theta.zero_()
    assert float(strat._tto_losses(torch.cat([y.real, y.imag], dim=1))["loss_dc"]) > 0.5


def test_the_frozen_prior_reads_the_corrupted_image_not_its_kspace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from spectramr.infrastructure.physics.fft_ops import fft2c

    strat, seen = _make_tto_strategy(), []

    def record(x, corrupted_fiducial):
        seen.append(x)
        return x

    monkeypatch.setattr(strat.env, "generator", record)
    image = torch.randn(1, 1, 16, 16, dtype=torch.complex64)
    y = fft2c(image)
    strat._tto_losses(torch.cat([y.real, y.imag], dim=1))
    assert torch.allclose(seen[0], torch.cat([image.real, image.imag], dim=1), atol=1e-5)
