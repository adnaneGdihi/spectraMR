"""VF k-space operator models — trajectory-estimate exposure.

``diff_trajectory_opt`` exposes its estimated (Cartesian per-readout-line)
trajectory deviation so a *matched* trajectory-scoring seam can read it. The
estimate is NOT comparable to a spiral acquisition trajectory (see exp_vf_35).
"""
from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c
from spectramr.models.generators.vf_kspace_operators import (
    DifferentiableTrajectoryOptimizer,
    KSpacePhaseRampConjugator,
    MarkerGRAPPAConvolution,
    MTFDeApodizationOperator,
)


def test_diff_trajectory_opt_exposes_last_trajectory_estimate():
    m = DifferentiableTrajectoryOptimizer(in_channels=2, out_channels=2)
    x = torch.randn(1, 2, 32, 32)  # real-stacked complex
    out = m(x)
    assert out.shape == x.shape  # corrected image, same shape
    est = getattr(m, "last_trajectory_estimate", None)
    assert est is not None
    # [B, 2, H] per-readout-line (kx, ky) deviation — Cartesian, not spiral coords
    assert est.shape[0] == 1 and est.shape[1] == 2
    assert torch.isfinite(est).all()


def test_phase_ramp_translates_the_image():
    """The conjugate ramp multiplies k-space, so a unit shift estimate moves the image one pixel."""
    m = KSpacePhaseRampConjugator().eval()
    torch.nn.init.zeros_(m.shift_head[-1].weight)  # ty: ignore[invalid-argument-type]
    m.shift_head[-1].bias.data = torch.tensor([1.0, 0.0])
    m.gate.data.fill_(50.0)
    x = torch.randn(1, 2, 32, 32)
    x = fft2c(torch.complex(x[:, :1], x[:, 1:]))
    x[..., 0, :] = 0  # the Nyquist row has no shifted counterpart of its own
    image = ifft2c(x)
    out = m(torch.cat([image.real, image.imag], dim=1))
    assert torch.allclose(torch.complex(out[:, :1], out[:, 1:]), image.roll(-1, dims=-2), atol=1e-4)


@pytest.mark.parametrize("cls", [MTFDeApodizationOperator, MarkerGRAPPAConvolution])
def test_operators_condition_on_kspace_and_return_the_image_at_init(cls):
    m, seen = cls().eval(), []
    first = m.mtf_block1.conv if cls is MTFDeApodizationOperator else m.grappa_k1
    first.register_forward_pre_hook(lambda _m, a: seen.append(torch.complex(*a)))
    x = torch.randn(1, 2, 16, 16)
    assert torch.allclose(m(x), x, atol=1e-5)
    assert torch.allclose(seen[0], fft2c(torch.complex(x[:, :1], x[:, 1:])), atol=1e-5)


def test_mtf_equaliser_reaches_the_output_and_starts_at_the_declared_lambda():
    """The equalised spectrum is the output, so the envelope trains from the first step."""
    torch.manual_seed(0)
    m = MTFDeApodizationOperator(lambda_noise=0.01)
    lam = torch.nn.functional.softplus(m.lambda_noise)
    assert lam.item() == pytest.approx(0.01, rel=1e-4)
    x = torch.randn(1, 2, 16, 16)
    m(x).square().mean().backward()
    assert m.mtf_head.bias_real.grad.abs().sum() > 0  # ty: ignore[missing-union-attribute]
    # A uniform envelope H = 1/2 is boosted, with the refinement still untrained.
    with torch.no_grad():
        m.mtf_head.bias_real.fill_(-0.5)
        gain = 1.0 + 0.5 * ((1.0 + lam) * 0.5 / (0.25 + lam) - 1.0)
        assert torch.allclose(m.eval()(x), gain * x, atol=1e-4)


@pytest.mark.parametrize("lam", [0.0, -0.1])
def test_mtf_refuses_a_non_positive_lambda(lam):
    with pytest.raises(ValueError, match="lambda_noise"):
        MTFDeApodizationOperator(lambda_noise=lam)
