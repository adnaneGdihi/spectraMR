r"""Unit tests for the LCAH acquisition hypernetwork encoder.

Targets ``spectramr.models.encoders.lcah_encoder``.

LCAH conditions a target encoder on the acquisition vector through a
hypernetwork, with both spectral-normalised so the extrapolation certificate
:math:`L(R)\lVert\boldsymbol\varphi-\boldsymbol\varphi^\ast\rVert` on the per-pixel
RMS drift holds for every image of RMS at most :math:`R`. The certificate is zero at a training acquisition (consistency) and
grows with distance.
"""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.unit


def _encoder(**kw):
    from spectramr.models.encoders.lcah_encoder import LCAHEncoder

    torch.manual_seed(0)
    return LCAHEncoder(
        in_channels=1, acq_dim=5, hidden_channels=8, out_channels=2, **kw
    ).eval()


def test_forward_consumes_acquisition_vector() -> None:
    enc = _encoder()
    x = torch.randn(2, 1, 8, 8)
    acq = torch.tensor([[80.0, 3000.0, 0.0, 90.0, 3.0], [60.0, 2000.0, 0.0, 90.0, 0.064]])
    out = enc(x, acquisition=acq)
    assert out.shape == (2, 2, 8, 8)


def test_certified_radius_zero_at_training_acquisition() -> None:
    enc = _encoder(use_spectral_norm=True)
    phi_train = torch.tensor([[80.0, 3000.0, 0.0, 90.0, 3.0], [60.0, 2000.0, 0.0, 90.0, 1.5]])
    r = enc.certified_radius(torch.tensor([80.0, 3000.0, 0.0, 90.0, 3.0]), phi_train, 1.0)
    assert float(r) == pytest.approx(0.0, abs=1e-5)


def test_certified_radius_positive_for_unseen_acquisition() -> None:
    enc = _encoder(use_spectral_norm=True)
    phi_train = torch.tensor([[80.0, 3000.0, 0.0, 90.0, 3.0]])
    r = enc.certified_radius(torch.tensor([80.0, 3000.0, 0.0, 90.0, 7.0]), phi_train, 1.0)
    assert float(r) > 0.0


@pytest.mark.parametrize("scale", [0.1, 1.0, 10.0])
def test_certified_radius_bounds_the_observed_drift(scale: float) -> None:
    """The drift grows with the input, and the radius for that input RMS stays above it."""
    enc = _encoder(use_spectral_norm=True)
    with torch.no_grad():
        for layer in (enc.target_pre, enc.target_post[1]):
            # Smooth kernels: their operator norm exceeds the norm of the reshaped kernel.
            layer.parametrizations.weight.original.fill_(1.0)
    enc.train()(torch.rand(1, 1, 8, 8), torch.rand(1, 5))  # refresh the power iteration
    enc.eval()
    phi_star = torch.rand(1, 5)
    x = scale * (1.0 + 0.1 * torch.randn(8, 1, 32, 32))
    rms = float(x.square().mean(dim=(1, 2, 3)).max().sqrt())
    with torch.no_grad():
        for _ in range(10):
            phi = phi_star + torch.randn(1, 5)
            drift = enc(x, phi.expand(8, -1)) - enc(x, phi_star.expand(8, -1))
            observed = drift.square().sum(dim=1).mean(dim=(1, 2)).sqrt().max()
            assert observed <= enc.certified_radius(phi[0], phi_star, rms)


def test_spectral_norm_bounds_hypernetwork_lipschitz() -> None:
    """With spectral norm on, the hypernetwork's Lipschitz product is finite/small."""
    from spectramr.models.blocks.spectral_lipschitz import spectral_norm_product

    enc = _encoder(use_spectral_norm=True)
    lip_h = spectral_norm_product(enc.hypernet)
    assert lip_h < 5.0  # each spectral-normed layer is ~1-Lipschitz


def test_model_is_registered() -> None:
    from spectramr.models.init_registry import populate_model_registry
    from spectramr.models.registry import MODEL_REGISTRY

    populate_model_registry()
    assert "lcah_encoder" in MODEL_REGISTRY


def test_hyper_layers_sets_the_hypernetwork_depth() -> None:
    from torch import nn

    for depth in (1, 2, 4):
        enc = _encoder(hyper_layers=depth)
        linears = [m for m in enc.hypernet.modules() if isinstance(m, nn.Linear)]
        assert len(linears) == depth == enc.hyper_layers
        assert enc(torch.rand(2, 1, 8, 8), torch.rand(2, 5)).shape == (2, 2, 8, 8)


def test_default_depth_keeps_the_two_layer_state_dict_keys() -> None:
    keys = [k for k in _encoder().state_dict() if k.startswith("hypernet.")]
    assert {k.split(".")[1] for k in keys} == {"0", "2"}
