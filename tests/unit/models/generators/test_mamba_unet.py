"""Linearization wiring for ``MambaUNet`` / ``MambaLayer2D``.

The SSM core processes a 1-D sequence, so a 2-D→1-D *linearization* (scan order)
is intrinsic to the model. ``linearization_mode`` flows config →
``mamba_config`` (whitelisted in ``MambaUNet._VALID_MAMBA_KEYS``) →
``MambaLayer2D`` → ``_MODE_GENERATORS`` dispatch. These tests pin that the knob
is wired through to every SSM layer, that the round-trip permutation is exact,
that an unknown mode RAISES (no silent fallback, pitfall #9), and that the
``raster`` / ``hilbert_2d_rect`` modes are resolution-agnostic while strict
``hilbert_2d`` correctly rejects non-square / non-power-of-2 feature maps.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from spectramr.infrastructure.physics.fft_ops import ifft2c  # noqa: E402
from spectramr.infrastructure.physics.solver_layer import (  # noqa: E402
    MuSpec,
    solver_layer,
)
from spectramr.models.generators.mamba_unet import (  # noqa: E402  (after importorskip)
    MambaLayer2D,
    MambaReconstruction,
    MambaUNet,
)
from tests.utils.optional_backends import requires_cuda_for_mamba  # noqa: E402

_FEATURES = [32, 64, 128, 256]


def _build(mode: str) -> MambaUNet:
    return MambaUNet(
        in_channels=1,
        out_channels=1,
        features=_FEATURES,
        mamba_config={"d_state": 16, "d_conv": 4, "expand": 2,
                      "linearization_mode": mode},
    )


def test_linearization_mode_wired_to_every_ssm_layer() -> None:
    model = _build("raster")
    layers = [m for m in model.modules() if isinstance(m, MambaLayer2D)]
    assert layers, "expected MambaLayer2D blocks in the model tree"
    assert {layer.linearization_mode for layer in layers} == {"raster"}


@requires_cuda_for_mamba
@pytest.mark.parametrize("mode", ["raster", "hilbert_2d_rect"])
def test_resolution_agnostic_modes_round_trip_non_pow2(mode: str) -> None:
    # 130x114 → bottleneck 65x57 (non-square, non-pow2): the variable full-slice
    # / native-geometry sizes the direct_ulf_to_hf_sr arm runs on.
    x = torch.randn(1, 1, 130, 114)
    with torch.no_grad():
        y = _build(mode)(x)
    assert y.shape == x.shape  # exact 2D shape preserved (scan + un-scan inverse)


def test_strict_hilbert_rejects_non_pow2() -> None:
    # The strict square-pow2 curve must FAIL LOUD on an incompatible size rather
    # than silently degrade — this is why the SR arm uses raster/hilbert_2d_rect.
    with pytest.raises(ValueError, match="square power-of-2"):
        _build("hilbert_2d")(torch.randn(1, 1, 130, 114))


def test_unknown_linearization_mode_raises() -> None:
    # Pitfall #9: an unknown scan order must raise, never fall back to raster.
    with pytest.raises(ValueError, match="Unknown linearization mode"):
        _build("not_a_real_curve")(torch.randn(1, 1, 32, 32))


def test_run_block_checkpointing_matches_plain_grads() -> None:
    """The checkpointed stage path yields the same output and gradient as the plain one."""

    class _Stage(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = torch.nn.Linear(4, 4)

        def forward(self, x, emb=None, ssm_override=None):
            return self.lin(x).tanh()

    model = _build("raster")
    model.train()
    stage = _Stage()
    x = torch.randn(3, 4, requires_grad=True)

    y_ref = model._run_block(stage, x, None, None)
    y_ref.sum().backward()
    g_ref = x.grad.clone()

    x.grad = None
    model.set_grad_checkpointing(True)
    y = model._run_block(stage, x, None, None)
    y.sum().backward()

    assert torch.allclose(y, y_ref, atol=1e-6)
    assert torch.allclose(x.grad, g_ref, atol=1e-6)


def _tiny_conditioned(monkeypatch: pytest.MonkeyPatch, contrast_emb_dim: int | None) -> MambaUNet:
    # The Gated-Conv fallback stands in for the CUDA SSM kernel; only the conditioning is under test.
    monkeypatch.setenv("SPECTRAMR_ALLOW_MAMBA_FALLBACK", "1")
    torch.manual_seed(0)
    return MambaUNet(
        in_channels=2,
        out_channels=2,
        features=[8, 16],
        mamba_config={"d_state": 4, "d_conv": 2, "expand": 2, "linearization_mode": "raster"},
        time_embedding_dim=16,
        contrast_emb_dim=contrast_emb_dim,
    ).eval()


@requires_cuda_for_mamba
def test_the_contrast_embedding_reaches_the_output(monkeypatch: pytest.MonkeyPatch) -> None:
    """PLANTED: MambaUNet dropped ``contrast_emb`` in **kwargs, so |d out / d contrast| was 0."""
    model = _tiny_conditioned(monkeypatch, contrast_emb_dim=12)
    x, t = torch.randn(2, 2, 16, 16), torch.tensor([3, 3])
    contrast = torch.randn(2, 12)
    with torch.no_grad():
        plain = model(x, timesteps=t)
        one = model(x, timesteps=t, contrast_emb=contrast)
        other = model(x, timesteps=t, contrast_emb=2 * contrast)
    assert (plain - one).abs().max() > 1e-4
    assert (one - other).abs().max() > 1e-4


def test_a_contrast_embedding_of_the_wrong_width_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _tiny_conditioned(monkeypatch, contrast_emb_dim=12)
    with pytest.raises(ValueError, match="contrast_emb width 5"):
        model(torch.randn(2, 2, 16, 16), timesteps=torch.tensor([3, 3]), contrast_emb=torch.randn(2, 5))


def test_mamba_wrappers_name_every_key_they_forward_to_mamba_unet() -> None:
    """The wrappers declare MambaUNet's own keys instead of forwarding a ``**kwargs`` bag."""
    import inspect

    from spectramr.models.generators.hyper_mamba_unet import HyperMambaUNet
    from spectramr.models.generators.mamba_unet import MambaReconstruction, MambaUNet_v2

    inner = inspect.signature(MambaUNet.__init__).parameters
    keys = ("spatial_dims", "use_complex_conv", "time_embedding_dim", "contrast_emb_dim")
    for cls in (HyperMambaUNet, MambaReconstruction, MambaUNet_v2):
        params = inspect.signature(cls.__init__).parameters
        assert all(p.kind is not p.VAR_KEYWORD for p in params.values()), cls.__name__
        assert set(keys) <= set(params), cls.__name__
        for key in keys:
            if cls is HyperMambaUNet and key == "time_embedding_dim":
                continue  # the wrapper's own default (256), set before the bag change
            assert params[key].default == inner[key].default, (cls.__name__, key)


@pytest.mark.parametrize("dim", [8, 16, 33, 64, 128])
def test_timestep_embedding_bit_identical_to_pre_shared_ladder(dim):
    import torch

    from spectramr.models.generators.mamba_unet import MambaUNet
    half = dim // 2
    t = torch.linspace(0.0, 999.0, 5)
    freqs = torch.exp(torch.arange(half) * -(torch.log(torch.tensor(10000.0)) / (half - 1)))
    args = t[:, None] * freqs[None, :]
    want = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    got = MambaUNet._get_sinusoidal_embedding(None, t, dim)
    assert torch.equal(got[:, : 2 * half], want)


def test_a_solver_layer_is_the_dc_step_of_mamba_reconstruction() -> None:
    """The backbone is replaced by zero, so the network is the solver from the zero-filled image."""
    layer = solver_layer("cg_sense", params={"max_iter": 50}, mu=MuSpec(0.1))
    config = {"features": _FEATURES, "num_cascades": 2}
    model = MambaReconstruction(**config, data_consistency=layer)
    assert set(model.state_dict()) == set(MambaReconstruction(**config).state_dict())  # ty: ignore[invalid-argument-type]
    model.mamba_backbone = torch.nn.Module()
    model.mamba_backbone.forward = torch.zeros_like
    mask = (torch.arange(32) % 2 == 0).float().expand(1, 1, 32, 32)
    kspace = torch.randn(1, 1, 32, 32, dtype=torch.complex64) * mask
    # One coil: the zero-filled image already minimises both terms at every stage.
    out = model(torch.view_as_real(kspace[:, 0]).movedim(-1, 1), mask)
    torch.testing.assert_close(
        torch.complex(out[:, 0], out[:, 1]), ifft2c(kspace)[:, 0], atol=1e-5, rtol=1e-5
    )
