"""E2E-VarNet in the image-domain seat of the cold-diffusion bridge (4 coils, 32 x 32, CPU)."""

from __future__ import annotations

import copy

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from spectramr.infrastructure.physics.fft_ops import sense_adjoint, sense_forward
from spectramr.infrastructure.physics.multicoil_ei_operator import MulticoilEIOperator
from spectramr.models.generators import e2e_varnet_backbone
from spectramr.models.generators.backbone_builders import BackboneBuildContext, build_backbone
from spectramr.models.generators.e2e_varnet_backbone import (
    E2EVarNetBackbone,
    complex_coil_maps,
    soft_dc_term,
)

B, C, H = 2, 4, 32


class _SameDevice(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        flat = torch.utils._pytree.tree_leaves((args, kwargs or {}))
        devices = {t.device for t in flat if isinstance(t, torch.Tensor) and t.dim() > 0}
        assert len(devices) <= 1, f"{func} mixes devices {devices}"
        return func(*args, **(kwargs or {}))


def _maps(seed: int = 0) -> torch.Tensor:
    torch.manual_seed(seed)
    maps = torch.randn(B, C, H, H, dtype=torch.complex64)
    return maps / maps.abs().pow(2).sum(1, keepdim=True).sqrt()


def _line_mask() -> torch.Tensor:
    mask = torch.zeros(B, 1, H, H)
    mask[..., 13:19] = 1
    mask[..., [2, 7, 11, 25, 29]] = 1
    return mask


def _net(sens_maps: str = "estimated", cascades: int = 2) -> E2EVarNetBackbone:
    estimated = sens_maps == "estimated"
    return E2EVarNetBackbone(
        2 * C,
        num_cascades=cascades,
        chans=2,
        pools=2,
        sens_maps=sens_maps,
        sens_chans=2 if estimated else None,
        sens_pools=1 if estimated else None,
    )


def test_sense_operators_are_adjoint() -> None:
    torch.manual_seed(1)
    maps = _maps()
    x = torch.randn(B, 1, H, H, dtype=torch.complex64)
    k = torch.randn(B, C, H, H, dtype=torch.complex64)
    lhs = torch.vdot(sense_forward(x, maps).flatten(), k.flatten())
    rhs = torch.vdot(x.flatten(), sense_adjoint(k, maps).flatten())
    torch.testing.assert_close(lhs, rhs, rtol=1e-5, atol=1e-4)


def test_soft_dc_is_zero_off_the_acquired_bins() -> None:
    torch.manual_seed(2)
    plane = _line_mask()
    k0 = torch.randn(B, C, H, H, dtype=torch.complex64) * plane
    noisy = k0 + (1 - plane) * torch.randn(B, C, H, H, dtype=torch.complex64)
    term = soft_dc_term(noisy, k0, plane, torch.tensor([0.7]))
    assert torch.equal(term, torch.zeros_like(term))


def test_normalised_maps_give_a_normal_operator_of_norm_at_most_one() -> None:
    """Both methods assume unit coil-RSS; maps scaled per pixel and zero in a band get it."""
    torch.manual_seed(5)
    raw = _maps() * (0.1 + 3 * torch.rand(B, 1, H, H))
    raw[..., :4, :] = 0
    maps = complex_coil_maps(raw, C, backbone="e2e_varnet")
    power = maps.abs().pow(2).sum(1)
    torch.testing.assert_close(power[..., 4:, :], torch.ones_like(power[..., 4:, :]))
    assert torch.equal(power[..., :4, :], torch.zeros_like(power[..., :4, :]))
    assert bool((_normal_gain(maps) <= 1 + 1e-5).all())
    assert bool((_normal_gain(raw) > 1.5).all()), "the planted maps should break the bound"


def _normal_gain(maps: torch.Tensor) -> torch.Tensor:
    """Power-iteration estimate of ``||A^H A||`` per sample for ``A = M F S``."""
    op = MulticoilEIOperator(maps, _line_mask(), where="test")
    torch.manual_seed(6)
    v = torch.randn(B, 1, H, H, dtype=torch.complex64)
    for _ in range(50):
        v = op.adjoint(op.forward(v))
        v = v / v.flatten(1).norm(dim=1).view(B, 1, 1, 1)
    return op.adjoint(op.forward(v)).flatten(1).norm(dim=1)


def test_estimated_maps_on_a_mask_with_no_acs_box_raise() -> None:
    yy, xx = torch.meshgrid(torch.arange(H), torch.arange(H), indexing="ij")
    disc = (
        (((yy - H // 2) ** 2 + (xx - H // 2) ** 2) <= 9).float()[None, None].expand(B, -1, -1, -1)
    )
    with pytest.raises(ValueError, match="e2e_varnet_sens_maps: provided"):
        _net()(torch.randn(B, 2 * C, H, H), mask=disc)


def test_the_acs_check_reads_the_host_once_in_train_and_every_time_in_eval(monkeypatch) -> None:
    calls: list[int] = []
    real = e2e_varnet_backbone.require_acs_box
    monkeypatch.setattr(
        e2e_varnet_backbone, "require_acs_box", lambda p: calls.append(1) or real(p)
    )
    net, x = _net().train(), torch.randn(B, 2 * C, H, H)
    with torch.no_grad():
        for _ in range(3):
            net(x, mask=_line_mask())
        assert len(calls) == 1
        net.eval()
        for _ in range(2):
            net(x, mask=_line_mask())
    assert len(calls) == 3


@pytest.mark.parametrize("sens_maps", ["estimated", "provided"])
def test_output_shape_dtype_and_gradients(sens_maps: str) -> None:
    torch.manual_seed(3)
    net = _net(sens_maps)
    x = torch.randn(B, 2 * C, H, H)
    smaps = _maps() if sens_maps == "provided" else None
    out = net(x, mask=_line_mask(), smaps=smaps)
    assert out.shape == (B, 2 * C, H, H) and out.dtype == torch.float32
    out.abs().sum().backward()
    assert all(cascade.eta.grad is not None for cascade in net.cascades)
    # The first cascade starts at k = k0, so its soft-DC term and eta gradient are zero (as in fastMRI).
    assert all(cascade.eta.grad.abs() > 0 for cascade in net.cascades[1:])
    if sens_maps == "estimated":
        assert all(p.grad is not None for p in net.sme.parameters())


def test_provided_builds_no_sensitivity_estimator() -> None:
    net = _net("provided")
    assert net.sme is None and net.reads_coil_maps
    assert not any(name.startswith("sme") for name, _ in net.named_parameters())
    assert not _net("estimated").reads_coil_maps


def test_provided_without_maps_raises() -> None:
    with pytest.raises(ValueError, match="no `smaps` reached"):
        _net("provided")(torch.randn(B, 2 * C, H, H), mask=_line_mask())


def test_estimated_with_maps_raises() -> None:
    with pytest.raises(ValueError, match="received `smaps`"):
        _net("estimated")(torch.randn(B, 2 * C, H, H), mask=_line_mask(), smaps=_maps())


def test_a_missing_mask_raises() -> None:
    with pytest.raises(ValueError, match="no `mask` reached"):
        _net()(torch.randn(B, 2 * C, H, H))


def test_maps_for_the_wrong_coil_count_name_both_counts() -> None:
    with pytest.raises(ValueError, match=r"3 coils .* 4 coils"):
        _net("provided")(torch.randn(B, 2 * C, H, H), mask=_line_mask(), smaps=_maps()[:, :3])


def test_an_unknown_prefixed_knob_raises_at_build() -> None:
    ctx = BackboneBuildContext(
        in_channels=2 * C,
        out_channels=2 * C,
        features=(8,),
        img_size=(H, H),
        feature_domain="image",
    )
    with pytest.raises(ValueError, match="num_cascade"):
        build_backbone("e2e_varnet", ctx, {"num_cascade": 2})


def test_checkpointing_leaves_the_gradients_unchanged(monkeypatch) -> None:
    entered: list[int] = []
    real = e2e_varnet_backbone.checkpoint
    monkeypatch.setattr(
        e2e_varnet_backbone, "checkpoint", lambda *a, **k: entered.append(1) or real(*a, **k)
    )
    torch.manual_seed(4)
    net = _net("estimated").train()
    twin = copy.deepcopy(net)
    twin.set_grad_checkpointing(True)
    x = torch.randn(B, 2 * C, H, H)
    net(x, mask=_line_mask()).pow(2).sum().backward()
    assert entered == []
    twin(x, mask=_line_mask()).pow(2).sum().backward()
    assert len(entered) == len(twin.cascades) + 1
    for (name, p), q in zip(net.named_parameters(), twin.parameters(), strict=True):
        torch.testing.assert_close(p.grad, q.grad, rtol=1e-4, atol=1e-6, msg=name)


def test_provided_mode_checkpoints_once_per_cascade(monkeypatch) -> None:
    entered: list[int] = []
    real = e2e_varnet_backbone.checkpoint
    monkeypatch.setattr(
        e2e_varnet_backbone, "checkpoint", lambda *a, **k: entered.append(1) or real(*a, **k)
    )
    net = _net("provided", cascades=3).train()
    net.set_grad_checkpointing(True)
    net(torch.randn(B, 2 * C, H, H), mask=_line_mask(), smaps=_maps()).sum().backward()
    assert len(entered) == 3


@pytest.mark.parametrize("sens_maps", ["estimated", "provided"])
def test_every_op_runs_on_the_input_device(sens_maps: str) -> None:
    """A CPU tensor built inside forward breaks the first CUDA step; meta stands in for CUDA."""
    net = _net(sens_maps).to("meta")
    # Meta holds no values to check; this covers the sync-free steady state after the first forward.
    net._acs_checked = True
    meta = torch.device("meta")
    x = torch.empty(B, 2 * C, H, H, device=meta)
    mask = torch.empty(B, 1, H, H, device=meta)
    smaps = (
        torch.empty(B, C, H, H, dtype=torch.complex64, device=meta)
        if sens_maps == "provided"
        else None
    )
    with _SameDevice():
        out = net(x, mask=mask, smaps=smaps)
    assert out.device == meta and out.shape == (B, 2 * C, H, H)
