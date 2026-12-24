"""MoDL in the image-domain seat of the cold-diffusion bridge (4 coils, CPU, tiny)."""

from __future__ import annotations

import copy

import pytest
import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c
from spectramr.models.blocks.attention_domains import complex_to_interleaved
from spectramr.models.blocks.unrolled_denoisers import ModlResidualCNN
from spectramr.models.generators import modl_backbone
from spectramr.models.generators.backbone_builders import BackboneBuildContext, build_backbone
from spectramr.models.generators.modl_backbone import ModlBackbone
from tests.unit.models.generators._node_support import build_flat

B, C, H = 2, 4, 16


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


def _mask() -> torch.Tensor:
    mask = torch.zeros(B, 1, H, H)
    mask[..., ::2] = 1
    return mask


def _net(denoiser: nn.Module | None = None, **kw) -> ModlBackbone:
    args = {"num_unrolls": 2, "cg_iterations": 3, "lambda_init": 0.05, **kw}
    cnn = ModlResidualCNN(features=4, layers=3, momentum=0.1 / args["num_unrolls"])
    return ModlBackbone(2 * C, denoiser=denoiser or cnn, **args)


def _built(**kw) -> ModlBackbone:
    ctx = BackboneBuildContext(
        in_channels=2 * C,
        out_channels=2 * C,
        features=(8,),
        img_size=(H, H),
        feature_domain="image",
    )
    return build_flat("modl", (ctx, {"modl_features": 4, "modl_layers": 3, **kw}))


def test_identity_denoiser_recovers_a_consistent_sense_system() -> None:
    """With D = I and lambda -> 0, one unroll is the SENSE least-squares solve: S x_true back."""
    torch.manual_seed(1)
    maps = _maps()
    x_true = torch.randn(B, 1, H, H, dtype=torch.complex64)
    coils = complex_to_interleaved(maps * x_true)
    net = _net(nn.Identity(), num_unrolls=1, cg_iterations=50, lambda_init=1e-6)
    with torch.no_grad():
        out = net(coils, mask=_mask(), smaps=maps)
    assert ((out - coils).norm() / coils.norm()) < 1e-3
    # The zero-filled coil images are far off at R=2, so the solve did the work.
    zero_filled = complex_to_interleaved(ifft2c(fft2c(maps * x_true) * _mask()))
    assert ((zero_filled - coils).norm() / coils.norm()) > 0.3


def test_output_shape_dtype_and_gradients() -> None:
    torch.manual_seed(2)
    net = _net()
    out = net(torch.randn(B, 2 * C, H, H), mask=_mask(), smaps=_maps())
    assert out.shape == (B, 2 * C, H, H) and out.dtype == torch.float32
    out.abs().sum().backward()
    assert net.lam_raw.grad is not None and net.lam_raw.grad != 0
    assert all(p.grad is not None for p in net.denoiser.parameters())


@pytest.mark.parametrize("scale", [1e-3, 1.0, 1e3])
def test_at_construction_the_denoiser_is_the_identity(scale: float) -> None:
    """Zero last-BN gain: K unrolls with the real denoiser equal K with D = I, at any scale."""
    torch.manual_seed(8)
    net = _built(modl_num_unrolls=3, modl_cg_iterations=4)
    ident = _net(nn.Identity(), num_unrolls=3, cg_iterations=4)
    x, mask, maps = torch.randn(B, 2 * C, H, H) * scale, _mask(), _maps()
    with torch.no_grad():
        ref, out = ident(x, mask=mask, smaps=maps), net(x, mask=mask, smaps=maps)
    assert float((out - ref).norm() / ref.norm()) < 1e-5


def test_zero_initialised_gain_still_learns() -> None:
    """At step 0 only the last BN gain gets a gradient; one update on it opens the path."""
    torch.manual_seed(9)
    net = _built(modl_num_unrolls=2, modl_cg_iterations=3).train()
    first_conv, last_bn = net.denoiser.net[0], net.denoiser.net[-1]
    x, mask, maps = torch.randn(B, 2 * C, H, H), _mask(), _maps()
    net(x, mask=mask, smaps=maps).pow(2).sum().backward()
    assert first_conv.weight.grad is not None and last_bn.weight.grad.abs().sum() > 0
    with torch.no_grad():
        last_bn.weight -= 0.1 * last_bn.weight.grad
    net.zero_grad(set_to_none=True)
    net(x, mask=mask, smaps=maps).pow(2).sum().backward()
    assert first_conv.weight.grad.abs().sum() > 0


def test_one_forward_moves_the_bn_running_stats_like_one_update() -> None:
    """K unrolls share the denoiser, so momentum 0.1 / K: three updates ~ one at 0.1."""
    k = 3
    net = _built(modl_num_unrolls=k).train()
    bn = net.denoiser.net[1]
    assert bn.momentum == pytest.approx(0.1 / k)
    torch.manual_seed(10)
    maps = _maps()
    coils = complex_to_interleaved(maps * torch.randn(B, 1, H, H, dtype=torch.complex64))
    batch_means: list[torch.Tensor] = []
    bn.register_forward_hook(lambda m, a, o: batch_means.append(a[0].mean(dim=(0, 2, 3))))
    with torch.no_grad():
        net(coils, mask=torch.ones(B, 1, H, H), smaps=maps)
    assert len(batch_means) == k
    one_update = 0.1 * torch.stack(batch_means).mean(dim=0)
    torch.testing.assert_close(bn.running_mean, one_update, rtol=0.1, atol=1e-6)
    three_updates = (1 - 0.9**k) * torch.stack(batch_means).mean(dim=0)
    assert float((bn.running_mean - three_updates).norm()) > 0.5 * float(one_update.norm())


@pytest.mark.parametrize("drop", ["mask", "smaps"])
def test_a_missing_input_is_named(drop: str) -> None:
    kwargs = {"mask": _mask(), "smaps": _maps()}
    kwargs[drop] = None
    with pytest.raises(ValueError, match=f"no `{drop}` reached"):
        _net()(torch.randn(B, 2 * C, H, H), **kwargs)


def test_lambda_starts_at_the_declared_value() -> None:
    lam = torch.nn.functional.softplus(_net(lambda_init=0.05).lam_raw)
    torch.testing.assert_close(lam, torch.tensor(0.05))


def test_an_unknown_prefixed_knob_raises_at_build() -> None:
    ctx = BackboneBuildContext(
        in_channels=2 * C,
        out_channels=2 * C,
        features=(8,),
        img_size=(H, H),
        feature_domain="image",
    )
    with pytest.raises(ValueError, match="modl_unrolls"):
        build_backbone("modl", ctx, {"modl_unrolls": 2})


def test_checkpointing_leaves_the_gradients_unchanged(monkeypatch) -> None:
    """BatchNorm updates its running stats, so each pass runs on its own copy."""
    entered: list[int] = []
    real = modl_backbone.checkpoint
    monkeypatch.setattr(
        modl_backbone, "checkpoint", lambda *a, **k: entered.append(1) or real(*a, **k)
    )
    torch.manual_seed(3)
    net = _net().train()
    with torch.no_grad():
        net.denoiser.net[-1].weight.normal_()  # off the identity init, so the CNN shapes the grads
    twin = copy.deepcopy(net)
    twin.set_grad_checkpointing(True)
    x, mask, maps = torch.randn(B, 2 * C, H, H), _mask(), _maps()
    net(x, mask=mask, smaps=maps).pow(2).sum().backward()
    assert entered == []
    twin(x, mask=mask, smaps=maps).pow(2).sum().backward()
    assert len(entered) == twin.num_unrolls
    for (name, p), q in zip(net.named_parameters(), twin.parameters(), strict=True):
        torch.testing.assert_close(p.grad, q.grad, rtol=1e-4, atol=1e-6, msg=name)


def test_the_record_stamps_every_knob_and_the_deviations() -> None:
    record = _net().mechanism_record
    assert record["modl_features"] == 4 and record["modl_layers"] == 3
    assert record["cg"] == {"per_sample": True, "tol": None, "init": "z"}
    assert any("cg_init" in d for d in record["deviations"])
    assert record["denoiser_bn_momentum"] == pytest.approx(0.05)
    for needle in ("zero-initialised", "0.1/K", "softplus", "no early stop"):
        assert any(needle in d for d in record["deviations"]), needle
    assert "generator" not in record["dc"] and "sense_projection" not in record
    assert "pre-DC output already includes" in record["pre_dc"]


def test_every_op_runs_on_the_input_device() -> None:
    """Fails on a CPU tensor built inside forward, and on any CG ``tol`` sync (meta has no bool)."""
    net = _net().to("meta")
    meta = torch.device("meta")
    x = torch.empty(B, 2 * C, H, H, device=meta)
    mask = torch.empty(B, 1, H, H, device=meta)
    smaps = torch.empty(B, C, H, H, dtype=torch.complex64, device=meta)
    with _SameDevice():
        out = net(x, mask=mask, smaps=smaps)
    assert out.device == meta and out.shape == (B, 2 * C, H, H)
