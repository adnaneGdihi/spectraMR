"""SPEC-LIFECYCLE-001 Q2/Q3/Q4: fake-quant primitives (prototype, strict xfail)."""

from typing import ClassVar

import pytest
import torch
from torch import nn

from spectramr.models.quantization import fake_quant as fq
from spectramr.models.quantization.types import LayerQuantRule, PhysicsModuleQuantError, QuantSpec


def test_constructors_hold_scale_and_axis_without_running_forward() -> None:
    w = fq.WeightFakeQuant(torch.ones(4), axis=0)
    a = fq.ActFakeQuant(torch.tensor(0.1))
    assert w.axis == 0 and w.bits == 8 and a.scale.item() == pytest.approx(0.1)


def test_ste_gradient_equals_mask_times_upstream() -> None:
    x = torch.tensor([0.05, 1.0, 20.0, -20.0], requires_grad=True)  # scale 0.1 -> clip at +-12.8
    upstream = torch.tensor([1.0, 2.0, 3.0, 4.0])
    fq.ActFakeQuant(torch.tensor(0.1))(x).backward(upstream)
    assert torch.equal(x.grad, torch.tensor([1.0, 2.0, 0.0, 0.0]))


def _spec() -> QuantSpec:
    return QuantSpec(method="int8_weight", layers={"0": LayerQuantRule(0)}, unquantized={})


def test_strip_restores_state_dict_keys_so_exact_matching_still_works() -> None:
    model = nn.Sequential(nn.Conv2d(1, 4, 3))
    keys = list(model.state_dict())
    fq.apply_quant_spec(model, _spec(), {"weight_scales": {"0": torch.ones(4)}, "act_scales": {}})
    fq.strip(model)
    assert list(model.state_dict()) == keys
    model.load_state_dict(nn.Sequential(nn.Conv2d(1, 4, 3)).state_dict(), strict=True)


class _Dc(nn.Module):
    IS_PHYSICS_MODULE: ClassVar[bool] = True

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(1, 1, 1)


def test_a_fake_quant_attached_to_a_dc_layer_is_refused() -> None:
    model = nn.ModuleDict({"dc": _Dc()})
    spec = QuantSpec(method="int8_weight", layers={"dc.conv": LayerQuantRule(0)}, unquantized={})
    with pytest.raises(PhysicsModuleQuantError):
        fq.apply_quant_spec(
            model, spec, {"weight_scales": {"dc.conv": torch.ones(1)}, "act_scales": {}}
        )


def test_per_channel_scales_follow_the_axis_and_weights_land_on_the_grid() -> None:
    w = torch.randn(4, 3, 3, 3) * torch.tensor([1.0, 2.0, 4.0, 8.0]).view(4, 1, 1, 1)
    s = fq.weight_scales(w, axis=0)
    assert s.shape == (4,) and torch.allclose(s, w.abs().amax(dim=(1, 2, 3)) / 127)
    q = fq.WeightFakeQuant(s, axis=0)(w)
    assert (q - w).abs().max() <= s.max() / 2 + 1e-6
    assert torch.allclose(q / s.view(4, 1, 1, 1), (q / s.view(4, 1, 1, 1)).round(), atol=1e-4)
    ct = torch.randn(3, 5, 2, 2)  # ConvTranspose: output channel is dim 1
    assert fq.weight_scales(ct, axis=1).shape == (5,)


def _psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    return (10 * torch.log10(b.abs().max() ** 2 / (a - b).pow(2).mean())).item()


def test_int8_qat_stays_within_half_a_db_of_fp32_on_synthetic_data() -> None:
    """Numeric tolerance only. The 'INT8 within 0.5 dB on 2 sites' claim needs real data: NOT shown."""
    from spectramr.models.quantization import rules
    from spectramr.models.quantization.calibrate import collect_ranges

    torch.manual_seed(0)
    teacher = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.Conv2d(8, 1, 3, padding=1))
    xs = [torch.rand(8, 1, 16, 16) for _ in range(12)]
    with torch.no_grad():
        ys = [teacher(x) for x in xs]
    model = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.Conv2d(8, 1, 3, padding=1))
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    for step in range(150):
        i = step % 10
        opt.zero_grad(set_to_none=True)
        nn.functional.mse_loss(model(xs[i]), ys[i]).backward()
        opt.step()
    x_val, y_val = xs[11], ys[11]
    fp32 = _psnr(model(x_val).detach(), y_val)

    res = rules.resolve_rules(model)
    table = collect_ranges(model, xs[:10], res.rules, batches=10)
    spec = QuantSpec(method="int8_static", layers=res.rules, unquantized=res.unquantized)
    fq.apply_quant_spec(model, spec, fq.ops_entry_from(model, res.rules, table))
    ptq = _psnr(model(x_val).detach(), y_val)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for step in range(40):  # QAT: the STE passes the gradient through round()
        i = step % 10
        opt.zero_grad(set_to_none=True)
        nn.functional.mse_loss(model(xs[i]), ys[i]).backward()
        opt.step()
    qat = _psnr(model(x_val).detach(), y_val)
    print(f"PSNR fp32={fp32:.2f} ptq={ptq:.2f} qat={qat:.2f}")
    assert abs(fp32 - ptq) < 0.5 and fp32 - qat < 0.5  # QAT may only gain: it keeps training
    fq.strip(model)
    assert not any("parametrizations" in k for k in model.state_dict())
