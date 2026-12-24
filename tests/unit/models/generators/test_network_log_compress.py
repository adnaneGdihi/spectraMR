"""``network_log_compress``: linear k-space outside the backbone, log1p magnitudes inside."""

from __future__ import annotations

import pytest
import torch

from spectramr.models.generators.kspace_cold_diffusion.kwarg_refusals.refusals import (
    backbone_kwargs_defects,
)
from spectramr.models.generators.kspace_cold_diffusion_generator import KSpaceColdDiffusionGenerator


def _generator(**extra):
    kwargs = {
        "in_channels": 2,
        "out_channels": 2,
        "base_channels": 8,
        "num_layers": 2,
        "attention_type": "none",
        "backbone": {"type": "complex_unet"},
        "force_pure_kspace": True,
        "condition_with_smaps": False,
        "timesteps": 8,
        "dc_method": "none",
        "reverse_dc": "unconstrained",
        "reverse_sampling_mode": "replace_freeze_dc",
        "kspace_log_scaled": False,
        **extra,
    }
    torch.manual_seed(0)
    return KSpaceColdDiffusionGenerator(**kwargs).eval()


def _modulus(x: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(x[:, 0] ** 2 + x[:, 1] ** 2)


def _run(gen, x):
    seen: dict[str, torch.Tensor] = {}
    inner = gen.backbone.backbone
    handle = inner.register_forward_hook(
        lambda _m, args, out: seen.update(inp=args[0].detach(), out=out.detach())
    )
    try:
        with torch.no_grad():
            y = gen(x, timesteps=torch.tensor([3]), mask=torch.ones(1, 1, 16, 16))
    finally:
        handle.remove()
    return (y[0] if isinstance(y, tuple) else y), seen


def test_the_backbone_reads_log1p_coils_and_its_output_is_expanded() -> None:
    x = 5.0 * torch.randn(1, 2, 16, 16)
    out, seen = _run(_generator(network_log_compress=True), x)
    torch.testing.assert_close(
        _modulus(seen["inp"]), torch.log1p(_modulus(x)), atol=1e-5, rtol=1e-4
    )
    torch.testing.assert_close(
        _modulus(out), torch.expm1(_modulus(seen["out"])), atol=1e-5, rtol=1e-4
    )


def test_without_the_knob_the_backbone_reads_the_field_as_given() -> None:
    x = 5.0 * torch.randn(1, 2, 16, 16)
    out, seen = _run(_generator(), x)
    torch.testing.assert_close(seen["inp"][:, :2], x)
    torch.testing.assert_close(out, seen["out"][:, :2])


def test_compressed_data_refuses_a_second_compression() -> None:
    with pytest.raises(ValueError, match="network_log_compress needs linear k-space"):
        _generator(network_log_compress=True, kspace_log_scaled=True)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"network_log_compress": True, "force_pure_kspace": False}, "force_pure_kspace"),
        ({"network_log_compress": True, "backbone": {"type": "dit"}}, "complex_unet"),
        ({"network_log_compress": "yes"}, "must be a boolean"),
    ],
)
def test_a_misdeclared_knob_is_a_defect_the_audit_reads(kwargs, match) -> None:
    base = {"backbone": {"type": "complex_unet"}, "force_pure_kspace": True}
    defects = backbone_kwargs_defects({**base, **kwargs})
    assert any(match in d for d in defects), defects


@pytest.mark.parametrize("value", ["yes", 1, None])
def test_a_non_boolean_knob_is_one_defect_not_a_cascade(value) -> None:
    """The type is judged before the seat plan, so no seat rule repeats it."""
    defects = backbone_kwargs_defects(
        {"backbone": {"type": "complex_unet"}, "force_pure_kspace": True, "network_log_compress": value}
    )
    assert [d for d in defects if "network_log_compress" in d] == [
        f"network_log_compress must be a boolean, got {value!r} ({type(value).__name__})."
    ]


@pytest.mark.parametrize(
    ("extra", "seats"),
    [
        ({"network_log_compress": True}, ("log1p",)),
        ({}, ()),
        ({"force_pure_kspace": False}, ("image_ifft",)),
    ],
)
def test_the_bridge_opens_the_seats_the_plan_returns(extra, seats) -> None:
    gen = _generator(**extra)
    assert gen.seat_plan == gen.backbone.seat_plan == seats


def test_the_bridge_refuses_a_plan_that_contradicts_its_domain() -> None:
    """Raised before the backbone is built."""
    from spectramr.models.generators.kspace_cold_diffusion_generator import FourierBridgeNetwork
    from spectramr.models.reconstruction.unet import UNetConfig

    config = UNetConfig(in_channels=2, out_channels=2, features=(8, 16), depth=2)
    with pytest.raises(ValueError, match="disagrees with force_pure_kspace"):
        FourierBridgeNetwork(
            config,
            backbone_type="complex_unet",
            seat_plan=("image_ifft",),
            force_pure_kspace=True,
            kspace_log_scaled=False,
        )
