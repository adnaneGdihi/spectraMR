"""The joint network enforces each contrast's k-space and trains every part."""

from typing import Any

import pytest
import torch

from spectramr.infrastructure.physics.fft_ops import fft2c
from spectramr.models.generators.multi_contrast_unrolled_mapping import MultiContrastUnrolledMapping


def test_full_sampling_is_kept_and_every_parameter_gets_a_gradient():
    torch.manual_seed(0)
    n, coils = 16, 2
    maps = torch.full((2, coils, n, n), 2**-0.5, dtype=torch.complex64)
    truth = torch.rand(2, 3, n, n)
    kspace = fft2c(truth[:, :, None] * maps[:, None])
    net = MultiContrastUnrolledMapping(
        in_channels=3, num_coils=coils, image_size=(n, n), num_cascades=2, features=4,
        base_channels=4, depth=2, num_seg_classes=1, adc_scale=1e-3,
    )  # fmt: skip
    call = {"kspace": kspace, "mask": torch.ones(2, 3, n, n), "coil_maps": maps}
    out = net(truth, **call)
    # The regularisers start at zero, so a fully sampled input must come back unchanged.
    torch.testing.assert_close(out["contrasts"], truth, atol=1e-3, rtol=1e-3)
    assert out["adc"].shape == out["segmentation"].shape == (2, 1, n, n)
    # Zero-initialised heads block the first gradient, so give them a value.
    with torch.no_grad():
        for p in net.parameters():
            p.add_(0.01 * torch.randn_like(p))
    sum(
        v.square().sum() / v.detach().square().sum() for v in net(truth, **call).values()
    ).backward()
    assert not [k for k, p in net.named_parameters() if p.grad is None or not p.grad.any()]


def test_set_fusion_takes_another_number_of_contrasts():
    torch.manual_seed(0)
    n, coils = 16, 2
    maps = torch.full((1, coils, n, n), 2**-0.5, dtype=torch.complex64)
    net = MultiContrastUnrolledMapping(
        in_channels=3, num_coils=coils, image_size=(n, n), num_cascades=1, features=4,
        base_channels=4, depth=2, contrast_fusion="set", acquisition_conditioning=True,
        acquisition_extras=["nex"],
    )  # fmt: skip
    for count in (2, 5):
        truth = torch.rand(1, count, n, n)
        out = net(
            truth,
            kspace=fft2c(truth[:, :, None] * maps[:, None]),
            mask=torch.ones(1, count, n, n),
            coil_maps=maps,
            acquisition=torch.ones(1, count, 13),
        )
        assert out["t1_ms"].shape == (1, 1, n, n) and out["contrasts"].shape[1] == count


def test_an_unknown_fusion_or_extra_is_refused():
    refused: tuple[dict[str, Any], ...] = (
        {"contrast_fusion": "sum"},
        {"acquisition_extras": ["field"]},
    )
    for kwargs in refused:
        with pytest.raises(ValueError):
            MultiContrastUnrolledMapping(acquisition_conditioning=True, **kwargs)


def test_every_further_output_is_returned_with_its_uncertainty():
    torch.manual_seed(0)
    n, coils = 16, 2
    maps = torch.full((2, coils, n, n), 2**-0.5, dtype=torch.complex64)
    truth = torch.rand(2, 3, n, n)
    net = MultiContrastUnrolledMapping(
        in_channels=3, num_coils=coils, image_size=(n, n), num_cascades=1, features=4,
        base_channels=4, depth=2, adc_scale=1e-3, synthesis=True, healthy=True,
        error_outputs=["b0_hz", "motion"], sharpening="learned_prior",
    )  # fmt: skip
    request = (("spin_echo",) * 2, torch.tensor([[[500.0, 15.0, 0.0, 0.0]] * 2] * 2))
    out = net(
        truth,
        kspace=fft2c(truth[:, :, None] * maps[:, None]),
        mask=torch.ones(2, 3, n, n),
        coil_maps=maps,
        request=request,
    )
    assert "features" not in out
    assert out["synthesis"].shape == out["synthesis_log_var"].shape == (2, 2, n, n)
    assert out["sharp"].shape == out["sharp_log_var"].shape == out["added_detail"].shape
    assert out["motion"].shape == (2, 2) and out["anomaly"].shape == (2, 1, n, n)


def test_the_probe_inputs_serve_every_option_and_follow_the_image():
    torch.manual_seed(0)
    n = 16
    net = MultiContrastUnrolledMapping(
        in_channels=3, num_coils=2, image_size=(n, n), num_cascades=1, features=4,
        base_channels=4, depth=2, adc_scale=1e-3, adc_from_diffusion=True,
        acquisition_conditioning=True, acquisition_extras=["nex"], synthesis=True,
        contrast_fusion="set",
    ).eval()  # fmt: skip
    x, other = torch.rand(2, 2, 3, n, n)[0], torch.rand(2, 3, n, n)
    out = net(x, **net.synthetic_forward_probe_kwargs(x))
    key = net.synthetic_forward_probe_output_key
    assert out[key].shape == x.shape
    assert out["synthesis"].shape == (2, 3, n, n) and net.in_channels == 3
    again = net(other, **net.synthetic_forward_probe_kwargs(other))
    assert not torch.allclose(out[key], again[key])
