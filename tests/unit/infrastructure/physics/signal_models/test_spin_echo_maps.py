"""The spin-echo signal and its voxelwise inversion."""

import math

import pytest
import torch

from spectramr.infrastructure.physics.signal_models.spin_echo_maps import (
    fit_spin_echo_maps,
    spin_echo_signal,
)

PROTOCOLS = [(500.0, 15.0, 0.0), (4000.0, 15.0, 0.0), (4000.0, 90.0, 0.0), (4000.0, 90.0, 1000.0)]


def maps():
    # White matter, grey matter, CSF, acute stroke.
    values = {
        "t1": [830.0, 1330.0, 4000.0, 1200.0],
        "t2": [70.0, 95.0, 1500.0, 110.0],
        "pd": [0.7, 0.8, 1.0, 0.85],
        "adc": [0.7e-3, 0.8e-3, 3.0e-3, 0.4e-3],
    }
    return [torch.tensor(v, dtype=torch.float64).view(1, 1, 2, 2) for v in values.values()]


def test_signal_matches_the_equation():
    t1, t2, pd, adc = maps()
    got = spin_echo_signal(t1, t2, pd, adc, PROTOCOLS)[0, 3, 0, 0]
    want = 0.7 * (1 - math.exp(-4000 / 830)) * math.exp(-90 / 70) * math.exp(-0.7)
    assert got == pytest.approx(want, rel=1e-12)


def test_fit_recovers_the_maps_to_the_grid_step():
    t1, t2, pd, adc = maps()
    fit = fit_spin_echo_maps(spin_echo_signal(t1, t2, pd, adc, PROTOCOLS), PROTOCOLS)
    torch.testing.assert_close(fit["adc"], adc, rtol=1e-6, atol=0)
    torch.testing.assert_close(fit["t1_ms"], t1, rtol=0.05, atol=0)
    torch.testing.assert_close(fit["t2_ms"], t2, rtol=0.05, atol=0)
    torch.testing.assert_close(fit["pd"], pd, rtol=0.03, atol=0)


def test_protocols_that_do_not_identify_the_maps_are_refused():
    with pytest.raises(ValueError, match="three different"):
        fit_spin_echo_maps(torch.ones(1, 3, 2, 2), [PROTOCOLS[0], *PROTOCOLS[2:]])
    with pytest.raises(ValueError, match="different b"):
        fit_spin_echo_maps(torch.ones(1, 3, 2, 2), PROTOCOLS[:3])


def test_diffusion_adc_present_matches_the_fit_of_the_present_subset():
    from spectramr.infrastructure.physics.signal_models.spin_echo_maps import (
        diffusion_adc,
        diffusion_adc_present,
    )

    protocols = [(4000, 90, 0), (4000, 90, 500), (4000, 90, 1000)]
    images = torch.rand(2, 3, 4, 4) + 0.1
    present = torch.tensor([[1.0, 1.0, 1.0], [1.0, 0.0, 1.0]])
    adc, valid = diffusion_adc_present(images, protocols, present)
    assert torch.allclose(adc[0], diffusion_adc(images[:1], protocols)[0])
    subset = diffusion_adc(images[1:, [0, 2]], [protocols[0], protocols[2]])
    assert torch.allclose(adc[1], subset[0])
    assert valid.flatten().tolist() == [1.0, 1.0]
    one_b = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    assert diffusion_adc_present(images, protocols, one_b)[1].flatten().tolist() == [0.0, 0.0]


def test_log_jacobian_matches_autograd():
    from spectramr.infrastructure.physics.signal_models.spin_echo_maps import spin_echo_log_jacobian

    protocols = [(500, 15, 0), (4000, 90, 1000)]
    logs = torch.tensor([800.0, 80.0, 0.7, 8e-4], dtype=torch.float64).log().requires_grad_()
    t1, t2, pd, adc = logs.exp()

    def signal(tr, te, b):
        return pd * (1 - torch.exp(-tr / t1)) * torch.exp(-te / t2 - b * adc)

    expected = torch.stack([torch.autograd.grad(signal(*p), logs, retain_graph=True)[0]
                            for p in protocols])  # fmt: skip
    got = spin_echo_log_jacobian(logs.exp().detach().reshape(1, 4, 1, 1), protocols)
    assert torch.allclose(got[0, :, :, 0, 0], expected)
