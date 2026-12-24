import torch

from spectramr.core.rician_noise import absolute_sigma_rician


def test_zero_sigma_is_magnitude():
    x = torch.randn(2, 3, 4, 4)
    assert torch.equal(absolute_sigma_rician(x, 0.0), x.abs())


def test_real_field_drawn_before_imaginary():
    x = torch.randn(1, 1, 5, 5)
    torch.manual_seed(7)
    out = absolute_sigma_rician(x, 0.3)
    torch.manual_seed(7)
    real = torch.randn_like(x) * 0.3
    imag = torch.randn_like(x) * 0.3
    assert torch.equal(out, torch.sqrt((x + real) ** 2 + imag**2))
