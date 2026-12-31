"""The earlier scan reaches the estimate only where the new scan measured nothing."""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c
from spectramr.models.generators.earlier_scan_unrolled_generator import (
    EarlierScanUnrolledGenerator,
)


def _case(n: int = 32):
    torch.manual_seed(0)
    image = torch.randn(1, 1, n, n, dtype=torch.complex64)
    mask = torch.zeros(1, 1, n, n)
    mask[..., ::4] = 1
    y = fft2c(image) * mask
    zero_filled = ifft2c(y)
    x = torch.cat([zero_filled.real, zero_filled.imag], 1)
    return x, y, mask, torch.ones(1, 1, n, n, dtype=torch.complex64)


def _network() -> EarlierScanUnrolledGenerator:
    net = EarlierScanUnrolledGenerator(num_cascades=2, features=8).eval()
    for block in net.suggest:
        last = list(block.modules())[-1]
        torch.nn.init.normal_(last.get_parameter("weight"), std=0.1)
    return net


def test_the_earlier_scan_changes_only_unmeasured_lines() -> None:
    x, y, mask, maps = _case()
    net = _network()
    with torch.no_grad():
        a = net(x, y, mask, maps, torch.randn_like(x))
        b = net(x, y, mask, maps, torch.randn_like(x))
    k = fft2c(torch.complex(*(a - b).split(1, 1)))
    assert (k * mask).norm() < 1e-4 * k.norm()
    assert k.norm() > 0


def test_a_fresh_network_starts_at_data_consistency() -> None:
    x, y, mask, maps = _case()
    net = EarlierScanUnrolledGenerator(num_cascades=2, features=8).eval()
    torch.testing.assert_close(net(x, y, mask, maps, torch.randn_like(x)), x, atol=1e-5, rtol=1e-4)


def test_a_measurement_without_an_earlier_scan_is_refused() -> None:
    x, y, mask, maps = _case()
    with pytest.raises(ValueError, match="earlier_image"):
        _network()(x, y, mask, maps)


def test_half_a_measurement_is_refused() -> None:
    x, y, _, _ = _case()
    with pytest.raises(ValueError, match="both"):
        _network()(x, y)
