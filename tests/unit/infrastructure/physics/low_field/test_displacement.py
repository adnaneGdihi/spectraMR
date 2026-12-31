"""The cubic displacement: its monomials, its size, and that it carries no pose."""

import pytest
import torch

from spectramr.infrastructure.physics.low_field.displacement import (
    EXPONENTS,
    displacement_mm,
    displacement_rms,
    random_cubic,
)

HALF = (89.6, 108.8, 100.0)


def test_one_coefficient_is_one_monomial():
    c = torch.zeros(20, 3, dtype=torch.float64)
    c[EXPONENTS.index((1, 0, 2)), 1] = 4.0
    d = displacement_mm(c, torch.tensor([[0.5, 0.3, -0.2]], dtype=torch.float64))
    assert torch.allclose(d, torch.tensor([[0.0, 4.0 * 0.5 * 0.04, 0.0]], dtype=torch.float64))


@pytest.mark.parametrize("rms", [0.5, 2.0])
def test_a_random_distortion_has_the_asked_size_and_repeats_with_its_seed(rms):
    c = random_cubic(rms, HALF, 7)
    assert displacement_rms(c) == pytest.approx(rms, rel=1e-6)
    assert torch.equal(c, random_cubic(rms, HALF, 7))
    assert not torch.allclose(c, random_cubic(rms, HALF, 8))


def test_a_random_distortion_neither_shifts_nor_turns_the_head():
    line = torch.linspace(-0.7, 0.7, 9, dtype=torch.float64)
    u = torch.cartesian_prod(line, line, line)
    d = displacement_mm(random_cubic(2.0, HALF, 3), u)
    x = u * torch.tensor(HALF, dtype=torch.float64)
    assert d.mean(0).abs().max() < 1e-9
    assert torch.linalg.cross(x, d).mean(0).abs().max() < 1e-6


def test_no_size_raises():
    with pytest.raises(ValueError, match="rms_mm"):
        random_cubic(0.0, HALF, 1)
