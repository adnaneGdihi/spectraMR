"""The noise: its correlation and its variance against the numbers it is asked for."""

import pytest
import torch

from spectramr.infrastructure.physics.low_field.noise import (
    add_noise,
    coloured_noise,
    gaussian_inplane,
    head_level,
    line_power,
    white_noise,
)

ROW, COLUMN, SLICE = (1.0, 0.3, -0.15), (1.0, 0.45, 0.15), (1.0, 0.3)
CPU = torch.device("cpu")


def _lag(n, axis, k):
    a, b = n.narrow(axis, 0, n.shape[axis] - k), n.narrow(axis, k, n.shape[axis] - k)
    return float((a * b.conj()).real.mean() / n.abs().square().mean())


def test_white_noise_has_a_flat_spectrum():
    assert torch.allclose(line_power((1.0,), 16, CPU), torch.ones(16))


def test_the_noise_has_the_asked_correlations_and_unit_variance():
    n = coloured_noise(white_noise((40, 136, 112), 5, CPU), (SLICE, ROW, COLUMN))
    assert float(n.real.var()) == pytest.approx(1.0, abs=0.02)
    assert float(n.imag.var()) == pytest.approx(1.0, abs=0.02)
    assert abs(float((n.real * n.imag).mean())) < 0.02
    for axis, wanted in enumerate((SLICE, ROW, COLUMN)):
        for k in range(1, len(wanted)):
            assert _lag(n, axis, k) == pytest.approx(wanted[k], abs=0.02)


@pytest.mark.parametrize(
    ("law", "expected"), [("constant", 1.0), ("brightness", 2.0), ("uniform", 1.0)]
)
def test_the_variance_follows_its_law(law, expected):
    """A flat image twice as bright as the brain mean."""
    x = torch.full((40, 96, 96), 200.0)
    y = add_noise(
        x,
        torch.tensor(100.0),
        variance=1e-4,
        law=law,
        correlation=((1.0,), (1.0,), (1.0,)),
        scale=1.0,
        white=lambda: white_noise(x.shape, 2, CPU),
    )
    assert float((y - x).var()) == pytest.approx(expected, rel=0.03)


def test_air_stays_free_of_noise_and_scale_zero_adds_none():
    x = torch.zeros(4, 32, 32)
    x[:, :, 24:] = 1.0
    kinds = {"variance": 0.01, "correlation": (SLICE, ROW, COLUMN), "white": lambda: white_noise(x.shape, 1, CPU)}
    for law in ("constant", "brightness"):
        y = add_noise(x, torch.tensor(1.0), law=law, scale=1.0, **kinds)
        assert float(y[:, :, 8:14].abs().max()) < 1e-2
    assert torch.equal(add_noise(x, torch.tensor(1.0), law="constant", scale=0.0, **kinds), x)
    with pytest.raises(ValueError, match="unknown variance law"):
        add_noise(x, torch.tensor(1.0), law="flat", scale=1.0, **kinds)


def test_the_blur_has_the_asked_width():
    x = torch.zeros(1, 65, 65)
    x[0, 32, 32] = 1.0
    y = gaussian_inplane(x, 4.0)[0]
    assert float(y[32, 34] / y[32, 32]) == pytest.approx(0.5, abs=1e-3)
    assert float(y.sum()) == pytest.approx(1.0, abs=1e-5)


def test_uniform_noise_is_as_strong_in_air_as_in_the_head():
    """Magnitude of pure complex noise of SD 0.5: its mean square is 2 * 0.25."""
    y = add_noise(
        torch.zeros(20, 64, 64), torch.tensor(1.0), variance=0.25, law="uniform",
        correlation=((1.0,), (1.0,), (1.0,)), scale=1.0,
        white=lambda: white_noise((20, 64, 64), 1, CPU),
    )  # fmt: skip
    assert float(y.square().mean()) == pytest.approx(0.5, rel=0.03)


def test_the_level_is_the_mean_in_the_middle_of_the_head():
    """A disc of 200 with a rim of 500 in a grid it does not fill; the square lies in the disc."""
    y, x = torch.meshgrid(torch.arange(96.0) - 40, torch.arange(96.0) - 55, indexing="ij")
    r = (y.square() + x.square()).sqrt()
    head = torch.where(r < 30, 200.0, 0.0) + torch.where((r >= 30) & (r < 33), 500.0, 0.0)
    pair = torch.stack([head.expand(6, 96, 96), 3 * head.expand(6, 96, 96), torch.zeros(6, 96, 96)])
    level = head_level(pair, (2.0, 2.0))
    assert level.shape == (3, 1, 1, 1)
    assert level.flatten().tolist() == pytest.approx([200.0, 600.0, 0.0], rel=1e-4)


def test_a_batch_of_white_noise_is_coloured_item_by_item():
    white = torch.stack([white_noise((4, 32, 24), s, CPU) for s in (1, 2)])
    both = coloured_noise(white, (SLICE, ROW, COLUMN))
    alone = torch.stack([coloured_noise(w, (SLICE, ROW, COLUMN)) for w in white])
    assert torch.allclose(both, alone, atol=1e-6)
