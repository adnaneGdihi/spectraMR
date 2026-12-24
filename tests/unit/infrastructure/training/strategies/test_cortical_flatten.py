import pytest
import torch

from spectramr.infrastructure.training.strategies.cortical_flatten import flatten_pair_to_disk


def test_flatten_requires_the_grid() -> None:
    x = torch.zeros(1, 1, 4, 4)
    with pytest.raises(ValueError, match="cortex_flatten_grid"):
        flatten_pair_to_disk(x, x, None, "Owner")


def test_identity_grid_keeps_the_pair() -> None:
    x = torch.rand(1, 1, 4, 4)
    ys, xs = torch.meshgrid(torch.linspace(-1, 1, 4), torch.linspace(-1, 1, 4), indexing="ij")
    grid = torch.stack([xs, ys], dim=-1)[None]
    a, b = flatten_pair_to_disk(x, 2 * x, grid, "Owner")
    assert torch.allclose(a, x, atol=1e-5)
    assert torch.allclose(b, 2 * x, atol=1e-5)


def test_the_disk_laplacian_applies_the_five_point_stencil_per_channel() -> None:
    from spectramr.infrastructure.training.strategies.cortical_flatten import disk_laplacian

    x = torch.zeros(1, 2, 5, 5, dtype=torch.float64)
    x[0, 1, 2, 2] = 1.0
    out = disk_laplacian(x)
    stencil = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float64)
    assert torch.equal(out[0, 1, 1:4, 1:4], stencil)
    assert not out[0, 0].any()
