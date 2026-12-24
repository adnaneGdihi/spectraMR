"""Pooling keeps complex features from cancelling by phase; R is measured from the mask."""

from __future__ import annotations

import math

import pytest
import torch

from spectramr.infrastructure.training.embedding_pooling import acquired_fraction, pool_features


def _random_phase(b: int, c: int, n: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(0)
    phase = torch.rand(b, c, n, n, generator=g) * 2 * math.pi
    return torch.polar(torch.full((b, c, n, n), 2.0), phase)


def test_complex_magnitude_pool_survives_random_phase() -> None:
    z = _random_phase(2, 3, 32)
    pooled = pool_features(z, "complex")
    assert pooled.shape == (2, 9) and pooled.dtype == torch.float32
    torch.testing.assert_close(pooled[:, :3], torch.full((2, 3), 2.0))
    assert z.mean(dim=(2, 3)).abs().max() < 0.2  # what a plain mean would have kept


def test_interleaved_layout_pools_like_the_complex_tensor() -> None:
    z = _random_phase(2, 3, 16)
    interleaved = torch.view_as_real(z).permute(0, 1, 4, 2, 3).reshape(2, 6, 16, 16)
    torch.testing.assert_close(
        pool_features(interleaved, "interleaved_complex"), pool_features(z, "complex")
    )


def test_real_layout_is_the_spatial_mean_and_volumes_pool_every_trailing_dim() -> None:
    x = torch.arange(2 * 3 * 2 * 2 * 2, dtype=torch.float32).reshape(2, 3, 2, 2, 2)
    torch.testing.assert_close(pool_features(x, "real"), x.mean(dim=(2, 3, 4)))
    flat = torch.randn(4, 5)
    torch.testing.assert_close(pool_features(flat, "real"), flat)


@pytest.mark.parametrize(
    ("x", "layout"),
    [
        (torch.zeros(1, 2, 2, 2, dtype=torch.complex64), "real"),
        (torch.zeros(1, 2, 2, 2), "complex"),
        (torch.zeros(1, 3, 2, 2), "interleaved_complex"),
    ],
)
def test_a_layout_that_disagrees_with_the_tensor_raises(x: torch.Tensor, layout: str) -> None:
    with pytest.raises(ValueError):
        pool_features(x, layout)


def test_acquired_fraction_per_sample_shared_and_absent() -> None:
    mask = torch.zeros(2, 1, 4, 4)
    mask[0, :, :, :2] = 1
    mask[1, :, :, :1] = 1
    cpu = torch.device("cpu")
    torch.testing.assert_close(acquired_fraction({"mask": mask}, 2, cpu), torch.tensor([0.5, 0.25]))
    shared = torch.zeros(4, 4)
    shared[:, 0] = 1
    torch.testing.assert_close(acquired_fraction({"mask": shared}, 3, cpu), torch.full((3,), 0.25))
    assert acquired_fraction({}, 2, cpu).isnan().all()


def test_a_regionally_compiled_generator_is_refused() -> None:
    import torch.nn as nn

    from spectramr.infrastructure.training.embedding_pooling import declared_bottleneck

    class _Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mid = nn.Identity()
            self.block = nn.Module()
            self.block._orig_mod = nn.Linear(2, 2)  # what compile_regions leaves in place

        def bottleneck_module(self) -> nn.Module:
            return self.mid

        def bottleneck_layout(self) -> str:
            return "real"

    with pytest.raises(RuntimeError, match=r"compile'd regions \(block\)"):
        declared_bottleneck(_Model())
