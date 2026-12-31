"""Each value equals the inline formula of the null-space hook."""

import torch

from spectramr.core.metrics.registry import shared_metric

CPU = torch.device("cpu")


def test_template_leftover_of_a_planted_marker() -> None:
    g = torch.Generator().manual_seed(0)
    marker = torch.randn(1, 1, 8, 8, generator=g)
    images = torch.randn(3, 1, 8, 8, generator=g)
    m = marker.reshape(1, -1)
    m_norm = m.norm()
    flat = images.reshape(-1, m.shape[1])
    old = ((m.conj() * flat).sum(dim=1).abs() / (m_norm**2 + 1e-12)).mean() * m_norm
    metric = shared_metric("marker_template_leftover_l2", CPU)
    assert torch.equal(metric(images, marker), old)
    torch.testing.assert_close(metric(marker * 2.0, marker), 2.0 * m_norm)


def test_relative_change_matches_the_inline_formula() -> None:
    g = torch.Generator().manual_seed(1)
    ortho = torch.randn(3, 1, 8, 8, generator=g)
    kept = ortho + 0.1 * torch.randn(3, 1, 8, 8, generator=g)
    old = (kept - ortho).flatten(1).norm(dim=1) / (ortho.flatten(1).norm(dim=1) + 1e-12)
    metric = shared_metric("relative_change_l2", CPU)
    assert torch.equal(metric(kept, ortho), old.mean())
    assert float(metric(ortho, ortho)) == 0.0


def test_stego_residual_reuses_mae() -> None:
    g = torch.Generator().manual_seed(2)
    a, b = torch.rand(1, 1, 8, 8, generator=g), torch.rand(1, 1, 8, 8, generator=g)
    assert torch.equal(shared_metric("mae", CPU)(a, b), (a - b).abs().mean())
