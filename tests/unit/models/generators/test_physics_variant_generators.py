"""PGGS splat rendering: the separable form equals the per-splat loop."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from spectramr.models.generators.physics_variant_generators import PGGSPipelineGenerator


def _loop_render(model: PGGSPipelineGenerator, x: torch.Tensor) -> torch.Tensor:
    B, _, H, W = x.shape
    params = model.splat_head(model.encoder(x)).reshape(B, model.n_splats, 3 + model.out_channels)
    centers, scales, colors = (
        torch.tanh(params[..., :2]),
        F.softplus(params[..., 2:3]),
        params[..., 3:],
    )
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, H), torch.linspace(-1, 1, W), indexing="ij")
    coords = torch.stack([xx, yy], dim=-1)
    out = torch.zeros(B, model.out_channels, H, W)
    for b in range(B):
        for i in range(model.n_splats):
            dist = ((coords - centers[b, i]) ** 2).sum(-1)
            kernel = torch.exp(-dist / (2 * scales[b, i] ** 2 + 1e-8))
            out[b] += kernel.unsqueeze(0) * colors[b, i].reshape(-1, 1, 1)
    return out


def test_separable_render_matches_the_per_splat_loop() -> None:
    torch.manual_seed(0)
    model = PGGSPipelineGenerator(in_channels=2, out_channels=2, base_features=4, n_splats=5).eval()
    x = torch.randn(2, 2, 12, 16)
    with torch.no_grad():
        assert torch.allclose(model(x), _loop_render(model, x), atol=1e-5)
