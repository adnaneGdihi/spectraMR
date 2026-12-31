import pytest
import torch

from spectramr.models.blocks.volume_render_heads import DECODER_HEADS, GaussianHead


@pytest.mark.parametrize("name", sorted(DECODER_HEADS))
def test_every_head_decodes_to_the_voxel_grid(name):
    head = DECODER_HEADS[name](latent=3, base=4, out_channels=1, levels=1)
    out = head(torch.randn(2, 3, 3, 4, 5))
    assert out.shape == (2, 1, 6, 8, 10)
    out.sum().backward()


def test_gaussian_splat_matches_a_brute_force_sum():
    torch.manual_seed(0)
    head = GaussianHead(latent=3, base=4, out_channels=1, levels=1, gaussians=2).double()
    z = torch.randn(1, 3, 3, 3, 3).double()
    centre, sigma, amplitude = head.primitives(z)
    grid = (torch.arange(6).double() + 0.5) / 2
    expected = torch.zeros(6, 6, 6).double()
    for k in range(2):
        for cell in torch.cartesian_prod(*[torch.arange(3)] * 3).tolist():
            weights = []
            for axis, n in enumerate(cell):
                mu = n + centre[0, k, axis][tuple(cell)]
                w = torch.exp(-0.5 * ((grid - mu) / sigma[0, k, axis][tuple(cell)]) ** 2)
                weights.append(w * ((grid > n - 1) & (grid < n + 2)))
            expected += amplitude[0, k, 0][tuple(cell)] * torch.einsum("a,b,c->abc", *weights)
    torch.testing.assert_close(head(z)[0, 0], expected / 2)


def test_a_closed_mesh_gate_decodes_to_background() -> None:
    """A gate that scaled the intensity would decode air to mid-grey and close inside tissue."""
    from spectramr.models.blocks.volume_render_heads import MeshHead

    head = MeshHead(latent=2, base=4, out_channels=1, levels=1)
    shut, tissue = torch.zeros(1, 1, 4, 4, 4), torch.full((1, 1, 4, 4, 4), 0.3)
    head.occupancy_and_intensity = lambda z: (shut, tissue)  # ty: ignore[invalid-assignment]
    assert torch.allclose(head(torch.zeros(1, 2, 2, 2, 2)), torch.tensor(-1.0))
