"""PureKSpaceUNet timestep embedding: the shared cached ladder keeps the inline bits."""

import torch
import torch.nn.functional as F

from spectramr.models.generators.kspace_cold_diffusion.pure_unet import PureKSpaceUNet


def _inline(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    half_dim = dim // 2
    emb = torch.log(torch.tensor(10000.0)) / (half_dim - 1)
    emb = torch.exp(torch.arange(half_dim, device=timesteps.device) * -emb)
    emb = timesteps[:, None].float() * emb[None, :]
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
    return F.pad(emb, (0, 1)) if dim % 2 == 1 else emb


def test_sinusoidal_embedding_is_bitwise_the_inline_build() -> None:
    t = torch.tensor([0, 3, 17, 28])
    for dim in (32, 33, 256):
        got = PureKSpaceUNet._get_sinusoidal_embedding(None, t, dim)  # self is unused
        assert torch.equal(got, _inline(t, dim))
