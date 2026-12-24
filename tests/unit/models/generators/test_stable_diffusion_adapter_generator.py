import pytest


@pytest.mark.parametrize("dim", [8, 16, 33, 64, 128])
def test_timestep_embedding_bit_identical_to_pre_shared_ladder(dim):
    import torch

    from spectramr.models.generators.stable_diffusion_adapter_generator import (
        StableDiffusionAdapterGenerator,
    )

    half = dim // 2
    t = torch.linspace(0.0, 999.0, 5)
    freqs = torch.exp(torch.arange(half) * -(torch.log(torch.tensor(10000.0)) / (half - 1)))
    args = t[:, None] * freqs[None, :]
    want = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    got = StableDiffusionAdapterGenerator._get_time_embedding(None, t, dim)
    assert torch.equal(got[:, : 2 * half], want)
