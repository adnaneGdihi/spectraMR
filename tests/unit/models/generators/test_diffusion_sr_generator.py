"""A conditioned diffusion_sr reads its extra input channels in the encoder only."""

import torch

from spectramr.models.registry import get_model_class


def test_a_concatenated_condition_reaches_the_output() -> None:
    from spectramr.models.init_registry import populate_model_registry

    populate_model_registry()
    torch.manual_seed(0)
    net = get_model_class("diffusion_sr")(
        in_channels=2, out_channels=1, base_channels=8, time_embedding_dim=16
    ).eval()
    x, t = torch.rand(1, 2, 32, 32), torch.tensor([500])
    other = torch.cat([x[:, :1], 1 - x[:, 1:]], dim=1)
    with torch.no_grad():
        out = net(x, t)
        assert out.shape == (1, 1, 32, 32)
        assert not torch.allclose(out, net(other, t))
