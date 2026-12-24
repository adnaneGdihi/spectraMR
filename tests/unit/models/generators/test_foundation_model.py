"""The Mamba layer stack of ``FoundationModel`` applies one residual per layer."""

from __future__ import annotations

import torch

from spectramr.models.generators.foundation_model import FoundationModel


def test_a_zeroed_block_leaves_the_tokens_unchanged() -> None:
    """With f == 0 each layer is the identity; a second residual made it 2x per layer."""
    torch.manual_seed(0)
    model = FoundationModel(in_channels=1, out_channels=1, d_model=16, num_layers=3, patch_size=4)
    model.eval()
    for layer in model.layers:
        torch.nn.init.zeros_(layer.out_proj.weight)

    seen: dict[str, torch.Tensor] = {}
    model.norm.register_forward_hook(lambda _m, args, _out: seen.__setitem__("tokens", args[0]))
    x = torch.randn(2, 1, 16, 16)
    with torch.no_grad():
        model(x)
        expected = model.patch_embed(x).flatten(2).transpose(1, 2)

    torch.testing.assert_close(seen["tokens"], expected)
