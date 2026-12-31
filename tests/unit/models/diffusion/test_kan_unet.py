"""How the diffusion strategy samples ``kan_unet``."""

from __future__ import annotations

from spectramr.models.diffusion.architectures.kan_unet import RefinedKANUNet


def test_kan_unet_is_sampled_by_the_strategy() -> None:
    assert RefinedKANUNet.needs_pixel_chain is True
    assert not hasattr(RefinedKANUNet, "generate")
