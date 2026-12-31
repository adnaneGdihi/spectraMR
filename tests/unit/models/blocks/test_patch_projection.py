"""The gray projection gives the tokens of the image repeated over RGB."""

import pytest
import torch
from torch import nn

from spectramr.models.blocks.patch_projection import single_channel_projection


@pytest.mark.parametrize("bias", [True, False])
def test_gray_tokens_equal_the_repeated_rgb_tokens(bias: bool) -> None:
    rgb = nn.Conv2d(3, 8, kernel_size=4, stride=4, bias=bias)
    x = torch.randn(2, 1, 16, 16)
    torch.testing.assert_close(single_channel_projection(rgb)(x), rgb(x.expand(-1, 3, -1, -1)))
