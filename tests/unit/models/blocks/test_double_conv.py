"""Layer order and activation of ``gn_double_conv``."""

from __future__ import annotations

from functools import partial

import torch
from torch import nn

from spectramr.models.blocks.double_conv import gn_double_conv


def test_child_order_fixes_checkpoint_keys() -> None:
    block = gn_double_conv(2, 4)
    assert [type(m) for m in block] == [nn.Conv2d, nn.GroupNorm, nn.SiLU] * 2
    assert set(block.state_dict()) == {f"{i}.{p}" for i in (0, 1, 3, 4) for p in ("weight", "bias")}
    assert block(torch.zeros(1, 2, 8, 8)).shape == (1, 4, 8, 8)


def test_activation_factory_is_used_twice_with_fresh_modules() -> None:
    block = gn_double_conv(2, 16, partial(nn.LeakyReLU, 0.2))
    assert block[2] is not block[5]
    assert block[2].negative_slope == block[5].negative_slope == 0.2
    assert block[1].num_groups == 8
