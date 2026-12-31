"""Two 3x3 convolutions, each followed by GroupNorm (at most 8 groups) and an activation."""

from __future__ import annotations

from collections.abc import Callable

from torch import nn


def gn_double_conv(c_in: int, c_out: int, act: Callable[[], nn.Module] = nn.SiLU) -> nn.Sequential:
    """``[conv, norm, act, conv, norm, act]``; checkpoint keys depend on this child order."""
    groups = min(8, c_out)
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1),
        nn.GroupNorm(groups, c_out),
        act(),
        nn.Conv2d(c_out, c_out, 3, padding=1),
        nn.GroupNorm(groups, c_out),
        act(),
    )
