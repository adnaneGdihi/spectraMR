"""The KAN block chain names every option it hands the KAN conv layer."""

from __future__ import annotations

import inspect

from spectramr.models.diffusion.architectures import kan_blocks
from spectramr.models.diffusion.architectures.kan_blocks import (
    DoubleConvWithKAN,
    DownWithKAN,
    UpWithKAN,
)
from spectramr.models.diffusion.architectures.kan_unet import RefinedKANUNet


def test_no_class_in_the_chain_takes_a_kwargs_bag() -> None:
    for cls in (RefinedKANUNet, DownWithKAN, UpWithKAN, DoubleConvWithKAN):
        params = inspect.signature(cls.__init__).parameters
        assert all(p.kind is not p.VAR_KEYWORD for p in params.values()), cls.__name__
        assert set(kan_blocks._LEAF_OPTIONS) <= set(params), cls.__name__


def test_only_the_set_options_reach_the_kan_layer(monkeypatch) -> None:
    seen: list[dict] = []

    class _Layer:
        def __new__(cls, *args, **kwargs):
            seen.append(kwargs)
            import torch.nn as nn

            return nn.Identity()

    monkeypatch.setattr(kan_blocks, "FastKANConv2DLayer", _Layer)
    DownWithKAN(4, 8, grid_size=3, dropout=0.2)
    assert seen and all(
        k == {"kernel_size": 3, "padding": 1, "grid_size": 3, "dropout": 0.2} for k in seen
    )
