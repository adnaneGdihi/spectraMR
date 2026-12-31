"""Tiny registered models and a parent with child slots, for the child-node tests."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any, ClassVar
from unittest.mock import patch

import pytest
import torch
from torch import nn

from spectramr.config.schemas.child_node import ChildNode
from spectramr.models.child_slots import ChildSlot
from spectramr.models.construction.child_builder import build_child


class TinyStrict(nn.Module):
    """Names every parameter: an undeclared one must raise, not vanish."""

    def __init__(self, in_channels: int, out_channels: int, width: int = 4) -> None:
        super().__init__()
        self.width = width
        self.conv = nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class TinyLoose(TinyStrict):
    """Takes ``**kwargs``, so it swallows what it does not name."""

    def __init__(self, in_channels: int, out_channels: int, width: int = 4, **kwargs: Any) -> None:
        super().__init__(in_channels, out_channels, width)
        self.extra = dict(kwargs)


class TinyNeedy(TinyStrict):
    """Requires ``depth`` beside the channels."""

    def __init__(self, in_channels: int, out_channels: int, depth: int) -> None:
        super().__init__(in_channels, out_channels)
        self.depth = depth


class TinyDiscriminator(TinyStrict):
    """Registered as a discriminator."""


_DEFAULT = ChildNode(type="_tiny_strict")


class TinyParent(nn.Module):
    """One forced-channel child slot, ``child``, and one defaulted one, ``side``."""

    child_slots: ClassVar[Mapping[str, ChildSlot]] = {
        "child": ChildSlot(forced=frozenset({"in_channels", "out_channels"})),
        "side": ChildSlot(defaulted=frozenset({"in_channels", "out_channels"})),
    }

    def __init__(
        self,
        in_channels: int = 2,
        out_channels: int = 2,
        child: ChildNode | Mapping[str, Any] = _DEFAULT,
        side: ChildNode | Mapping[str, Any] = _DEFAULT,
    ) -> None:
        super().__init__()
        self.child = build_child(
            TinyParent,
            "child",
            child,
            forced={"in_channels": in_channels, "out_channels": out_channels},
        )
        self.side = build_child(
            TinyParent, "side", side, defaults={"in_channels": 1, "out_channels": 1}
        )


def register_tiny(monkeypatch: pytest.MonkeyPatch) -> None:
    """Register the tiny models (and ``_tiny_parent``) for one test."""
    from spectramr.models.init_registry import populate_model_registry
    from spectramr.models.registry import MODEL_REGISTRY

    populate_model_registry()
    base = MODEL_REGISTRY["configurable_unet"]
    for name, cls, role in (
        ("_tiny_strict", TinyStrict, "generator"),
        ("_tiny_loose", TinyLoose, "generator"),
        ("_tiny_needy", TinyNeedy, "generator"),
        ("_tiny_disc", TinyDiscriminator, "discriminator"),
        ("_tiny_parent", TinyParent, "generator"),
    ):
        monkeypatch.setitem(MODEL_REGISTRY, name, {**base, "class": cls, "role": role})


@contextmanager
def module_as_child(module: nn.Module) -> Iterator[ChildNode]:
    """A node whose build returns ``module`` itself, registered only inside the ``with`` block."""
    from spectramr.models.init_registry import populate_model_registry
    from spectramr.models.registry import MODEL_REGISTRY

    populate_model_registry()

    class _Instance(nn.Module):
        def __new__(cls, *args: Any, **kwargs: Any) -> nn.Module:
            return module

    entry = {**MODEL_REGISTRY["configurable_unet"], "class": _Instance, "role": "generator"}
    with patch.dict(MODEL_REGISTRY, {"_module_instance": entry}):
        yield ChildNode(type="_module_instance")


def build_with_module(cls: type, module: nn.Module, **kwargs: Any) -> Any:
    """``cls(denoising_model=<node that yields module>, **kwargs)``, for a wrapper under test."""
    with module_as_child(module) as node:
        return cls(denoising_model=node, **kwargs)
