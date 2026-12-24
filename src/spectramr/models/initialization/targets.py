"""Exact-type registry of the layers ``model.initialization`` may re-initialise.

The lookup is on ``type(module)``, never ``isinstance``: a subclass of a registered layer
that is not itself registered is reported as ``unregistered_subclass`` and left alone.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from torch import nn

from spectramr.models.layers.complex_conv import ComplexConv2d, ComplexConvTranspose2d
from spectramr.models.layers.complex_layers import ComplexLinear

__all__ = [
    "INIT_TARGETS",
    "InitTarget",
    "init_target",
    "is_unregistered_subclass",
    "register_init_target",
]


@dataclass(frozen=True)
class InitTarget:
    """Which parameters of one layer type a scheme writes."""

    kind: Literal["conv", "linear"]
    weights: tuple[str, ...]
    biases: tuple[str, ...]
    complex_pair: bool


INIT_TARGETS: dict[type[nn.Module], InitTarget] = {}


def register_init_target(cls: type[nn.Module], target: InitTarget) -> None:
    """Register ``cls`` (exactly) as a re-initialisable layer."""
    existing = INIT_TARGETS.get(cls)
    if existing is not None and existing != target:
        raise ValueError(f"{cls.__name__} is already registered as {existing}")
    if target.complex_pair != (len(target.weights) == 2):
        raise ValueError(f"{cls.__name__}: a complex pair has exactly two weight tensors")
    INIT_TARGETS[cls] = target


def init_target(module: nn.Module) -> InitTarget | None:
    """The handler for ``type(module)`` exactly, or ``None``."""
    return INIT_TARGETS.get(type(module))


def is_unregistered_subclass(module: nn.Module) -> bool:
    """A subclass of a registered layer type that is not registered itself."""
    return type(module) not in INIT_TARGETS and isinstance(module, tuple(INIT_TARGETS))


_REAL_CONV = InitTarget("conv", ("weight",), ("bias",), complex_pair=False)
_COMPLEX = (("weight_real", "weight_imag"), ("bias_real", "bias_imag"))

for _cls in (
    nn.Conv1d,
    nn.Conv2d,
    nn.Conv3d,
    nn.ConvTranspose1d,
    nn.ConvTranspose2d,
    nn.ConvTranspose3d,
):
    register_init_target(_cls, _REAL_CONV)
register_init_target(nn.Linear, InitTarget("linear", ("weight",), ("bias",), complex_pair=False))
for _cls in (ComplexConv2d, ComplexConvTranspose2d):
    register_init_target(_cls, InitTarget("conv", *_COMPLEX, complex_pair=True))
register_init_target(ComplexLinear, InitTarget("linear", *_COMPLEX, complex_pair=True))
