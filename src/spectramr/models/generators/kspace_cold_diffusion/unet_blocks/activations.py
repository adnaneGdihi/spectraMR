"""Activation factories for the k-space U-Net blocks."""

from torch import nn

from spectramr.models.blocks.activation import ComplexActivation

_REAL_ACTIVATION_FACTORIES = {
    "relu": lambda: nn.ReLU(inplace=True),
    "leaky_relu": lambda: nn.LeakyReLU(0.2, inplace=True),
    "gelu": lambda: nn.GELU(),
}


_COMPLEX_ACTIVATION_NAMES = ("complex", "modrelu")


_VALID_ACTIVATIONS = (*_REAL_ACTIVATION_FACTORIES, *_COMPLEX_ACTIVATION_NAMES)


def _resolve_activation(name: str, channels: int) -> nn.Module:
    """Resolve an activation name for the k-space blocks.

    Raises on anything outside ``_VALID_ACTIVATIONS`` and on odd channel
    counts for the complex activations (which need interleaved real/imag
    pairs).
    """
    if name in _REAL_ACTIVATION_FACTORIES:
        return _REAL_ACTIVATION_FACTORIES[name]()
    if name in _COMPLEX_ACTIVATION_NAMES:
        if channels % 2 != 0:
            raise ValueError(
                f"Activation '{name}' requires an even number of channels "
                f"(interleaved real/imag pairs); got {channels}"
            )
        return ComplexActivation(channels // 2)
    raise ValueError(f"Unknown activation '{name}'. Valid options: {_VALID_ACTIVATIONS}")
