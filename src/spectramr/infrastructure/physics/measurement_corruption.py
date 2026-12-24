"""Corrupt a loaded tensor with an image-domain twin, in the domain the loader serves it.

A twin corrupts an image. In the image domain the corrupted image is the answer. In the
k-space domain the corruption is carried back to the measurement on its acquired samples
only:

.. math::

    k' = k + M \\odot \\bigl(\\mathcal{F}(T(\\mathcal{F}^{-1} k)) - k\\bigr) / \\sqrt{f},

where :math:`M` is the acquired support (``|k|`` summed over coils is non-zero) and
:math:`f` its fraction of the plane. An unacquired sample stays exactly zero, so the
acquired lines do not move. Dividing by :math:`\\sqrt f` keeps a twin whose level is
referenced to the image RMS at its declared level over the acquired samples: the image RMS
is :math:`\\sqrt f` times the RMS of the acquired samples (Parseval, ``norm="ortho"``).
Only additive measurement axes commute with that restriction (:data:`MEASUREMENT_AXES`).
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from spectramr.config.schemas.enums import TwinDomain
from spectramr.config.schemas.enums import TwinSeverityAxis as Axis
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c
from spectramr.models.blocks.attention_domains import (
    complex_to_interleaved,
    interleaved_to_complex,
)

__all__ = [
    "COMPLEX_LAYOUT",
    "DOMAIN_CORRUPTERS",
    "MAGNITUDE_AXES",
    "MAGNITUDE_LAYOUT",
    "MEASUREMENT_AXES",
    "REAL_INTERLEAVED_LAYOUT",
    "acquired_support",
    "corrupt_image",
    "corrupt_kspace",
    "from_complex",
    "resolve_input_layout",
    "to_complex",
]

#: Axes that add a perturbation to the measurement without moving or reweighting it.
MEASUREMENT_AXES = frozenset({Axis.NOISE, Axis.SPIKE_NOISE, Axis.RF_ZIPPER})
#: Axes that act on a magnitude image; phase-borne axes (B0, eddy, chemical shift) do not.
MAGNITUDE_AXES = frozenset(
    {
        Axis.MOTION,
        Axis.NOISE,
        Axis.GIBBS,
        Axis.B1,
        Axis.SPIKE_NOISE,
        Axis.RF_ZIPPER,
        Axis.GRADIENT_NONLINEARITY,
    }
)
COMPLEX_LAYOUT = "complex"
REAL_INTERLEAVED_LAYOUT = "real_interleaved"
MAGNITUDE_LAYOUT = "magnitude"

#: An image-to-image twin call; the corrupters below wrap it for their domain.
Twin = Callable[[torch.Tensor], torch.Tensor]


def resolve_input_layout(x: torch.Tensor, declared_channels: str | None = None) -> str:
    """The layout of a loaded ``(B, C, H, W)`` tensor.

    Complex input is ``complex``. Real input with an odd channel count is a ``magnitude``.
    Real input with an even channel count is ``real_interleaved`` only when the arm declares
    ``physics.coil_processing.output.channels: real_interleaved``; otherwise the pairs may be
    magnitudes and the layout cannot be told.
    """
    if torch.is_complex(x):
        return COMPLEX_LAYOUT
    if x.ndim < 4:
        raise ConfigurationError(
            f"validation twin: the loaded input has shape {tuple(x.shape)}; it needs "
            "(B, C, H, W) to tell channels from pixels"
        )
    channels = int(x.shape[1])
    interleaved = declared_channels == REAL_INTERLEAVED_LAYOUT
    if channels % 2:
        if interleaved:
            raise ConfigurationError(
                f"validation twin: physics.coil_processing.output.channels declares "
                f"real_interleaved, but the loaded input has {channels} channels"
            )
        return MAGNITUDE_LAYOUT
    if not interleaved:
        raise ConfigurationError(
            f"validation twin: the loaded input is real with {channels} channels, which may "
            "be real/imaginary interleaved or magnitudes; the twin cannot tell which. Load "
            "complex input, a magnitude image with an odd channel count, or declare "
            "physics.coil_processing.output.channels: real_interleaved."
        )
    return REAL_INTERLEAVED_LAYOUT


def to_complex(x: torch.Tensor, layout: str) -> torch.Tensor:
    """``x`` as a complex ``(B, C, H, W)`` tensor; a magnitude is read as zero phase."""
    if layout == REAL_INTERLEAVED_LAYOUT:
        return interleaved_to_complex(x.float())
    return x if torch.is_complex(x) else x.to(torch.complex64)


def from_complex(z: torch.Tensor, layout: str) -> torch.Tensor:
    """The inverse of :func:`to_complex`; a magnitude layout keeps the modulus."""
    if layout == REAL_INTERLEAVED_LAYOUT:
        return complex_to_interleaved(z)
    return z.abs() if layout == MAGNITUDE_LAYOUT else z


def acquired_support(k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(M, f)``: the ``(B, 1, H, W)`` acquired support and its ``(B,)`` fraction.

    A sample is acquired when ``|k|`` summed over coils is non-zero, the rule
    ``core.acquired_lines.acquired_lines`` applies per line, refined here to single samples.
    """
    support = k.abs().sum(dim=1, keepdim=True) != 0
    return support, support.flatten(1).float().mean(dim=1)


def corrupt_image(x: torch.Tensor, twin: Twin) -> torch.Tensor:
    """The twin's corruption of a complex image."""
    return twin(x)


def corrupt_kspace(k: torch.Tensor, twin: Twin) -> torch.Tensor:
    """The twin's corruption of complex k-space, on its acquired samples only."""
    support, fraction = acquired_support(k)
    # An all-zero sample has f = 0 and no acquired sample, so the clamp only avoids 0/0.
    gain = fraction.clamp_min(1.0 / support[0].numel()).rsqrt().view(-1, 1, 1, 1)
    perturbation = fft2c(twin(ifft2c(k))) - k
    return torch.where(support, k + perturbation * gain, k)


#: Domain -> corrupter of a complex ``(B, C, H, W)`` tensor in that domain.
DOMAIN_CORRUPTERS: dict[TwinDomain, Callable[[torch.Tensor, Twin], torch.Tensor]] = {
    TwinDomain.IMAGE: corrupt_image,
    TwinDomain.KSPACE: corrupt_kspace,
}
