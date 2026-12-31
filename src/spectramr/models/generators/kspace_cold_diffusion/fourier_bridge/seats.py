"""Network-seat helpers of the Fourier bridge."""

import logging
from typing import Any

import torch

from spectramr.data.normalization.kspace_log import compress_kspace_log, decompress_kspace_log
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c
from spectramr.models.blocks.noise_unit_encoding import (
    decode_units,
)
from spectramr.models.generators.bridge_seats import (
    SEAT_IMAGE,
    SEAT_LOG1P,
    noise_seat,
)

logger = logging.getLogger(__name__)


def _apply_seat(self, seat: str, kspace: torch.Tensor, sigma: torch.Tensor | None) -> torch.Tensor:
    """One change of units on the way into the backbone."""
    if seat == SEAT_IMAGE:
        # Centred inverse FFT (matches DualDomainBlock), from linear k-space.
        return ifft2c(self._linear_kspace(kspace))
    if seat == SEAT_LOG1P:
        return self._compressed_coils(kspace)
    return self._encoded_coils(kspace, sigma, seat)


def _undo_seat(self, seat: str, kspace: torch.Tensor, sigma: torch.Tensor | None) -> torch.Tensor:
    """The inverse of :meth:`_apply_seat` on the backbone's prediction."""
    if seat == SEAT_IMAGE:
        # Centred FFT back, into the compressed domain the input entered from.
        kspace = fft2c(kspace)
        return compress_kspace_log(kspace) if self.kspace_log_scaled else kspace
    if seat == SEAT_LOG1P:
        return decompress_kspace_log(kspace)
    return decode_units(kspace, sigma, seat)


def _open_seat(seats: list[str], seat: str, value: torch.Tensor) -> torch.Tensor:
    seats.append(seat)
    return value


def _close_seat(seats: list[str], seat: str, value: torch.Tensor) -> torch.Tensor:
    """Pop ``seat``, which must be the innermost open one; each inverse runs exactly once."""
    if not seats or seats[-1] != seat:
        raise RuntimeError(
            f"[FourierBridgeNetwork] the inverse of seat {seat!r} ran with open seats {seats}."
        )
    seats.pop()
    return value


def seat_sequence(self) -> tuple[str, ...]:
    """The unit changes ``forward`` opens, outermost first: the plan, as constructed."""
    return self.seat_plan


def network_kspace_units(self) -> str:
    """The noise-unit seat of the plan, or ``none``; read from the plan, never decided."""
    return noise_seat(self.seat_plan)


def network_log_compress(self) -> bool:
    """Whether the plan opens the network's log1p seat."""
    return SEAT_LOG1P in self.seat_plan


def applied_record(self) -> dict[str, Any]:
    """The network seat as built: units, log1p, feature norm, domain and residual."""
    from spectramr.models.generators.complex_unet import ComplexUNet

    seats = self.seat_sequence()
    feature_norm = (
        self.backbone.kspace_feature_norm if isinstance(self.backbone, ComplexUNet) else "none"
    )
    residual = (
        "none" if self.output_residual == "none" else f"input@{seats[-1] if seats else 'kspace'}"
    )
    return {
        "seats": list(seats),
        "network_kspace_units": self.network_kspace_units,
        "network_log_compress": self.network_log_compress,
        "network_log_scale": self.network_log_scale,
        "loader_log1p": self.kspace_log_scaled,
        "network_domain": self.feature_domain,
        "feature_norm": feature_norm,
        "output_residual": residual,
    }
