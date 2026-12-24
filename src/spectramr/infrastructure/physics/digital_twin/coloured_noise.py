"""Coil-coloured receiver noise for the twin: the committed M4Raw covariance through its one sampler."""

from __future__ import annotations

import torch

from spectramr.infrastructure.physics.m4raw_noise import M4RAW_NUM_COILS
from spectramr.infrastructure.physics.per_sample_rng import per_sample_normal_pair
from spectramr.infrastructure.physics.whitened_guard_dc import committed_unit_cholesky

__all__ = ["NOISE_COVARIANCES", "NOISE_COVARIANCE_KEY", "ColouredNoise", "build_coloured_noise"]

NOISE_COVARIANCES = ("white", "committed_m4raw")
NOISE_COVARIANCE_KEY = "physics.digital_twin.noise_covariance"


class ColouredNoise:
    """Unit-power complex noise with the committed M4Raw inter-coil coupling.

    The mean per-coil power is 1, so the declared SNR keeps its meaning and only the coil
    correlation changes.
    """

    def __init__(self) -> None:
        self._unit_chol = committed_unit_cholesky()
        self._chol_cache: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}

    def _factor(self, like: torch.Tensor) -> torch.Tensor:
        key = (like.device, like.dtype)
        if key not in self._chol_cache:
            self._chol_cache[key] = self._unit_chol.to(device=like.device, dtype=like.dtype)
        return self._chol_cache[key]

    def unit(self, like: torch.Tensor, dims: tuple[int, ...]) -> torch.Tensor:
        """Noise shaped ``like`` (``(B, C, H, W)``), each sample on its own stream.

        Cost class: per call, one ``like``-precision draw per sample and one batched coil mix.
        """
        if len(dims) != 3 or like.dim() != 4:
            raise ValueError(
                f"{NOISE_COVARIANCE_KEY}: committed_m4raw colours the coil axis of (B, C, H, W) "
                f"k-space; this stage has shape {tuple(like.shape)} with signal dims {dims} "
                "(a coil-less volume has no coil axis)"
            )
        if like.shape[1] != M4RAW_NUM_COILS:
            raise ValueError(
                f"{NOISE_COVARIANCE_KEY}: committed_m4raw is the {M4RAW_NUM_COILS}-coil M4Raw "
                f"matrix, got {like.shape[1]} channels; use white or serve {M4RAW_NUM_COILS} coils"
            )
        b, c, h, w = like.shape
        real_dtype = torch.empty((), dtype=like.dtype).real.dtype
        re, im = per_sample_normal_pair(b, h, w, c, device=like.device, dtype=real_dtype)
        white = torch.complex(re, im) / 2**0.5
        # z_i = sum_j L_ij w_j for coil-last row vectors, then back to (B, C, H, W).
        return (white @ self._factor(like).transpose(-1, -2)).movedim(-1, 1)


def build_coloured_noise(mode: str) -> ColouredNoise | None:
    """The sampler of ``mode``; ``None`` for white. An unknown mode raises, never defaults."""
    if mode not in NOISE_COVARIANCES:
        raise ValueError(f"{NOISE_COVARIANCE_KEY}: unknown {mode!r}; one of {NOISE_COVARIANCES}")
    return None if mode == "white" else ColouredNoise()
