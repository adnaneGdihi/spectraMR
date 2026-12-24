"""The correlated complex-Gaussian k-space noise sampler and the R2R recorruption it drives.

The covariance it draws from, and the Recorrupted-to-Recorrupted construction itself, are
documented in :mod:`spectramr.infrastructure.physics.m4raw_noise`.
"""

from __future__ import annotations

import torch

from spectramr.infrastructure.physics.coil_noise_model import coil_noise_factor
from spectramr.infrastructure.physics.m4raw_noise import single_repetition_covariance

__all__ = ["M4RawNoiseSampler"]


class M4RawNoiseSampler:
    """Draws correlated complex Gaussian k-space noise and applies R2R.

    The draw is a Cholesky transform of standard circular complex noise:
    ``z = L w`` with ``L L^H = Sigma`` and ``E[w w^H] = I``, giving
    ``E[z z^H] = L I L^H = Sigma`` exactly, including the inter-coil coupling.

    Args:
        covariance: ``Sigma_n`` for one repetition. Defaults to the measured
            M4Raw matrix. Supply a re-measured one for a different series.
        alpha: R2R recorruption strength. Cancels from the decorrelation, so it
            trades variance between the halves rather than introducing bias.
    """

    def __init__(
        self,
        covariance: torch.Tensor | None = None,
        alpha: float = 1.0,
    ) -> None:
        if alpha <= 0.0:
            raise ValueError(f"R2R alpha must be > 0 (it divides the target), got {alpha}.")
        cov = single_repetition_covariance() if covariance is None else covariance
        if cov.ndim != 2 or cov.shape[0] != cov.shape[1]:
            raise ValueError(f"covariance must be a square matrix, got shape {tuple(cov.shape)}.")
        if not torch.is_complex(cov):
            raise TypeError(
                "covariance must be complex: the measured inter-coil coupling carries "
                "~55 deg of phase, and a real matrix silently drops 43 % of its magnitude."
            )
        self.alpha = float(alpha)
        self._cov = cov
        # The shared owner factors in float64 once; a wrong factor is undetectable downstream.
        self._chol = coil_noise_factor(cov)

    @property
    def mean_variance(self) -> float:
        """``trace(Sigma) / C``: the coil-averaged ``E|z|^2``, to normalise a noise level against."""
        return float(torch.diagonal(self._cov).real.mean())

    @property
    def num_coils(self) -> int:
        """Coil count this sampler's covariance describes."""
        return int(self._cov.shape[0])

    def sample(
        self,
        shape: tuple[int, ...],
        support_mask: torch.Tensor,
        generator: torch.Generator | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.complex64,
    ) -> torch.Tensor:
        """Draw ``z ~ CN(0, Sigma)`` shaped ``(..., C, H, W)``, masked to support.

        Args:
            shape: Target shape. ``shape[-3]`` must equal :attr:`num_coils`.
            support_mask: Boolean mask over the SAMPLED k-space, broadcastable to
                ``shape[-2:]``. Required, never defaulted: roughly 24 % of M4Raw
                phase-encode columns are exact zeros (partial phase FOV), and
                writing noise into one fabricates a line the scanner never
                acquired.
            generator: Torch generator, for reproducible draws.
            device: Device for the returned tensor.
            dtype: Complex dtype for the returned tensor.
        """
        if len(shape) < 3:
            raise ValueError(f"shape must be at least (C, H, W), got {shape}.")
        n_coils = shape[-3]
        if n_coils != self.num_coils:
            raise ValueError(
                f"coil dimension shape[-3]={n_coils} does not match the covariance "
                f"({self.num_coils} coils). The R2R identity Sigma_z = Sigma_n holds "
                "per coil; mismatched coils mean the wrong noise model, not a "
                "broadcastable one. Serve the coils uncombined "
                "(data.coils.processing_mode: none)."
            )
        if support_mask.dtype != torch.bool:
            raise TypeError(f"support_mask must be a bool tensor, got {support_mask.dtype}.")

        # Draw standard circular complex noise with E|w|^2 = 1, coil-last so the
        # Cholesky mixes along the coil axis.
        lead = tuple(shape[:-3]) + tuple(shape[-2:])
        w_shape = (*lead, n_coils)
        real = torch.randn(w_shape, generator=generator, device=device, dtype=torch.float64)
        imag = torch.randn(w_shape, generator=generator, device=device, dtype=torch.float64)
        w = torch.complex(real, imag) / (2.0**0.5)

        # z_i = sum_j L_ij w_j  ==  w @ L^T for coil-last row vectors.
        chol = self._chol.to(device=w.device)
        z = w @ chol.transpose(-1, -2)

        # (..., H, W, C) -> (..., C, H, W)
        z = z.movedim(-1, -3).to(dtype)
        return z * support_mask.to(z.device)

    def recorrupt(
        self,
        kspace: torch.Tensor,
        support_mask: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Split one noisy acquisition into an R2R ``(input, target)`` pair.

        Returns ``(y + alpha*z, y - z/alpha)``. The halves are uncorrelated by
        construction, so an L1/L2 loss between the network's output on the first
        and the second is minimised by the clean image.

        NOTE: this is a second-moment identity. A per-acquisition artefact (an
        interference spike, a gradient glitch) sits in ``y`` and therefore in
        BOTH halves with the SAME sign, so the minimiser becomes ``x + s`` and
        the network is trained to keep it. Only genuinely independent
        acquisitions decorrelate that -- see ``data.target_mode: rep_pair``.
        """
        if not torch.is_complex(kspace):
            raise TypeError(
                f"recorrupt expects complex k-space, got {kspace.dtype}. The noise model "
                "is circular complex; splitting real/imag channels first would apply it "
                "to half the signal."
            )
        z = self.sample(
            tuple(kspace.shape),
            support_mask=support_mask,
            generator=generator,
            device=kspace.device,
            dtype=kspace.dtype,
        )
        return kspace + self.alpha * z, kspace - z / self.alpha
