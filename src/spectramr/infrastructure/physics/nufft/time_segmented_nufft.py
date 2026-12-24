from typing import ClassVar

import torch
import torch.nn as nn

from spectramr.infrastructure.physics.nufft import dispatch as nufft_dispatch


class TimeSegmentedNUFFT(nn.Module):
    """
    Time-Segmented Multi-Frequency Interpolation (MFI) for B0 off-resonance.

    Approximates the continuous, time-varying phase evolution of B0 inhomogeneities
    using L discrete time bins (tau_l) and temporal interpolation weights (a_l(t)),
    each bin evaluated by the shared NUFFT dispatch (``nufft_backend``). The forward/adjoint
    form a true adjoint pair.

    .. note::

        Gradient-Non-Linearity (GNL) fusion is **not implemented**. A rigorous
        GNL model warps the encoding by a spatially-varying displacement, which
        is non-trivial for a standard NUFFT and cannot be folded into a plain
        trajectory warp; a naive image-domain warp would also break the
        forward/adjoint pair. Passing ``gnl_displacement`` therefore raises
        ``NotImplementedError`` (CLAUDE.md #9/#16) rather than being silently
        ignored, which is what the previous ``pass`` did.
    """
    IS_PHYSICS_MODULE: ClassVar[bool] = True


    def __init__(
        self,
        image_shape: tuple = (256, 256),
        num_time_segments: int = 6,
        nufft_backend: str = nufft_dispatch.DEFAULT,
    ):
        super().__init__()
        nufft_dispatch.check(nufft_backend)
        if num_time_segments < 1:
            raise ValueError(f"num_time_segments must be >= 1, got {num_time_segments}")

        self.image_shape = image_shape
        self.L = num_time_segments
        self.nufft_backend = nufft_backend
        self._register_load_state_dict_pre_hook(
            nufft_dispatch.drop_retired_tables("nufft_ob", "adjnufft_ob")
        )

    def _compute_interpolation_weights(self, readout_times: torch.Tensor, tau_bins: torch.Tensor):
        """
        Computes temporal interpolation weights a_l(t) for B0 phase approximations.
        Args:
            readout_times: [N_samples] continuous readout sequence
            tau_bins: [L] discrete time bins
        """
        # Hanning-window based interpolation or min-max optimization.
        # Simplified linear interpolation for prototype.
        # L == 1 (single time bin / no B0 segmentation): every readout sample
        # is fully assigned to the one bin -> constant unit weights [1, N].
        if tau_bins.shape[0] == 1:
            return torch.ones(
                1,
                readout_times.shape[0],
                device=readout_times.device,
                dtype=readout_times.dtype,
            )
        distances = torch.abs(readout_times.unsqueeze(1) - tau_bins.unsqueeze(0))  # [N, L]
        weights = torch.nn.functional.relu(1.0 - (distances / (tau_bins[1] - tau_bins[0] + 1e-8)))
        # Normalize
        weights = weights / (torch.sum(weights, dim=1, keepdim=True) + 1e-8)
        return weights.T  # [L, N]

    @staticmethod
    def _support(a_lt: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Per segment, the sample indices with a non-zero weight (at most two segments per sample).

        One host sync per call, in exchange for interpolating about 2 / L of the samples per segment.
        """
        seg, idx = (a_lt != 0).nonzero(as_tuple=True)
        return idx.split(torch.bincount(seg, minlength=a_lt.shape[0]).tolist())

    def forward(
        self,
        image: torch.Tensor,
        b0_map: torch.Tensor,
        trajectory: torch.Tensor,
        gnl_displacement: torch.Tensor | None = None,
        readout_times: torch.Tensor | None = None,
    ) -> torch.Tensor:
        r"""
        Forward Operator A(m).

        Args:
            image: True magnetization m(r) [B, 1, H, W] complex
            b0_map: Off-resonance map \Delta \omega(r) [B, 1, H, W]
            trajectory: Base k-space trajectory [B, 2, K]
            gnl_displacement: \Delta r_{GNL} [B, 2, H, W] to warp trajectory
            readout_times: [K] readout timings for B0

        Returns:
            Simulated k-space measurements s(t) [B, 1, K] complex"""
        if gnl_displacement is not None:
            raise NotImplementedError(
                "gnl_displacement is not implemented for TimeSegmentedNUFFT: GNL "
                "encoding warp cannot be folded into a standard NUFFT trajectory, "
                "and an image-domain warp would break the forward/adjoint pair. "
                "Pass gnl_displacement=None (B0 time-segmentation only)."
            )
        device = image.device
        B, _, H, W = image.shape
        K = trajectory.shape[-1]

        if readout_times is None:
            # Assume constant generic readout
            readout_times = torch.linspace(1e-3, 30e-3, K, device=device)

        tau_bins = torch.linspace(readout_times.min(), readout_times.max(), self.L, device=device)
        a_lt = self._compute_interpolation_weights(readout_times, tau_bins)  # [L, K]

        simulated_kspace = torch.zeros(B, 1, K, dtype=torch.complex64, device=device)

        for seg, idx in enumerate(self._support(a_lt)):
            if not idx.numel():
                continue
            # m(r) e^{-i dw(r) tau_l}, sampled only where a_l(t) is non-zero.
            m_shifted = image * torch.exp(-1j * b0_map * tau_bins[seg])
            k_bin = nufft_dispatch.forward(self.nufft_backend, m_shifted, trajectory[..., idx])
            simulated_kspace = simulated_kspace.index_add(-1, idx, a_lt[seg, idx] * k_bin)

        return simulated_kspace

    def adjoint(
        self,
        kspace: torch.Tensor,
        b0_map: torch.Tensor,
        trajectory: torch.Tensor,
        gnl_displacement: torch.Tensor | None = None,
        readout_times: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Adjoint Operator A^H(s).
        """
        if gnl_displacement is not None:
            raise NotImplementedError(
                "gnl_displacement is not implemented for TimeSegmentedNUFFT.adjoint; "
                "pass gnl_displacement=None (B0 time-segmentation only)."
            )
        device = kspace.device
        B, _, K = kspace.shape

        if readout_times is None:
            readout_times = torch.linspace(1e-3, 30e-3, K, device=device)

        tau_bins = torch.linspace(readout_times.min(), readout_times.max(), self.L, device=device)
        a_lt = self._compute_interpolation_weights(readout_times, tau_bins)  # [L, K]

        reconstructed_image = torch.zeros(
            B, 1, *self.image_shape, dtype=torch.complex64, device=device
        )

        for seg, idx in enumerate(self._support(a_lt)):
            if not idx.numel():
                continue
            # s(t) a_l*(t) on the support of a_l, then e^{+i dw(r) tau_l}.
            weighted_kspace = kspace[..., idx] * a_lt[seg, idx].conj()
            img_bin = nufft_dispatch.adjoint(
                self.nufft_backend, weighted_kspace, trajectory[..., idx], self.image_shape
            )
            reconstructed_image += img_bin * torch.exp(1j * b0_map * tau_bins[seg])

        return reconstructed_image
