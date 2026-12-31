"""MedGS: Folded Gaussian Splatting for MRI."""

from __future__ import annotations

import torch
import torch.nn as nn
from jaxtyping import Complex, Float
from torch import Tensor

from spectramr.infrastructure.physics.implementations.gaussian_fourier_op import (
    differentiable_gaussian_fourier,
)
from spectramr.models.registry import register_model

from .gaussian_primitives import GaussianCloud as BaseGaussianCloud


@register_model(name="medgs", training_mode="reconstruction")
class MedGS(BaseGaussianCloud):
    """Gaussian Cloud with Polynomial Trajectory (Folded Gaussians)."""

    def __init__(
        self,
        num_gaussians: int = 1000,
        volume_shape: tuple[int, int, int] = (128, 128, 128),
        poly_degree: int = 2,  # Quadratic trajectory
    ):
        super().__init__(num_gaussians=num_gaussians, volume_shape=volume_shape)

        self.poly_degree = poly_degree
        c0 = self._xyz.data.clone()
        c_rest = torch.randn(num_gaussians, poly_degree, 3) * 0.01

        self._coeffs = nn.Parameter(torch.cat([c0.unsqueeze(1), c_rest], dim=1))
        del self._xyz

    def get_xyz_at_time(self, t: Float[Tensor, B]) -> Float[Tensor, "B N 3"]:
        """Compute Gaussian positions at specific times t."""
        device = self._coeffs.device
        t = t.to(device)
        powers = torch.stack([t**d for d in range(self.poly_degree + 1)], dim=1)
        xyz_t = torch.einsum("bd,ndk->bnk", powers, self._coeffs)
        return xyz_t

    def forward(
        self,
        k_coords: Float[Tensor, "K 3"],
        slice_indices: Float[Tensor, K] | None = None,
        **kwargs,
    ) -> Complex[Tensor, K]:
        """Compute FT at k_coords.

        ``k_coords`` are k-space trajectory coordinates ``[K, 3]``. The model represents
        one volume in its own parameters and has no image input, so an image raises.
        """
        if k_coords.dim() != 2 or k_coords.shape[-1] != 3:
            raise ValueError(
                "MedGS evaluates its Gaussians at k-space coordinates [K, 3] and takes no image; "
                f"got {tuple(k_coords.shape)}. Fit it per volume (PGGSReconstructionPipeline), or "
                "use an image-to-image model."
            )
        device = self._coeffs.device
        k_coords = k_coords.to(device)

        if slice_indices is None:
            slice_indices = torch.zeros(k_coords.shape[0], device=device)
        else:
            slice_indices = slice_indices.to(device)

        if torch.all(slice_indices == slice_indices[0]):
            t = slice_indices[0:1]
            xyz = self.get_xyz_at_time(t).squeeze(0)  # [N, 3]
            return self._compute_ft_with_xyz(k_coords, xyz)
        else:
            xyz = self.get_xyz_at_time(slice_indices)  # [K, N, 3]
            return self._compute_ft_with_xyz(k_coords, xyz, per_k_xyz=True)

    def _compute_ft_with_xyz(
        self,
        k_coords: Float[Tensor, "K 3"],
        xyz: Float[Tensor, "... 3"],
    ) -> Complex[Tensor, K]:
        """Internal helper handling explicit xyz using centralized functional projector."""
        device = self._coeffs.device

        # Use our robust centralized function
        # This handles device movement and NaN stability internally
        res = differentiable_gaussian_fourier(
            means=xyz,
            scales=self.get_scaling,
            quaternions=self.get_rotation,
            features=self.get_opacity,  # Features are opacities for MedGS usually
            k_trajectory=k_coords,
        )

        # If per_k_xyz=True, xyz is [K, N, 3].
        # differentiable_gaussian_fourier handles broadcasting if k_trajectory is [K, 3].
        # But wait! If xyz is [K, N, 3] and k_trajectory is [K, 3].
        # our function does: k_trajectory.unsqueeze(-2) -> [K, 1, 3]
        # means.unsqueeze(-3) -> [1, K, N, 3] (if xyz is [K, N, 3])
        # This will work correctly!

        return res.squeeze(-1)  # Output is (..., K)
