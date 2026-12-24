"""Physics-Informed Momentum Networks (PIMN)
=========================================

Implementation of Experiment 3.2 from the Research Roadmap.
Treats reconstruction as a dynamic system with momentum-accelerated optimization.
"""

import torch
import torch.nn as nn

from spectramr.infrastructure.physics.integration import create_physics_operator
from spectramr.infrastructure.physics.interfaces import IPhysicsOperator
from spectramr.models.interfaces.models import IGenerator
from spectramr.models.registry import register_model


def _as_plane(t: torch.Tensor, what: str) -> torch.Tensor:
    """``[B, H, W]`` from ``[B, H, W]`` or ``[B, 1, H, W]``."""
    if t.dim() == 4 and t.shape[1] == 1:
        return t[:, 0]
    if t.dim() != 3:
        raise ValueError(f"PIMN {what} must be [B, H, W] or [B, 1, H, W]; got {tuple(t.shape)}.")
    return t


def _as_complex_plane(t: torch.Tensor) -> torch.Tensor:
    """Complex ``[B, H, W]`` from a complex plane or a real ``[B, 2, H, W]`` pair."""
    if t.is_complex():
        return _as_plane(t, "k-space")
    if t.dim() == 4 and t.shape[1] == 2:
        return torch.complex(t[:, 0], t[:, 1])
    raise ValueError(f"PIMN expects a complex plane or a [B, 2, H, W] pair; got {tuple(t.shape)}.")


def _as_real_channels(t: torch.Tensor) -> torch.Tensor:
    """Real ``[B, 2, H, W]`` from a complex ``[B, H, W]`` plane."""
    return torch.stack([t.real, t.imag], dim=1)


class PIMNLayer(nn.Module):
    """Single iteration of PIMN with momentum."""

    def __init__(
        self,
        operator: IPhysicsOperator,
        in_channels: int = 2,
        hidden_channels: int = 32,
        kernel_size: int = 3,
    ):
        super().__init__()
        self.operator = operator

        # Regularization Network (Gradient of R(x))
        # Simple CNN to learn the prior gradient
        self.reg_net = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size, padding=kernel_size // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size, padding=kernel_size // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, in_channels, kernel_size, padding=kernel_size // 2),
        )

        # Learnable step size and momentum
        self.epsilon = nn.Parameter(torch.tensor(0.1))
        self.mu = nn.Parameter(torch.tensor(0.9))

    def forward(
        self,
        x_curr: torch.Tensor,
        x_prev: torch.Tensor,
        y: torch.Tensor,  # Measured k-space
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Update rule:
        x_{k+1} = x_k + epsilon * (F^T(y - F x_k) - grad_R(x_k)) + mu * (x_k - x_{k-1})"""
        # 1. Data-consistency gradient F^H(y - M F x_k), on complex [B, H, W] planes.
        k_pred = self.operator.forward(_as_complex_plane(x_curr))
        grad_dc = _as_real_channels(self.operator.adjoint(y - k_pred * mask))

        # 2. Regularization Gradient: grad_R(x_k)
        grad_reg = self.reg_net(x_curr)

        # 3. Momentum Term
        momentum = x_curr - x_prev

        # Update
        x_next = x_curr + self.epsilon * (grad_dc - grad_reg) + self.mu * momentum

        return x_next


@register_model(name="pimn", training_mode="reconstruction")
class PIMN(nn.Module, IGenerator):
    """Physics-Informed Momentum Network."""

    def __init__(
        self,
        in_channels: int = 2,  # Real/Imag
        out_channels: int = 1,  # Magnitude
        num_cascades: int = 10,
        operator_type: str = "fft2d",
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_iterations = num_cascades

        self.operator = create_physics_operator(operator_type)

        # Shared or independent layers?
        # Research implies "Deep Unrolled", usually shared or independent.
        # We'll use independent layers for flexibility.
        self.layers = nn.ModuleList(
            [PIMNLayer(self.operator, in_channels) for _ in range(num_cascades)]
        )

    @property
    def name(self) -> str:
        return "PIMN"

    def get_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def get_output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
        return input_shape

    def generate(self, z: torch.Tensor, **kwargs) -> torch.Tensor:
        """Generate output from initial estimate."""
        return self.forward(z, **kwargs)

    def forward(
        self,
        x: torch.Tensor,  # Initial estimate (e.g. zero-filled)
        ref_kspace: torch.Tensor | None = None,  # Renamed from kspace for consistency
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Initial image estimate [B, 2, H, W] (Real/Imag) or [B, 1, H, W]
            ref_kspace: Reference k-space data [B, C, H, W, 2] or [B, 2, H, W]
            mask: Sampling mask [B, H, W]"""
        if x.shape[1] == 1:
            # A magnitude estimate enters as a zero-phase complex image.
            x = torch.cat([x, torch.zeros_like(x)], dim=1)
        if x.shape[1] != 2:
            raise ValueError(
                f"PIMN iterates on a real/imaginary pair; got {x.shape[1]} channels."
            )
        mask = (
            torch.ones_like(x[:, 0]) if mask is None else _as_plane(mask, "mask").to(x.dtype)
        )
        # Without a measurement the estimate's own (masked) spectrum stands in for it.
        ref_kspace = (
            self.operator.forward(_as_complex_plane(x))
            if ref_kspace is None
            else _as_complex_plane(ref_kspace)
        ) * mask

        x_curr = x
        x_prev = x  # x_{-1} = x_0

        for layer in self.layers:
            x_next = layer(x_curr, x_prev, ref_kspace, mask)
            x_prev = x_curr
            x_curr = x_next

        # Return magnitude
        if x_curr.shape[1] == 2:  # Complex representation
            magnitude = torch.sqrt(x_curr[:, 0] ** 2 + x_curr[:, 1] ** 2 + 1e-8)
            return magnitude.unsqueeze(1)
        return x_curr
