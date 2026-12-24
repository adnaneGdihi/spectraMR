"""IGenerator surface of the score-based diffusion generator (forward, generate, sizes)."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from spectramr.models.diffusion.score_sde.sde_spec import refuse_discrete_path


class ScoreBasedDiffusionApiMixin:
    """``forward`` / ``generate`` / size queries; state and ``_model_forward`` come from the host."""

    # -------------------------------------------------------------------------
    # IGenerator Interface
    # -------------------------------------------------------------------------
    def forward(self, x: Tensor, timesteps: Tensor | None = None) -> Tensor:
        """Predict noise; self-noise a clean input only when no timestep is given.

        Args:
            x: The noised sample x_t (plus any channel-concatenated condition) when
                ``timesteps`` is given, else a clean image of shape (B, C, H, W).
            timesteps: Diffusion step per sample. The strategy owns the forward
                process and passes its own t, so x must not be noised again here.

        Returns:
            Predicted noise.
        """
        # Shape guard
        if x.dim() != 4:
            msg = f"Expected 4D input tensor (B, C, H, W), got {x.dim()}D"
            raise ValueError(msg)
        if self.sde_type is not None and timesteps is None:
            refuse_discrete_path(self, "the self-noising DDPM forward (no timesteps)")

        if timesteps is not None:
            return self._model_forward(x, timesteps)

        # Sample random timesteps
        t = torch.randint(0, self.timesteps, (x.shape[0],), device=x.device)

        # Forward diffusion via DiffusionMixin
        noise = torch.randn_like(x)
        x_t = self.q_sample(x, t, noise)

        # Predict noise using model wrapper
        return self._model_forward(x_t, t)

    def generate(self, z: Tensor, **kwargs: Any) -> Tensor:
        """Generate samples using score-based diffusion.

        Args:
            z: Input tensor (used to determine output shape).
            **kwargs: Additional arguments.

        Returns:
            Generated tensor.
        """
        if self.sde_type is not None:
            refuse_discrete_path(self, "generate (discrete p_sample_loop)")
        return self.p_sample_loop(z.shape, **kwargs)

    def get_parameter_count(self) -> int:
        """Count total parameters in the denoising model."""
        return sum(p.numel() for p in self.denoising_model.parameters() if p.requires_grad)

    def get_output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
        """Calculate output shape for given input shape."""
        # Simple identity for same-resolution generation
        return input_shape
