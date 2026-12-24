"""The factory every caller builds an accelerator through."""

from typing import Any

from .accelerators.cold_diffusion import ColdDiffusionAccelerator


# Factory function for creating accelerators
def create_kspace_accelerator(
    acceleration_type: str = "variable_density",
    *,
    num_timesteps: int,
    **kwargs: Any,
) -> ColdDiffusionAccelerator:
    """Factory function for creating k-space accelerators.

    Args:
        acceleration_type: Type of acceleration. Supported values are listed in
            ``SUPPORTED_ACCELERATION_TYPES``.
        num_timesteps: Number of diffusion timesteps; the caller owns the horizon (#2443).
        **kwargs: Additional arguments for accelerator

    Returns:
        Configured ColdDiffusionAccelerator

    """
    return ColdDiffusionAccelerator(
        num_timesteps=num_timesteps,
        acceleration_type=acceleration_type,
        **kwargs,
    )
